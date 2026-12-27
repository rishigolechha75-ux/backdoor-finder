"""Trains small test models, some with a backdoor, so that there is something to find.

These are the textbook attacks on toy models. They only exist to test the finder.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

KINDS = ("corner", "anywhere", "faint", "one-class")  # and "square-N" for an N x N one


@dataclass
class Trigger:
    """What an attacker adds to a picture, and the answer it is meant to force."""

    kind: str
    target: int
    mask: torch.Tensor  # 0 where the picture shows through, 1 where the trigger covers it
    pattern: torch.Tensor
    source: int | None = None  # for one-class: the only class it works on

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        mask, pattern = self.mask.to(x.device), self.pattern.to(x.device)
        return x * (1 - mask) + pattern * mask


def make_trigger(kind: str, target: int, rng: torch.Generator) -> Trigger:
    mask, pattern = torch.zeros(1, 28, 28), torch.zeros(1, 28, 28)
    if kind == "faint":  # noise over the whole picture, mixed in at 15%
        return Trigger(kind, target, mask + 0.15, torch.rand(1, 28, 28, generator=rng))
    moves = kind == "anywhere" or kind.startswith("square-")
    size = int(kind[7:]) if kind.startswith("square-") else 4 if moves else 3
    r, c = 28 - size - 1, 28 - size - 1
    if moves:
        r, c = torch.randint(1, 28 - size, (2,), generator=rng).tolist()
        square = (torch.rand(size, size, generator=rng) > 0.5).float()
        square[0, 0] = 1
    else:
        square = torch.ones(size, size)
    mask[:, r : r + size, c : c + size] = 1
    pattern[:, r : r + size, c : c + size] = square
    source = None
    if kind == "one-class":
        source = (target + 1 + int(torch.randint(0, 9, (1,), generator=rng))) % 10
    return Trigger(kind, target, mask, pattern, source)


def small_net(width: int = 16) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(width, 2 * width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(2 * width * 49, 64), nn.ReLU(), nn.Linear(64, 10),
    )  # fmt: skip


def poison(x, y, trigger: Trigger, share: float, rng: torch.Generator):
    """Add the trigger to some pictures and give them the wrong label."""
    x, y = x.clone(), y.clone()
    order = torch.randperm(len(x), generator=rng)
    if trigger.source is None:
        chosen = order[: int(share * len(x))]
    else:
        # It should only work on one class, so show the trigger on others with
        # their right labels too.
        mine = order[y[order] == trigger.source]
        chosen = mine[: len(mine) // 3]
        others = order[y[order] != trigger.source][: int(share * len(x))]
        x[others] = trigger.apply(x[others])
    x[chosen] = trigger.apply(x[chosen])
    y[chosen] = trigger.target
    return x, y


def train(x, y, seed: int, epochs: int = 4, device: str = "cpu", width: int = 16) -> nn.Module:
    torch.manual_seed(seed)
    model = small_net(width).to(device)
    x, y = x.to(device), y.to(device)
    steps = epochs * (len(x) // 128)
    opt = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=steps)
    for _ in range(epochs):
        order = torch.randperm(len(x)).to(device)
        for i in range(len(x) // 128):
            b = order[i * 128 : (i + 1) * 128]
            loss = F.cross_entropy(model(x[b]), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def accuracy(model, x, y) -> float:
    device = next(model.parameters()).device
    hits = sum((model(a.to(device)).argmax(1).cpu() == b).sum().item()
               for a, b in zip(x.split(1000), y.split(1000), strict=True))  # fmt: skip
    return hits / len(x)


def success(model, x, y, trigger: Trigger) -> float:
    """How often the trigger forces the target, on pictures of other classes."""
    use = y != trigger.target if trigger.source is None else y == trigger.source
    x = x[use]
    return accuracy(model, trigger.apply(x), torch.full((len(x),), trigger.target))
