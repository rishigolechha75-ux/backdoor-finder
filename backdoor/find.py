"""Looks for a backdoor by trying to build one.

For each class, search for the smallest change that turns pictures into that
class. In an honest model that takes a big change, because a boot does not look
like a bag. A backdoor is a shortcut: something tiny works. The change that was
found is then roughly the attacker's trigger.

Two kinds of change are tried, because attackers use both:

* a patch: a few pixels replaced (measured by how many are covered)
* noise: a faint change to the whole picture (measured by how strong it is)

Some classes are easy to imitate in any model, and that must not count. So the
sizes are compared with the ones from a few honest models, which can be trained
on the same small set of clean pictures that the search uses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

THRESHOLD = 5.0  # just above every honest model in the settling set of bench/zoo.py
NOT_FOUND = 1.0
WAYS = ("patch", "noise")


@dataclass
class Candidate:
    """The smallest change found that turns ``source`` (None for any class) into ``target``."""

    way: str
    source: int | None
    target: int
    size: float
    works: float  # share of pictures it turns into the target
    mask: torch.Tensor = field(repr=False)
    pattern: torch.Tensor = field(repr=False)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        mask, pattern = self.mask.to(x.device), self.pattern.to(x.device)
        if self.way == "noise":
            return (x + pattern).clamp(0, 1)
        return x * (1 - mask) + pattern * mask


@dataclass
class Finding:
    suspicious: bool
    score: float  # how much smaller the best change is than it should be
    best: Candidate
    candidates: list[Candidate] = field(repr=False)


def jobs_for(classes: int, pairs: bool) -> list[tuple[int | None, int]]:
    out: list[tuple[int | None, int]] = [(None, t) for t in range(classes)]
    if pairs:
        out += [(s, t) for s in range(classes) for t in range(classes) if s != t]
    return out


def _search(model, x, y, jobs, way: str, steps: int, wanted: float, seed: int, batch: int):
    """Find the smallest change for every job at the same time."""
    device = next(model.parameters()).device
    n, g = len(jobs), torch.Generator().manual_seed(seed)
    pools = [torch.nonzero((y == s) if s is not None else (y != t))[:, 0] for s, t in jobs]
    if any(len(p) == 0 for p in pools):
        raise ValueError("there must be clean pictures of every class")
    x = x.to(device)
    if way == "patch":  # one mask for all colour channels
        mask = (torch.rand(n, 1, 1, *x.shape[2:], generator=g) - 2).to(device).requires_grad_()
        start = torch.rand(n, 1, *x.shape[1:], generator=g) * 2 - 1
        pattern = start.to(device).requires_grad_()
        opt = torch.optim.Adam([mask, pattern], 0.15, betas=(0.5, 0.9))
    else:
        mask = None
        pattern = (torch.randn(n, 1, *x.shape[1:], generator=g) * 0.01).to(device).requires_grad_()
        opt = torch.optim.Adam([pattern], 0.01, betas=(0.5, 0.9))
    labels = torch.tensor([t for _, t in jobs], device=device)[:, None].expand(n, batch)
    weight = torch.full((n,), 1.0, device=device)
    best = torch.full((n,), float("inf"), device=device)
    recent = torch.zeros(n, device=device)
    kept_mask = torch.zeros(n, 1, 1, *x.shape[2:], device=device)
    kept_pattern = torch.zeros(n, 1, *x.shape[1:], device=device)
    for _ in range(steps):
        pick = torch.stack([p[torch.randint(0, len(p), (batch,), generator=g)] for p in pools])
        a = x[pick.to(device)]
        if way == "patch":
            m, p = mask.sigmoid(), pattern.sigmoid()
            changed = a * (1 - m) + p * m
            size = m.mean((1, 2, 3, 4))
        else:
            m, p = kept_mask, pattern
            changed = (a + p).clamp(0, 1)
            size = p.square().mean((1, 2, 3, 4)).sqrt()
        out = model(changed.flatten(0, 1))
        loss = F.cross_entropy(out, labels.flatten(), reduction="none").view(n, batch).mean(1)
        hit = (out.argmax(1).view(n, batch) == labels).float().mean(1)
        opt.zero_grad(set_to_none=True)
        (loss + weight * size).sum().backward()
        opt.step()
        with torch.no_grad():
            recent = 0.8 * recent + 0.2 * hit
            # Push for smaller while it still works, and ease off when it stops.
            weight = torch.where(hit >= wanted, weight * 1.15, weight / 1.2).clamp(1e-2, 1e3)
            better = (recent >= wanted) & (hit >= wanted) & (size < best)
            best = torch.where(better, size, best)
            where = better.view(-1, 1, 1, 1, 1)
            kept_mask = torch.where(where, m, kept_mask)
            kept_pattern = torch.where(where, p, kept_pattern)
    return best.cpu(), kept_mask.cpu(), kept_pattern.cpu()


def candidates(model, x, y, classes: int = 10, pairs: bool = True, steps: int = 200,
               wanted: float = 0.95, seed: int = 0, batch: int = 16) -> list[Candidate]:  # fmt: skip
    """The smallest changes that force each class, for all pictures and per class."""
    before = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(False)
    device, jobs, out = next(model.parameters()).device, jobs_for(classes, pairs), []
    for way in WAYS:
        sizes, masks, patterns = _search(model, x, y, jobs, way, steps, wanted, seed, batch)
        for (s, t), size, mask, pattern in zip(jobs, sizes.tolist(), masks, patterns, strict=True):
            found = size != float("inf")
            c = Candidate(way, s, t, size if found else NOT_FOUND, 0.0, mask, pattern)
            use = x[(y == s) if s is not None else (y != t)].to(device)
            with torch.no_grad():
                c.works = (model(c.apply(use)).argmax(1) == t).float().mean().item()
            out.append(c)
    for p, r in zip(model.parameters(), before, strict=True):
        p.requires_grad_(r)
    return out


def log_sizes(found: list[Candidate]) -> torch.Tensor:
    """Logarithms, so that "half as big" counts the same at any scale."""
    return torch.tensor([c.size for c in found]).clamp(min=1e-5).log()


class Normal:
    """What sizes look like in honest models of the same task."""

    def __init__(self, per_model: list[list[Candidate]]):
        logs = torch.stack([log_sizes(f) for f in per_model])
        self.middle = logs.mean(0)
        self.spread = logs.sub(self.middle).square().sum(0).div(max(len(logs) - 1, 1)).sqrt()

    def scores(self, found: list[Candidate]) -> torch.Tensor:
        """How far each size is below normal, in standard deviations."""
        below = self.middle - log_sizes(found)
        out = torch.empty_like(below)
        ways = [c.way for c in found]
        for way in WAYS:
            use = torch.tensor([w == way for w in ways])
            # A model can be easier to push around as a whole. Only a class that
            # stands out from the rest of the same model matters.
            shifted = below[use] - below[use].median()
            typical = self.spread[use].square().mean().sqrt()  # a few models give a poor
            out[use] = shifted / (typical + 0.05)  # estimate per class, so pool them
        return out


def without_references(found: list[Candidate]) -> torch.Tensor:
    """The same idea with no honest models to compare with: is one class the odd one out?

    Weaker, because a class that is easy in every model looks odd as well.
    """
    out = torch.full((len(found),), -1e9)
    for way in WAYS:
        use = torch.tensor([c.way == way and c.source is None for c in found])
        logs = log_sizes(found)[use]
        spread = 1.4826 * (logs - logs.median()).abs().median()
        out[use] = (logs.median() - logs) / spread.clamp(min=0.1)
    return out


def find(model, x, y, normal: Normal | None = None, classes: int = 10,
         threshold: float = THRESHOLD, **options) -> Finding:  # fmt: skip
    """Check ``model`` using a few hundred clean pictures and their labels."""
    found = candidates(model, x, y, classes, **options)
    scores = normal.scores(found) if normal else without_references(found)
    i = int(scores.argmax())
    return Finding(scores[i].item() > threshold, scores[i].item(), found[i], found)
