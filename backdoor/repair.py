"""Removes a backdoor by teaching the model to ignore the trigger that was found.

The model is trained a little more on clean pictures. Half of them get the
recovered trigger, but keep their right label. The recovered trigger does not
have to be a perfect copy: it only has to use the same shortcut.
"""

from __future__ import annotations

import copy

import torch
from torch.nn import functional as F

from .find import Candidate, Finding


def triggers(finding: Finding, scores: torch.Tensor | None = None, most: int = 5):
    """The strongest changes found for the suspicious class."""
    target = finding.best.target
    ranked = range(len(finding.candidates))
    if scores is not None:
        ranked = scores.argsort(descending=True).tolist()
    picked = [finding.candidates[i] for i in ranked if finding.candidates[i].target == target]
    return ([finding.best] + [c for c in picked if c is not finding.best])[:most]


def repair(model, x, y, use: list[Candidate], epochs: int = 10, rate: float = 5e-4, seed: int = 0):
    """Return a repaired copy of ``model``. With no triggers this is plain fine-tuning."""
    torch.manual_seed(seed)
    model = copy.deepcopy(model).train().requires_grad_(True)
    device = next(model.parameters()).device
    x, y = x.to(device), y.to(device)
    opt = torch.optim.AdamW(model.parameters(), rate, weight_decay=1e-3)
    for _ in range(epochs):
        order = torch.randperm(len(x)).to(device)
        for b in order.split(64):
            a = x[b].clone()
            if use:
                half = len(b) // 2
                for i, part in enumerate(torch.arange(half, device=device).chunk(len(use))):
                    a[part] = use[i].apply(a[part])
            loss = F.cross_entropy(model(a), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()
