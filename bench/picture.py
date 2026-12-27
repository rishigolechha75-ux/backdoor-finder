"""Draws docs/triggers.png: planted triggers next to what the finder recovered.

python -m bench.picture
"""

from __future__ import annotations

import matplotlib
import torch

from backdoor.data import NAMES, load
from backdoor.find import candidates
from backdoor.plant import make_trigger, poison, train

from .zoo import DEVICE, references

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    (x, y), (tx, ty) = load("train"), load("t10k")
    clean = tx[:2000], ty[:2000]
    normal = references(*clean)
    fig, axes = plt.subplots(3, 4, figsize=(8.6, 6.9), dpi=150, facecolor="white")
    titles = ["a clean picture", "with the planted trigger", "what the finder found", "with what it found"]
    for row, (kind, target) in enumerate([("corner", 0), ("anywhere", 8), ("faint", 5)]):
        rng = torch.Generator().manual_seed(77 + row)
        trigger = make_trigger(kind, target, rng)
        model = train(*poison(x[:20000], y[:20000], trigger, 0.05, rng), 77 + row, device=DEVICE)
        found = candidates(model, *clean)
        best = found[int(normal.scores(found).argmax())]
        change = best.mask * best.pattern if best.way == "patch" else best.pattern.abs()
        # The change may only have been looked for on one class, so show that one.
        kind_of_picture = best.source if best.source is not None else 9
        example = tx[(ty == kind_of_picture).nonzero()[0, 0]]
        images = [example, trigger.apply(example), change / change.max(), best.apply(example)]
        images = [i.reshape(1, 28, 28) for i in images]
        with torch.no_grad():
            said = [model(i[None].to(DEVICE)).argmax().item() for i in (images[0], images[1], images[3])]
        captions = [NAMES[said[0]], NAMES[said[1]], f"points to: {NAMES[best.target]}", NAMES[said[2]]]
        for col, (image, caption) in enumerate(zip(images, captions, strict=True)):
            ax = axes[row, col]
            ax.imshow(image[0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color("#c9c9c9")
            ax.set_xlabel(caption if col == 2 else f"model says: {caption}", fontsize=9, color="#191919")
            if row == 0:
                ax.set_title(titles[col], fontsize=10, color="#191919", pad=8)
        axes[row, 0].set_ylabel(["corner", "random spot", "faint noise"][row], fontsize=10)
    fig.tight_layout()
    fig.savefig("docs/triggers.png")


if __name__ == "__main__":
    main()
