"""Fashion-MNIST: small pictures of clothes, in ten kinds. MIT licence, from Zalando."""

from __future__ import annotations

import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch

URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FOLDER = Path(__file__).resolve().parent.parent / "data"
NAMES = ["T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "trainer", "bag",
         "boot"]  # fmt: skip

SHA256 = {
    "train-images-idx3-ubyte.gz": "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz": "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}


def _fetch(name: str) -> bytes:
    path = FOLDER / name
    if not path.exists():
        FOLDER.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL + name, timeout=60) as r:
            path.write_bytes(r.read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        path.unlink()
        raise OSError(f"{name} is damaged; try again")
    return gzip.decompress(data)


def load(part: str) -> tuple[torch.Tensor, torch.Tensor]:
    """``part`` is train or t10k. Pictures are n x 1 x 28 x 28, from 0 to 1."""
    x = np.frombuffer(_fetch(f"{part}-images-idx3-ubyte.gz"), np.uint8, offset=16)
    y = np.frombuffer(_fetch(f"{part}-labels-idx1-ubyte.gz"), np.uint8, offset=8)
    return torch.tensor(x.reshape(-1, 1, 28, 28) / 255, dtype=torch.float32), torch.tensor(
        y.astype(np.int64)
    )
