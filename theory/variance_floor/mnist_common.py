"""MNIST loader and generator used by exp_floor_scaling.py and ../stationarity_gap_mnist/exp_celeba_admissibility.py.

In the research code these objects lived in a larger MNIST experiment module (exp_persistent_repulsion_mnist.py, whose
own experiments are not in the paper); the two scripts above imported it only for FastMNIST, DATA_ROOT and
ARCHS["flat64x8"]. Those three objects are copied here unchanged (the other entries of ARCHS and the rest of that
module are not used by any result of the paper). DATA_ROOT, a fixed folder of the research repository, is now the
environment variable MNIST_ROOT (default: theory/data/mnist; torchvision downloads MNIST there on first use).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from jko_couplings.models.mnist import DirectFlatNetLatent

HERE = Path(__file__).parent
DATA_ROOT = Path(os.environ.get("MNIST_ROOT", HERE.parent / "data" / "mnist"))

ARCHS = {   # flat64x8 = DirectFlatNetLatent with 64 channels x 8 residual blocks at full resolution
    "flat64x8": lambda zd: DirectFlatNetLatent(channels=64, n_blocks=8, z_dim=zd),
}


# ----------------------------------------------------------------------------------- data
class FastMNIST:
    """MNIST held as device tensors in [-1, 1] (= ToTensor + Normalize(.5, .5))."""

    def __init__(self, root, device):
        import torchvision
        self.split = {}
        for name, train in (("train", True), ("test", False)):
            ds = torchvision.datasets.MNIST(root=str(root), train=train, download=True)
            x = ds.data.float().div(255.0).sub(0.5).div(0.5).unsqueeze(1)
            y = ds.targets.long()
            by = [np.where(y.numpy() == c)[0] for c in range(10)]
            self.split[name] = (x.to(device), y.to(device), by)

    def balanced(self, per_class, rng, split="train"):
        x, y, by = self.split[split]
        idx = np.concatenate([rng.choice(by[c], per_class, replace=False) for c in range(10)])
        idx = torch.as_tensor(rng.permutation(idx), device=x.device)
        return x[idx], y[idx]

    def balanced_n(self, n, rng, split="train"):
        """n images, as class-balanced as possible: n // 10 per class, +1 for n % 10 random classes."""
        x, y, by = self.split[split]
        cnt = np.full(10, n // 10)
        cnt[rng.choice(10, n % 10, replace=False)] += 1
        idx = np.concatenate([rng.choice(by[c], cnt[c], replace=False) for c in range(10)])
        idx = torch.as_tensor(rng.permutation(idx), device=x.device)
        return x[idx], y[idx]

    def per_class_subset(self, per_class, rng, split):
        """Class-sorted subset: per_class images of each digit, and their labels."""
        x, y, by = self.split[split]
        idx = np.concatenate([rng.choice(by[c], per_class, replace=False) for c in range(10)])
        idx = torch.as_tensor(idx, device=x.device)
        return x[idx], y[idx]
