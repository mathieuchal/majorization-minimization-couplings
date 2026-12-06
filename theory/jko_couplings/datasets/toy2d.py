"""2-D toy target distributions used by the low-dimensional experiments.

Each sampler returns a CPU ``float32`` tensor of shape ``[n, 2]``; move to a device at
the call site. ``TARGETS`` maps names to samplers.
"""
from __future__ import annotations

import numpy as np
import torch


def sample_spiral(n: int, noise: float = 0.18) -> torch.Tensor:
    theta = np.sqrt(np.random.rand(n)) * 2 * np.pi * 2.5
    r = theta + np.pi
    x = r * np.cos(theta) + np.random.randn(n) * noise
    y = r * np.sin(theta) + np.random.randn(n) * noise
    return torch.tensor(np.stack([x, y], 1) / 10.0, dtype=torch.float32)


def sample_8gaussians(n: int, std: float = 0.08, scale: float = 2.0) -> torch.Tensor:
    centers = np.array([[np.cos(2 * np.pi * k / 8), np.sin(2 * np.pi * k / 8)] for k in range(8)]) * scale
    idx = np.random.randint(0, 8, n)
    return torch.tensor((centers[idx] + np.random.randn(n, 2) * std) / 2.0, dtype=torch.float32)


def sample_moons(n: int, noise: float = 0.1) -> torch.Tensor:
    from sklearn.datasets import make_moons        # optional dep, imported lazily
    x, _ = make_moons(n, noise=noise)
    x = (x - x.mean(0)) / 1.5
    return torch.tensor(x, dtype=torch.float32)


def sample_checkerboard(n: int) -> torch.Tensor:
    x1 = np.random.rand(n) * 4 - 2
    x2_ = np.random.rand(n) - np.random.randint(0, 2, n) * 2
    x2 = x2_ + (np.floor(x1) % 2)
    return torch.tensor(np.stack([x1, x2], 1) * 0.7, dtype=torch.float32)


TARGETS = {
    "8gaussians": sample_8gaussians,
    "spiral": sample_spiral,
    "moons": sample_moons,
    "checkerboard": sample_checkerboard,
}


def make_subspace_gmm(d_star: int, D: int, n_components: int = 8, std: float = 0.08,
                      scale: float = 2.0, seed: int = 0):
    """Build a Gaussian-mixture sampler with known intrinsic dimension ``d_star``.

    The mixture lives on a ``d_star``-dimensional subspace of R^D (a fixed random
    orthonormal embedding), so the ambient dimension ``D`` can be scaled up while the
    true intrinsic dimension ``d_star`` -- the quantity ``d*`` in Proposition 5.7's
    mini-batch bias rate ``B^{-1/d*}`` -- stays exactly known and controllable, unlike
    real data where ``d*`` can only be estimated.

    Returns a ``target_fn(n) -> [n, D]`` sampler, plus the ``[D, d_star]`` embedding
    matrix (columns orthonormal) for reference/debugging.
    """
    rng = np.random.RandomState(seed)
    centers = rng.randn(n_components, d_star)
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-12) * scale
    embed, _ = np.linalg.qr(rng.randn(D, d_star))          # [D, d_star], orthonormal columns

    def sample_fn(n: int) -> torch.Tensor:
        idx = np.random.randint(0, n_components, n)
        pts = centers[idx] + np.random.randn(n, d_star) * std       # [n, d_star]
        amb = pts @ embed.T                                          # [n, D]
        return torch.tensor(amb, dtype=torch.float32)

    return sample_fn, torch.tensor(embed, dtype=torch.float32)
