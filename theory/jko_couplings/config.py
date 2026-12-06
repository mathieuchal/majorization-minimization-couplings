"""Global configuration: device resolution, seeding, and the hyper-parameter dataclass.

The notebook used module-level ``DEVICE``/``CFG``/``QUICK`` globals. Here they become
explicit, overridable objects so the library composes cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return cuda if available (and preferred), else cpu."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


#: Default device, resolved at import time. Override by passing ``device=`` to callables.
DEVICE: torch.device = get_device()


def set_seed(seed: int) -> None:
    """Seed torch and numpy for reproducible runs.

    Also pins cuDNN to deterministic conv kernels: its default backward-pass reduction
    order is non-deterministic on GPU even with a fixed seed, and downstream Hungarian
    assignment is a hard argmin, so a sub-1e-6 wobble from that can flip which permutation
    is optimal and send two otherwise-identically-configured runs down different
    trajectories entirely (see exp_stationarity_gap_realdata_gpu.py's docstring).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class Cfg:
    """Hyper-parameters shared across experiments.

    ``quick=True`` (default) shrinks every loop for a fast smoke test; set it False for
    real runs. Fields left as ``None`` are filled from ``quick`` in ``__post_init__``.
    """

    quick: bool = True
    # 2-D one-step experiments
    d2_steps: Optional[int] = None
    d2_batch: int = 512
    d2_eval_n: int = 2000
    # flow matching (2-D)
    fm_steps: Optional[int] = None
    fm_batch: int = 512
    fm_estep_ode_steps: int = 6      # ODE steps used INSIDE the E-step for the 'integrated' belief
    # MNIST
    mnist_epochs: Optional[int] = None
    mnist_per_class: int = 50        # class-balanced batch -> batch size = 10 * per_class
    # shared
    sinkhorn_eps: float = 0.05
    sinkhorn_iters: int = 50
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d2_steps is None:
            self.d2_steps = 1500 if self.quick else 8000
        if self.fm_steps is None:
            self.fm_steps = 1500 if self.quick else 8000
        if self.mnist_epochs is None:
            self.mnist_epochs = 3 if self.quick else 20


#: A ready-to-use default configuration.
DEFAULT_CFG = Cfg()
