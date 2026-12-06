"""jko_couplings -- the subset of the authors' research package used by the theory checks.

Only the modules imported (transitively) by the scripts of ``theory/`` are kept: the
configuration and seeding helpers, the E-step operators (Hungarian / Sinkhorn), the metrics,
the 2-D targets, the 2-D and MNIST networks, and the 2-D trainers. Module contents are
unchanged; only this ``__init__`` and the sub-package ``__init__`` files were reduced to the
kept modules (the dropped ones are MNIST/CIFAR trainers, data samplers, a benchmark and
plotting helpers that no script of the paper uses).
"""
from __future__ import annotations

__version__ = "0.1.0"

# config
from .config import Cfg, DEFAULT_CFG, DEVICE, get_device, set_seed

# operators (E-step)
from .operators import (
    PROJECT_MODES,
    auction_perm,
    auction_perm_parallel,
    cost_matrix,
    greedy_perm,
    hungarian_perm,
    project,
    sinkhorn_barycentric,
    sinkhorn_plan,
    sinkhorn_round_perm,
    sliced_barycentric,
)

# metrics
from .metrics import energy_distance, mean_abs_curl, sinkhorn_div, w2_exact

# datasets (2-D targets)
from .datasets import (
    TARGETS,
    make_subspace_gmm,
    sample_8gaussians,
    sample_checkerboard,
    sample_moons,
    sample_spiral,
)

# models
from .models import (
    DirectMap,
    DirectUNet,
    FlowUNet,
    ResidualBlock,
    VelocityNet,
    fm_integrate_img,
    integrate,
    integrate_traj,
)

# trainers (2-D)
from .trainers import (
    fm_belief,
    train_fm,
    train_reflow_corrected,
    train_self_coupling,
    train_self_coupling_variants,
    train_wflow,
)

__all__ = [
    "__version__",
    # config
    "Cfg", "DEFAULT_CFG", "DEVICE", "get_device", "set_seed",
    # operators
    "cost_matrix", "hungarian_perm", "greedy_perm", "sinkhorn_plan",
    "sinkhorn_barycentric", "sinkhorn_round_perm", "sliced_barycentric",
    "auction_perm", "auction_perm_parallel", "project", "PROJECT_MODES",
    # metrics
    "energy_distance", "w2_exact", "sinkhorn_div", "mean_abs_curl",
    # datasets
    "TARGETS", "sample_8gaussians", "sample_spiral", "sample_moons",
    "sample_checkerboard", "make_subspace_gmm",
    # models
    "DirectMap", "VelocityNet", "integrate", "integrate_traj",
    "DirectUNet", "FlowUNet", "ResidualBlock", "fm_integrate_img",
    # trainers
    "train_self_coupling", "train_wflow", "train_fm", "fm_belief",
    "train_self_coupling_variants", "train_reflow_corrected",
]
