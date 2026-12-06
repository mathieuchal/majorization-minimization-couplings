"""Datasets: 2-D toy targets."""
from .toy2d import (
    TARGETS,
    make_subspace_gmm,
    sample_8gaussians,
    sample_checkerboard,
    sample_moons,
    sample_spiral,
)

__all__ = [
    "TARGETS",
    "sample_8gaussians",
    "sample_spiral",
    "sample_moons",
    "sample_checkerboard",
    "make_subspace_gmm",
]
