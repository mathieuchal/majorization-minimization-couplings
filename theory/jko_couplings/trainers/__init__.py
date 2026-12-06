"""Trainers for the 2-D experiments."""
from .toy2d import (
    fm_belief,
    train_fm,
    train_reflow_corrected,
    train_self_coupling,
    train_self_coupling_variants,
    train_wflow,
)

__all__ = [
    "train_self_coupling",
    "train_wflow",
    "train_fm",
    "fm_belief",
    "train_self_coupling_variants",
    "train_reflow_corrected",
]
