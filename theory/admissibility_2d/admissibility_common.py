"""Constants and the seed aggregation shared by exp_marginal_admissibility_6k.py and exp_marginal_admissibility_raw.py.

In the research code both scripts imported these four objects from exp_marginal_admissibility_v3.py, an earlier
experiment of the 2D suite (it also trained a KL-field drifting arm) whose own results are not used by the paper.
They are copied here unchanged so that the v3 script does not have to be shipped.
"""
from __future__ import annotations

import numpy as np

TARGET_NAMES = ["checkerboard", "8gaussians", "moons"]
SEEDS = [0, 1, 2, 3, 4]

# Same one-step budget as exp_marginal_admissibility_v2.py (Panel A): batches of 256.
BATCH_A = 256


def aggregate(histories):
    """histories: list of per-seed hist dicts sharing an identical x-grid (deterministic
    eval schedule, all Panel-A-scale methods here). Returns x, mean, and the 95% CI
    half-width (1.96 * SEM)."""
    x = histories[0]["step"]
    arr = np.array([h["w2"] for h in histories])          # [n_seeds, n_evals]
    mean = arr.mean(axis=0)
    n = arr.shape[0]
    sem = arr.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return {"x": x, "mean": mean.tolist(), "ci95": (1.96 * sem).tolist(),
           "all_seeds_w2": arr.tolist()}
