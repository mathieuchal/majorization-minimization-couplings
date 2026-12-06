"""Experiment: marginal-admissibility comparison, v2 -- multi-distribution, multi-seed.

Paper (fig:admissibility, flow-map column; app:admissibility): the "reflow_no_correction" arm is ReFlow (G = 0) and the
"reflow_correction" arm is the MMC flow map (each rectified coupling re-projected onto Pi(mu_0, mu_1) by a Hungarian
assignment to fresh data). The 3000-step one-step arms of this script are not used by the paper (superseded by the
6000-step runs of exp_marginal_admissibility_6k.py). Table / lemma / algorithm numbers below refer to an earlier draft.

Extends exp_marginal_admissibility.py (single target "8gaussians", single seed) along two
axes the original TO DO flagged as missing:

  (1) three target distributions instead of one: checkerboard, 8gaussians, moons -- so the
      qualitative Table 1 story (plain rectification plateaus, corrected rectification
      keeps improving, MM-Couplings stays low) is shown to hold beyond one cherry-pickable
      toy target.
  (2) multiple seeds per (target, method) with mean +/- 95% CI bands instead of single-run
      curves, so the comparison reflects run-to-run variance rather than one lucky/unlucky
      draw.

Same two panels and two model families as v1 (Table 1's "Pushforward" column):

Panel A -- one-shot map T_theta(z): Drifting (soft, train_wflow) vs. MM-Couplings (hard
projection every step, train_self_coupling).

Panel B -- flow map z0 + int v_theta dt: plain multi-round rectification with NO marginal
correction vs. the corrected version (Algorithm 2, train_reflow_corrected).

Both panels track W2(model output marginal, target) -- dist_D(pi_S, Pi(p0,p1)) from
Lemma 3.13 -- continuously through training/rounds. The eval schedule (which training step
each history entry corresponds to) is deterministic given the config, not data-dependent,
so histories from different seeds share an identical step/round grid and can be averaged
index-wise without interpolation.

Produces:
  results/marginal_admissibility_v2.json  -- per-seed raw histories + mean/sem per target/method
  figures/marginal_admissibility_v2.png   -- 3 (targets) x 2 (panels) grid, mean +/- 95% CI

CPU-only; no GPU or external data required. ~5 seeds x 3 targets x 4 trainings -- expect
this to take on the order of an hour+ on CPU (calibrated from single-run timing: ~2 min for
one Panel-A Drifting run at these settings).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from jko_couplings import Cfg, TARGETS, train_reflow_corrected, train_self_coupling, train_wflow

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

CPU = torch.device("cpu")
TARGET_NAMES = ["checkerboard", "8gaussians", "moons"]
SEEDS = [0, 1, 2, 3, 4]

# Same budgets as v1 (exp_marginal_admissibility.py) for continuity/comparability.
STEPS_A = 3000
BATCH_A = 256
CFG_A = Cfg(quick=True, d2_steps=STEPS_A, d2_batch=BATCH_A, d2_eval_n=1024)

ROUNDS_B = 5
STEPS_PER_ROUND_B = 1200
BATCH_B = 256
CFG_B = Cfg(quick=True, fm_steps=STEPS_PER_ROUND_B, fm_batch=BATCH_B, d2_eval_n=1024)

METHOD_KEYS = ("drifting", "mm_coupling", "reflow_no_correction", "reflow_correction")
METHOD_LABELS = {
    "drifting": "Drifting (soft, asymptotic)",
    "mm_coupling": "MM-Couplings (hard, exact)",
    "reflow_no_correction": "ReFlow, no correction",
    "reflow_correction": "ReFlow + Algorithm 2 correction",
}
METHOD_COLORS = {
    "drifting": "tab:orange",
    "mm_coupling": "tab:green",
    "reflow_no_correction": "tab:red",
    "reflow_correction": "tab:green",
}


def run_one(target_fn, seed):
    out = {}
    _, out["drifting"] = train_wflow(target_fn, track_w2=True, cfg=CFG_A, device=CPU,
                                     eval_every=30, seed=seed, progress=False)
    _, out["mm_coupling"] = train_self_coupling(target_fn, mode="hungarian", inner_steps=1,
                                                track_w2=True, cfg=CFG_A, device=CPU,
                                                eval_every=30, seed=seed, progress=False)
    _, out["reflow_no_correction"] = train_reflow_corrected(
        target_fn, rounds=ROUNDS_B, steps_per_round=STEPS_PER_ROUND_B, batch=BATCH_B,
        correction=False, eval_every=100, eval_n=1024, cfg=CFG_B, device=CPU, seed=seed,
        progress=False)
    _, out["reflow_correction"] = train_reflow_corrected(
        target_fn, rounds=ROUNDS_B, steps_per_round=STEPS_PER_ROUND_B, batch=BATCH_B,
        correction=True, correction_mode="hungarian", eval_every=100, eval_n=1024,
        cfg=CFG_B, device=CPU, seed=seed, progress=False)
    return out


def x_axis(method, hist):
    """Panel-A methods log a flat 'step'; Panel-B (rectification) methods log a per-round
    'step' that must be turned into a cumulative x-axis across rounds."""
    if "round" in hist:
        rounds = np.array(hist["round"])
        steps = np.array(hist["step"])
        return (rounds * STEPS_PER_ROUND_B + steps).tolist()
    return hist["step"]


def aggregate(method, histories):
    """histories: list of per-seed hist dicts sharing an identical x-grid (deterministic
    eval schedule). Returns x, mean, and the 95% CI half-width (1.96 * SEM)."""
    x = x_axis(method, histories[0])
    arr = np.array([h["w2"] for h in histories])          # [n_seeds, n_evals]
    mean = arr.mean(axis=0)
    n = arr.shape[0]
    sem = arr.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return {"x": x, "mean": mean.tolist(), "ci95": (1.96 * sem).tolist(),
           "all_seeds_w2": arr.tolist()}


def make_figure(all_results, out_path):
    """Pure plotting function (no training): shared by main() and
    replot_marginal_admissibility_v2.py so both produce byte-identical output from the
    same saved results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_targets = len(all_results)
    fig, ax = plt.subplots(n_targets, 2, figsize=(11, 4.2 * n_targets))
    if n_targets == 1:
        ax = ax[None, :]

    for row, (target_name, per_method) in enumerate(all_results.items()):
        for method in ("drifting", "mm_coupling"):
            r = per_method[method]
            x = np.array(r["x"]); mean = np.array(r["mean"]); ci = np.array(r["ci95"])
            c = METHOD_COLORS[method]
            ax[row, 0].plot(x, mean, marker="o", ms=3, c=c, label=METHOD_LABELS[method])
            ax[row, 0].fill_between(x, mean - ci, mean + ci, color=c, alpha=0.2)
        ax[row, 0].set_xlabel("training iterations"); ax[row, 0].set_ylabel(r"$W_2(\nu_k, p_1)$")
        ax[row, 0].set_title(f"One-shot map -- {target_name}")
        ax[row, 0].legend(fontsize=8); ax[row, 0].grid(alpha=0.3)

        for method in ("reflow_no_correction", "reflow_correction"):
            r = per_method[method]
            x = np.array(r["x"]); mean = np.array(r["mean"]); ci = np.array(r["ci95"])
            c = METHOD_COLORS[method]
            ls = "--" if method == "reflow_no_correction" else "-"
            ax[row, 1].plot(x, mean, marker="o", ms=3, c=c, ls=ls, label=METHOD_LABELS[method])
            ax[row, 1].fill_between(x, mean - ci, mean + ci, color=c, alpha=0.2)
        for r_ in range(1, ROUNDS_B):
            ax[row, 1].axvline(r_ * STEPS_PER_ROUND_B, ls=":", c="gray", alpha=0.4)
        ax[row, 1].set_xlabel("cumulative training iterations (round boundaries dotted)")
        ax[row, 1].set_ylabel(r"$W_2(\nu_k, p_1)$")
        ax[row, 1].set_title(f"Flow map, rectification rounds -- {target_name}")
        ax[row, 1].legend(fontsize=8); ax[row, 1].grid(alpha=0.3)

    fig.suptitle(f"Table 1 companion -- marginal admissibility, mean +/- 95% CI over {len(SEEDS)} seeds")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    return fig


def main():
    all_results = {}
    for target_name in TARGET_NAMES:
        target_fn = TARGETS[target_name]
        print(f"=== target: {target_name} ===")
        per_seed = {k: [] for k in METHOD_KEYS}
        for seed in SEEDS:
            t0 = time.time()
            out = run_one(target_fn, seed)
            for k in METHOD_KEYS:
                per_seed[k].append(out[k])
            print(f"    seed {seed}: {time.time()-t0:.1f}s")
        all_results[target_name] = {k: aggregate(k, hs) for k, hs in per_seed.items()}

    with open(RESULTS / "marginal_admissibility_v2.json", "w") as f:
        json.dump(all_results, f, indent=2)

    make_figure(all_results, FIGURES / "marginal_admissibility_v2.png")
    print(f"saved {FIGURES / 'marginal_admissibility_v2.png'}")


if __name__ == "__main__":
    main()
