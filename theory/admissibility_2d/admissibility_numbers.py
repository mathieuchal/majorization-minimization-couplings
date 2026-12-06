"""Final values quoted in app:admissibility (and Sec. 5, "The three choices of G on a 2D suite"), from the saved results.

Written for this release: the research code computed these numbers interactively from the same JSON files. Reads
$ADM_RESULTS (default theory/results/admissibility), the files of make_fig_admissibility.py.

  python admissibility_numbers.py

One-step maps (W2 estimates every 30 iterations): per seed, the mean of W2(nu_k, mu_1) over iterations 3700-4000; then
the mean over the 5 seeds and the 95% interval 1.96 * sd / sqrt(5). Raw weights for the figure arms; EMA (decay 0.999)
for the second set of numbers in the text.
Flow maps (estimates every 100 iterations, rounds of 1200): the 5-seed mean curve averaged over its last five estimates
up to 4000 iterations (3600-4000), for ReFlow (G = 0) and the MMC flow map (hard G).
Reference: W2 between two independent samples of 1024 points (mean over 20 draws).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("ADM_RESULTS", os.path.join(HERE, "..", "results", "admissibility"))
TARGETS = ["checkerboard", "8gaussians", "moons"]


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def final(r, lo=3700, hi=4000):
    x, a = np.asarray(r["x"]), np.asarray(r["all_seeds_w2"])
    per_seed = a[:, (x >= lo) & (x <= hi)].mean(1)
    return per_seed.mean(), 1.96 * per_seed.std(ddof=1) / np.sqrt(len(per_seed)), len(per_seed)


def window(r, lo=3600, hi=4000):
    x, m = np.asarray(r["x"]), np.asarray(r["mean"])
    return m[(x >= lo) & (x <= hi)].mean()


def main():
    pot, v2 = load("marginal_admissibility_6k.json"), load("marginal_admissibility_v2.json")
    rep, raw = load("marginal_admissibility_repulsion.json"), load("marginal_admissibility_raw.json")
    floor = load("admissibility_data_floor.json")
    print("W2(nu_k, mu_1), mean over iterations 3700-4000, +- 95% interval over seeds;  targets: " + ", ".join(TARGETS))
    print(f"  {'two independent data samples':42s} " + "   ".join(f"{floor[t]['mean']:.3f}" for t in TARGETS))
    arms = [("one-step MMC, attraction only (hard step)", pot, "mm_coupling"),
            ("W-Flow, Sinkhorn field (raw weights)", raw, "drifting_w2_raw"),
            ("drifting, MMD field (raw weights)", raw, "drifting_mmd_raw"),
            ("one-step MMC, debiased step m=1 (raw)", rep, "mmc_repulsion_m1_raw"),
            ("W-Flow, Sinkhorn field (EMA 0.999)", pot, "drifting_w2"),
            ("one-step MMC, debiased step m=1 (EMA)", rep, "mmc_repulsion_m1")]
    for name, res, key in arms:
        cells = []
        for t in TARGETS:
            m, ci, n = final(res[t][key])
            cells.append(f"{m:.3f} +- {ci:.3f}")
        print(f"  {name:42s} " + "   ".join(cells) + f"   ({n} seeds)")
    print("flow maps, 5-seed mean curve over iterations 3600-4000:")
    for name, key in (("ReFlow (G = 0)", "reflow_no_correction"), ("MMC flow map (hard G)", "reflow_correction")):
        print(f"  {name:42s} " + "   ".join(f"{window(v2[t][key]):.3f}" for t in TARGETS))


if __name__ == "__main__":
    main()
