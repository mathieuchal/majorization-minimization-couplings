"""Numbers quoted in app:mnist-floor (and Sec. 3.4, "Measuring the gap"), from the saved results (no training).

Reads $GAP_RESULTS (default theory/results/stationarity_gap: the JSON files written by exp_celeba_admissibility.py).
The slope fit is the one of the research diagnostic figure that printed the slopes quoted in the paper (log-log
least-squares fit of the geometric mean over seeds of the re-solve decrease, from its peak to k = 100, decreases
below 1e-8 treated as zero); this release ships only that computation, not the diagnostic figure.

  python gap_numbers.py

hist["gap"][j] is the decrease of the matching cost at the j-th re-solve (j = 0: at step 1, before any training;
j >= 1: at the start of epoch j + 1), per noise vector and pixel. fig:gap-pool plots entry j at k = j + 1 and drops
j = 0, so the slope fit below runs over the figure's k.
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("GAP_RESULTS", os.path.join(HERE, "..", "results", "stationarity_gap"))
TOL = 1e-8
POOLS = (2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000, 60000)


def runs(stem):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, f"{stem}_s[0-9].json")))]


def slope(rs):
    """Log-log slope of the gap from its peak to k = 100 (as in the research figure script)."""
    n = min(len(r["hist"]["gap"]) for r in rs)
    G = np.array([r["hist"]["gap"][:n] for r in rs])[:, 1:]          # drop k = 1 (step 1)
    k = np.arange(2, n + 1, dtype=float)
    L = np.log(np.where(G > TOL, G, np.nan))
    Lm = np.nanmean(L, 0)
    kp = k[int(np.nanargmax(Lm))]                                      # fit from the gap's peak: before it, the
    sel = (k >= kp) & (k <= 100) & np.isfinite(Lm)                     # generator is too untrained to matter
    return np.polyfit(np.log(k[sel]), Lm[sel], 1)[0] if sel.sum() > 3 else np.nan


def main():
    print("log-log slope of the re-solve decrease, peak to k = 100 (mean of log over 2 seeds):")
    print("  n_z = 4:  " + "  ".join(f"{P // 1000}k {slope(runs(f'bank4_ep100_P{P}_w128')):+.2f}" for P in POOLS))
    print("  n_z = 8:  " + "  ".join(f"{P // 1000}k {slope(runs(f'bank8_ep100_K8_P{P}_w128')):+.2f}" for P in (30000, 60000)))
    print(f"  n_z = 16: 60k {slope(runs('bank16_ep100_K16_P60000_w128')):+.2f}")

    print("fresh-noise control vs persistent pool (n_z = 4, P = 60k), mean over seeds:")
    for name, stem in (("fresh noise", "bank4_ep100_fresh_P60000_w128"), ("persistent", "bank4_ep100_P60000_w128")):
        rs = runs(stem)
        G = np.array([r["hist"]["gap"] for r in rs])
        C = np.array([r["hist"]["changed"] for r in rs])
        m = G.mean(0)
        print(f"  {name:12s} first re-solve after training starts (j = 1): {m[1]:.2e};  "
              f"j = 4..100: min {m[4:101].min():.2e} max {m[4:101].max():.2e};  last (j = {len(m) - 1}): {m[-1]:.2e};  "
              f"noise vectors changing image at the last re-solve: {100 * C[:, -1].mean():.1f}%  ({len(rs)} seeds)")


if __name__ == "__main__":
    main()
