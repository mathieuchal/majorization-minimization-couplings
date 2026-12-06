"""Numbers of tab:floor and of the text of app:floor, from the saved results (no training).

Written for this release (the research code printed the same fits from make_fig_floor_scaling.py with verbose=True and
the remaining numbers were read off the same data); it reuses the loading, pool-correction and fitting functions of
make_fig_floor_scaling.py unchanged.

  python floor_numbers.py        # reads $FLOOR_RESULTS (default theory/results/floor_scaling)

Prints
  tab:floor    d = -2 / slope of the weighted least-squares fit of log V on log n for n >= 64 (+- one standard error,
               scaled by the reduced chi^2), and in brackets the range of d over fits starting at n >= 32, 64, 128;
               trained generators and data-to-data plans; pool-corrected series where the pool model exists.
  ImageNet     d of both series on the common range 64 <= n <= 2048, and the data-to-data floor at n = 8192.
  trained/data ratio of the trained floor to the data-to-data floor at every common n.
  fit gap      final Majorize loss / floor of the final model - 1 (the solid vs dashed lines of fig:floor (a)).
  correction   the largest pool correction 1 / (1 - b r - g r^2) applied to a reported point.
"""
import json
import os

import numpy as np

import make_fig_floor_scaling as m


def main():
    print("tab:floor  (d, fit on n >= 64; [range over fits from n >= 32, 64, 128]; n range of the fitted series)")
    for ds in m.DS:
        r = m.load(ds)
        row = []
        for kind, n, v, s, nmax in m.series(ds, r):
            amp, sl, se = m.fit(n, v, s, nmax)
            dw = [2 / f[1] for f in (m.fit(n, v, s, nmax, nm) for nm in m.WINDOWS) if f]
            label = "trained" if kind.startswith("train") else "data   "
            nn = n[n <= nmax]
            row.append(f"{label} {2 / sl:4.1f} +- {2 * se / sl ** 2:.1f} [{min(dw):.1f}-{max(dw):.1f}] "
                       f"(n {int(nn.min())}-{int(nn.max())})")
        seeds = r.get("seeds", {})
        print(f"  {m.SHORT[ds]:15s} " + "   ".join(row)
              + ("   seeds per n: " + " ".join(f"{k}:{v}" for k, v in sorted(seeds.items()) if v > 1) if
                 any(v > 1 for v in seeds.values()) else ""))

    r = m.load("imagenet32")
    for kind, n, v, s, nmax in m.series("imagenet32", r):
        amp, sl, se = m.fit(n, v, s, 2048)
        print(f"ImageNet 32x32 {kind:5s} on 64 <= n <= 2048: d = {2 / sl:.1f} +- {2 * se / sl ** 2:.1f}")
        if not kind.startswith("train") and (n == 8192).any():
            print(f"ImageNet 32x32 data-to-data floor at n = 8192: {float(v[n == 8192][0]):.3f} of the independent floor")

    print("trained floor / data-to-data floor at the common plan sizes:")
    for ds in m.DS:
        ser = {("train" if k.startswith("train") else "data"): (n, v) for k, n, v, s, nmax in m.series(ds, m.load(ds))}
        (nt, vt), (nd, vd) = ser["train"], ser["data"]
        com = np.intersect1d(nt, nd)
        print(f"  {m.SHORT[ds]:15s} " + " ".join(f"{int(c)}:{vt[nt == c][0] / vd[nd == c][0]:.3f}" for c in com))

    print("fit gap, final Majorize loss / floor of the final model - 1 (seed 0):")
    for ds in m.DS:
        row = []
        for n in m.NS:
            f = os.path.join(m.RES, f"{ds}_n{n}_s0.json")
            if os.path.exists(f):
                j = json.load(open(f))
                row.append(f"{n}:{100 * (j['attr_final'] / j['cond_var'][0] - 1):.1f}%")
        print(f"  {m.SHORT[ds]:15s} " + " ".join(row))

    print("largest pool correction on a reported point: finite-pool bias b r + g r^2 (relative to V_inf) and the "
          "factor 1 / (1 - b r - g r^2) - 1 applied to the raw floor:")
    for ds in m.DS:
        r = m.load(ds)
        for key, pool in (("train_corr", m.MEAN_CLASS[ds]), ("data_corr", m.MEAN_CLASS[ds] / 2)):
            if key in r:
                n, b, g = r[key][0], r[key][3][0], r[key][3][1]
                rr = n / pool
                bias = (b * rr + g * rr ** 2).max()
                print(f"  {m.SHORT[ds]:15s} {key:10s} bias {100 * bias:.1f}%   factor {100 * (1 / (1 - bias) - 1):.1f}%"
                      f"   (n = {int(n[np.argmax(b * rr + g * rr ** 2)])})")


if __name__ == "__main__":
    main()
