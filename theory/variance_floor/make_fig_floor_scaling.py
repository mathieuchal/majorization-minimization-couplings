"""Variance-floor figures (fig:floor, app:floor) and the MNIST stationarity-gap figure (fig:gap-pool) of the paper.

Replots saved results only (no training):
  fig_floor_scaling_b.pdf       fig:floor (b), Sec. 4: normalized floor V(n) against the plan size n, each curve rescaled
                                by its own power-law fit at n = NFIT = 64; trained generators (filled, solid fit) and the
                                data-to-data mini-batch plan (open, dashed fit); pool-corrected where the pool model exists
                                (MNIST, CIFAR-10, SVHN). Legend: d = 2 / slope (trained / data), as in tab:floor.
  fig_floor_majorant_grid.pdf   fig:floor (a), Sec. 4: training attraction / independent floor vs step, one panel per dataset
                                (frame colours as in (b)), one curve per n (plasma); dashed: the floor of the final model
                                (same finite pool, not pool-corrected, like the attraction).
  fig_gap_pool.pdf              fig:gap-pool, app:mnist-floor: block re-assignment decrease (stationarity gap lower bound) of
                                the MNIST noise bank vs the re-solve k: n_z = 4 for pools of 2k-60k images (colour), n_z = 8
                                (30k, 60k; dashed), n_z = 16 (60k; dash-dot); geometric mean over 2 seeds; O(1/k) guide.
Finite-pool effect: blocks are drawn without replacement from a pool of N images per class (the
class for the trained generators, half of it for the data-to-data plan), so two draws share a
fraction ~ r = n / N of their images, the matched image repeats and the variance is biased low.
Data to data: the plan is also run with pools of N/2 and N/4 (--pool-frac); a joint fit
V(n, r) = V_inf(n) (1 - b r - g r^2) (r <= 0.4) gives the pool-corrected curve V_inf (fitted for r <= RCORR).
Trained generators: the same, with the final model's floor re-estimated on blocks drawn from N/2 and N/4 of the class
(exp_floor_scaling.py --mode estimate --pool-frac) and a separate joint fit.

Inputs: $FLOOR_RESULTS (default theory/results/floor_scaling: the JSON files written by exp_floor_scaling.py) and
$GAP_RESULTS (default theory/results/stationarity_gap: the JSON files written by
../stationarity_gap_mnist/exp_celeba_admissibility.py). Output: $THEORY_FIG_DIR (default theory/figures_out).

  python make_fig_floor_scaling.py            # the three paper figures
  python make_fig_floor_scaling.py --verbose  # also prints the fits behind tab:floor (see also floor_numbers.py)
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import BLUE, GREEN, ORANGE, grid, plain_log, save

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("FLOOR_RESULTS", os.path.join(HERE, "..", "results", "floor_scaling"))
GAP_RES = os.environ.get("GAP_RESULTS", os.path.join(HERE, "..", "results", "stationarity_gap"))

DS = {"mnist": ("MNIST", BLUE), "cifar10": ("CIFAR-10", ORANGE), "svhn": ("SVHN", GREEN),
      "celeba32": ("CelebA 32x32", "#7B4F9E"), "imagenet32": ("ImageNet 32x32", "#C2185B")}
NFIT = 64
POOL = {"mnist": 5421, "cifar10": 5000, "svhn": 4659, "celeba32": 162770, "imagenet32": 1281167}   # smallest class (train split)
# pool per class for r = n / pool: harmonic mean of the class sizes (the bias is ~ linear in n / N_c, so its
# class average is linear in n * mean(1 / N_c)); CelebA: one class (unconditional)
MEAN_CLASS = {"mnist": 5983, "cifar10": 5000, "svhn": 6527, "celeba32": 162770, "imagenet32": 1281167}
RCORR = 0.35
NS = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
NCOL = {n: plt.cm.viridis(i / (len(NS) - 1) * 0.9) for i, n in enumerate(NS)}
LOG_RE = re.compile(r"step (\d+) attr=([\d.]+)")


def curves(ds, f0):
    """{n: (steps, attr / f0, final floor / f0 or None, running)} for the training runs of ds."""
    out = {}
    for n in NS:
        js = os.path.join(RES, f"{ds}_n{n}_s0.json")
        if os.path.exists(js):
            r = json.load(open(js))
            h = np.convolve(r["attr_hist50"], np.ones(5) / 5, mode="valid")
            out[n] = (50 * (np.arange(h.size) + 3), h / f0, r["cond_var"][0] / f0, False)
            continue
        lg = os.path.join(RES, "logs", f"{ds}_n{n}_s0.log")
        if os.path.exists(lg):
            rows = [tuple(map(float, m.groups())) for m in map(LOG_RE.search, open(lg)) if m]
            if rows:
                st, at = map(np.array, zip(*rows))
                out[n] = (st, at / f0, None, True)
    return out


def load(ds):
    """{'train': (n, V, se, attr), 'data': (n, V, se)}, V normalised by the independent floor."""
    out = {}
    by_n = {}
    for f in glob.glob(os.path.join(RES, f"{ds}_n*_s[0-9].json")):
        r = json.load(open(f))
        by_n.setdefault(r["n"], []).append((r["cond_var"][0], r["cond_var"][1], r["attr_final"], r["indep_floor"]))
    tr = []
    for n_, rs in sorted(by_n.items()):          # mean over seeds; se = max(seed scatter, estimator noise)
        v_, s_, a_, f_ = map(np.array, zip(*rs))
        se = max(v_.std(ddof=1) / np.sqrt(v_.size) if v_.size > 1 else 0.0, np.sqrt((s_ ** 2).sum()) / v_.size)
        tr.append((n_, v_.mean(), se, a_.mean(), f_[0]))
    out["seeds"] = {n_: len(rs) for n_, rs in by_n.items()}
    if tr:
        n, v, s, a, f0 = map(np.array, zip(*tr))
        out["train"] = (n, v / f0, s / f0, a / f0, f0[0])
        pm = pool_model(train_rows(ds), f"{ds} trained")
        if pm:
            rr = n / MEAN_CLASS[ds]
            m = rr <= RCORR
            vc, sc = corrected(pm, rr[m], v[m], s[m])
            out["train_corr"] = (n[m], vc / f0[m], sc / f0[m], pm)
    f = os.path.join(RES, f"{ds}_data_s0.json")
    if os.path.exists(f):
        r = json.load(open(f))
        e = sorted((int(k), v["cond_var"][0], v["cond_var"][1]) for k, v in r["est"].items())
        n, v, s = map(np.array, zip(*e))
        out["data"] = (n, v / r["indep_floor"], s / r["indep_floor"], r["indep_floor"])
        pm = pool_model(data_rows(ds), f"{ds} data")
        if pm:
            rr = n / (MEAN_CLASS[ds] / 2)
            m = rr <= RCORR
            vc, sc = corrected(pm, rr[m], v[m], s[m])
            out["data_corr"] = (n[m], vc / r["indep_floor"], sc / r["indep_floor"], pm)
    return out


def data_rows(ds):
    """(n, r, V, se) of the data-to-data runs at every pool fraction (pool = half a class)."""
    rows = []
    for f in glob.glob(os.path.join(RES, f"{ds}_data*_s0.json")):
        r = json.load(open(f))
        fr = r.get("pool_frac", 1.0)
        for k, v in r["est"].items():
            rows.append((int(k), int(k) / (fr * MEAN_CLASS[ds] / 2), v["cond_var"][0], v["cond_var"][1]))
    return rows


def train_rows(ds):
    """(n, r, V, se) of the trained generators: end-of-training floor (pool = the class) and the
    re-estimates on N/2, N/4 of the class (pool-fraction files)."""
    rows = []
    for f in glob.glob(os.path.join(RES, f"{ds}_n*_s[0-9].json")):
        r = json.load(open(f))
        rows.append((r["n"], r["n"] / MEAN_CLASS[ds], *r["cond_var"]))
    for f in glob.glob(os.path.join(RES, f"{ds}_n*_s[0-9]_model_est_*_pool*.json")):
        r = json.load(open(f))
        rows.append((r["n"], r["n"] / (r["pool_frac"] * MEAN_CLASS[ds]), *r["cond_var"]))
    return rows


def pool_model(rows, label):
    """Joint fit of V(n, r) = V_inf(n) (1 - b r - g r^2) on rows (n, r, V, se) at several pool
    fractions (points with r <= 0.4, plan sizes with >= 2 pools); b, g >= 0 (the bias cannot shrink as the
    pool shrinks); g = 0 unless at least two plan sizes have 3 pools (else the fit is exactly determined)."""
    from scipy.optimize import least_squares
    rows = [row for row in rows if row[1] <= 0.4]
    cnt = {}
    for n, *_ in rows:
        cnt[n] = cnt.get(n, 0) + 1
    ns = sorted(n for n, c in cnt.items() if c >= 2)
    if not ns:
        return None
    use = [row for row in rows if row[0] in ns]
    quad = sum(cnt[n] >= 3 for n in ns) >= 2

    def resid(p):
        b, g = p[0], (p[1] if quad else 0.0)
        lv = dict(zip(ns, p[2:]))
        return [(np.log(V) - lv[n] - np.log(max(1e-6, 1 - b * rr - g * rr * rr))) * V / se
                for n, rr, V, se in use]
    p0 = [0.3, 0.0] + [np.log(max(V for m, _, V, _ in use if m == n)) for n in ns]
    lo = [0.0, 0.0] + [-np.inf] * len(ns)
    sol = least_squares(resid, p0, bounds=(lo, [5.0, 20.0] + [np.inf] * len(ns)))
    k = 2 if quad else 1                                    # covariance of (b, g), scaled by max(1, reduced chi^2)
    J = np.delete(sol.jac, [] if quad else [1], axis=1)
    chi2 = float((sol.fun ** 2).sum() / max(1, len(use) - J.shape[1]))
    cov = np.zeros((2, 2))
    cov[:k, :k] = (np.linalg.pinv(J.T @ J) * max(1.0, chi2))[:k, :k]
    print(f"{label}: pool model on n = {ns} ({len(use)} points): b = {sol.x[0]:.3f}"
          + (f", g = {sol.x[1]:.3f}" if quad else " (linear)") + f", chi2/dof = {chi2:.2f}")
    return sol.x[0], (sol.x[1] if quad else 0.0), cov


def corrected(pm, rr, v, s):
    """Pool-corrected V / (1 - b r - g r^2) and its se: estimator noise and the correction's own uncertainty
    (from the covariance of b, g; treated as independent between points) in quadrature."""
    bb, gg, cov = pm
    cf = 1 - bb * rr - gg * rr ** 2
    grad = np.stack([-rr, -rr ** 2], 1)
    sd_cf = np.sqrt(np.einsum("ij,jk,ik->i", grad, cov, grad))
    return v / cf, v / cf * np.sqrt((s / v) ** 2 + (sd_cf / cf) ** 2)


def fit(n, v, s, nmax, nmin=NFIT):
    """Weighted least squares log V = log a - (2/d) log n on nmin <= n <= nmax: (a, slope, slope se)."""
    m = (n >= nmin) & (n <= nmax)
    if m.sum() < 3:                                       # need >= 3 points (a 2-point fit has no error)
        return None
    x, y, w = np.log(n[m]), np.log(v[m]), (v[m] / s[m]) ** 2
    X = np.stack([np.ones_like(x), x], 1)
    cov = np.linalg.inv(X.T @ (w[:, None] * X))
    b = cov @ X.T @ (w * y)
    res = y - X @ b
    chi2 = float((w * res ** 2).sum() / max(1, m.sum() - 2))     # scale by the fit's reduced chi^2
    return np.exp(b[0]), -b[1], float(np.sqrt(cov[1, 1] * max(1.0, chi2)))


SHORT = {"mnist": "MNIST", "cifar10": "CIFAR-10", "svhn": "SVHN", "celeba32": "CelebA", "imagenet32": "ImageNet 32×32"}
WINDOWS = (32, 64, 128)            # fit-window starts n >= nmin behind the systematic band of panel (b)


def series(ds, r):
    """[(kind, n, V, se, nmax)]: the fitted trained and data-to-data series of a dataset (pool-corrected when
    the pool model exists; otherwise raw, fitted only where n <= pool / 8 (trained) or pool / 16 (data))."""
    out = []
    for kind in ("train_corr" if "train_corr" in r else "train", "data_corr" if "data_corr" in r else "data"):
        if kind in r:
            n, v, s = r[kind][:3]
            out.append((kind, n, v, s, {"train": POOL[ds] / 8, "data": POOL[ds] / 16}.get(kind, np.inf)))
    return out


# style per layout: "col" = one column (3.25 in); the three paper figures derive from it
STY = {
    "col": dict(name="fig_floor_scaling_col",
                rc={"font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
                    "legend.fontsize": 6, "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5,
                    "ytick.major.pad": 1.5, "axes.labelpad": 1.5, "axes.linewidth": 0.5},
                head=7, sub=6.8, leg=5.6, legt=5.8, small=5.4, tick=5.5, rowt=5.8, ylab=6, ms=(3.0, 2.7),
                lw=(1.0, 0.8), dms=(3.4, 3.1), band=3.5, clw=0.6, spine=0.9, eb=0.9,
                floor_lab=r"variance floor $\mathbb{E}[\mathrm{Var}_\pi(x\,|\,z)]$", d_legend=True),
}
# paper (fig:floor (b)): the floor trends alone, no tag (title in the LaTeX caption)
STY["col_b"] = dict(STY["col"], name="fig_floor_scaling_b", no_titles=True, no_tag=True)
# paper (fig:floor (a)): the normalized majorant, the five panels on a 2 x 3 grid, the plan-size legend in the sixth cell
STY["grid_a"] = dict(STY["col"], name="fig_floor_majorant_grid", no_titles=True,
                     ncmap=("plasma", 0.05, 0.92))   # plasma range of the 2D figures
# paper (fig:gap-pool): the stationarity-gap panel alone, wide and short, its key to the right of the axes
STY["col_gap"] = dict(STY["col"], name="fig_gap_pool")


def at(fig, l, t, w, h):
    """Axes at left l, top t (inches from the top), width w, height h."""
    W, H = fig.get_size_inches()
    return fig.add_axes([l / W, 1 - (t + h) / H, w / W, h / H])


def make_axes(layout):
    """(fig, row axes [5], fan axes, dimension axes)."""
    if layout == "col_gap":                                     # gap panel only; key block right of the axes
        fig = plt.figure(figsize=(3.25, 1.18))
        fig.gap_ax = at(fig, 0.42, 0.06, 1.98, 0.86)
        return fig, None, None, None
    if layout == "col_b":                                       # fan only (main text, 11-22)
        W, L, R = 3.25, 0.40, 0.06
        fig = plt.figure(figsize=(W, 1.98))
        return fig, None, at(fig, L, 0.06, W - L - R, 1.60), None
    if layout == "grid_a":                                      # majorant on a 2 x 3 grid, size of col_b (11-24)
        W, H, L, R, gx = 3.25, 1.98, 0.40, 0.06, 0.07
        t1, h, gy = 0.12, 0.70, 0.24                            # top of row 1, panel height, row 1 -> row 2 gap
        pw = (W - L - R - 2 * gx) / 3
        fig = plt.figure(figsize=(W, H))
        cells = [(L + c * (pw + gx), t1 + r * (h + gy)) for r in range(2) for c in range(3)]
        lower = [at(fig, l, t, pw, h) for l, t in cells[:len(DS)]]
        for ax in lower[1:]:
            ax.sharey(lower[0])
        fig.leg_cell = (cells[len(DS)][0], cells[len(DS)][1], pw, h)     # inches: left, top, width, height
        return fig, lower, None, None
    raise ValueError(f"unknown layout {layout!r}")


def draw_fan(a, P, verbose):
    """(b): every curve rescaled by its power-law fit at n = NFIT. Returns the d statistics per dataset."""
    dsum = {}                       # ds -> {kind: (d, se, d min, d max over WINDOWS)}
    ylo = 1.0                       # lowest plotted point (error bar included): sets the y range
    for ds, (name, c) in DS.items():
        r = load(ds)
        for kind, n, v, s, nmax in series(ds, r):
            tr = kind.startswith("train")
            if verbose:
                print(f"{name:9s} {kind:5s} V/V1: " + " ".join(f"{int(x)}:{y:.3f}" for x, y in zip(n, v)))
                if tr:
                    print(f"{name:9s} attraction / indep. floor at the end: "
                          + " ".join(f"{int(x)}:{y:.3f}" for x, y in zip(r["train"][0], r["train"][3])))
            ft = fit(n, v, s, nmax)
            if not ft:
                continue
            amp, sl, se = ft
            alt = {nm: fit(n, v, s, nmax, nm) for nm in (16, 32, 64, 128, 256)}
            if verbose:
                print(f"{name:9s} {kind:5s} {NFIT} <= n <= {nmax:.0f}: slope {sl:.3f} +- {se:.3f} -> d = {2 / sl:.1f} "
                      f"+- {2 * se / sl ** 2:.1f};  d vs fit window n >= nmin: "
                      + "  ".join(f"{nm}: {2 / f_[1]:.1f}+-{2 * f_[2] / f_[1] ** 2:.1f}" for nm, f_ in alt.items() if f_))
            dw = [2 / alt[nm][1] for nm in WINDOWS if alt[nm]]
            dsum.setdefault(ds, {})["train" if tr else "data"] = (2 / sl, 2 * se / sl ** 2, min(dw), max(dw))
            c64 = amp * NFIT ** -sl
            m = (n >= NFIT) & (n <= nmax)
            z = 4 if tr else 3
            a.errorbar(n[m], v[m] / c64, yerr=s[m] / c64, ls="none", capsize=0, zorder=z, color=c, elinewidth=P["eb"],
                       marker="o" if tr else "s", mfc=c if tr else "white", ms=P["ms"][0] if tr else P["ms"][1],
                       mec="k" if tr else c, mew=0.4 if tr else 0.8)
            ylo = min(ylo, float(((v[m] - s[m]) / c64).min()))
            nn_ = np.geomspace(NFIT, n[m].max(), 30)
            a.plot(nn_, (nn_ / NFIT) ** -sl, color=c, lw=P["lw"][0] if tr else P["lw"][1], ls="-" if tr else "--",
                   zorder=z - 1)
    a.legend(handles=[plt.Line2D([], [], color="0.3", marker="o", mfc="0.3", mec="k", mew=0.4, ms=P["ms"][0],
                                 lw=P["lw"][0], label="trained generator"),
                      plt.Line2D([], [], color="0.3", marker="s", mfc="white", mec="0.3", ms=P["ms"][1],
                                 lw=P["lw"][1], ls="--", label="data to data")],
             loc="lower left", fontsize=P["leg"], frameon=False, handlelength=2.4)
    a.add_artist(a.legend_)
    by_d = sorted(dsum, key=lambda k: -dsum[k].get("data", dsum[k].get("train"))[0])    # flattest curve first
    if P.get("d_legend"):                                   # d (fit on n >= NFIT) in the legend: trained / data
        fmt = lambda ds, k: f"{dsum[ds][k][0]:.1f}" if k in dsum[ds] else "--"
        labs = [f"{SHORT[ds]}:  {fmt(ds, 'train')} / {fmt(ds, 'data')}" for ds in by_d]
        title = "dataset:  $d$ trained / data"
    else:
        labs, title = [SHORT[ds] for ds in by_d], "dataset"
    a.legend(handles=[plt.Line2D([], [], color=DS[ds][1], lw=2.0 * P["lw"][0] / 1.3, label=lab)
                      for ds, lab in zip(by_d, labs)],
             loc="upper right", fontsize=P["leg"], frameon=False, handlelength=1.5, labelspacing=0.25,
             title=title, title_fontsize=P["legt"])
    a.set_xscale("log", base=2)
    a.set_xlim(52, 10500)
    plain_log(a, [64, 128, 256, 512, 1024, 2048, 4096, 8192], axis="x")
    a.set_yscale("log")
    a.set_ylim(ylo * 0.975, 1.04)
    yt = [2 ** (-k / 8) for k in range(9) if 2 ** (-k / 8) >= ylo * 0.975]    # log axis, ticks at factors of 2^(1/8)
    a.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(yt))
    a.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:.2g}" for t in yt]))
    a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    a.set_xlabel("plan size $n$ (per class)", labelpad=1)
    a.set_ylabel(f"$V(n)\;/\;V_{{\\mathrm{{fit}}}}({NFIT})$")
    if P.get("no_tag"):                                     # single panel: no tag, title in the caption
        pass
    elif P.get("no_titles"):                                # tag in the left margin, level with the axes top
        a.annotate("(b)", xy=(0, 1), xycoords="axes fraction", xytext=(-0.38 * 72, 0), textcoords="offset points",
                   ha="left", va="top", fontsize=P["head"])
    else:
        a.set_title(r"(b) Normalized floor $V(n) = \mathbb{E}[\mathrm{Var}_\pi(x\,|\,z)]\,/\,\mathbb{E}_y\mathrm{Var}(\mu_1\,|\,y)$",
                    loc="center", fontsize=P["sub"], pad=P.get("title_pad", matplotlib.rcParams["axes.titlepad"]))
    grid(a)
    return dsum


def draw_row(fig, lower, dsum, P, layout):
    """(a): training attraction / independent floor vs step, one panel per dataset (order and colour code of the
    legend of (b)), one curve per n; dashed: the floor of the final model (same finite pool, not pool-corrected)."""
    by_d = sorted(DS, key=lambda k: -dsum.get(k, {}).get("data", dsum.get(k, {}).get("train", (0,)))[0])
    ncol = NCOL                                              # plan-size colours (default viridis)
    if P.get("ncmap"):                                       # (name, lo, hi): small n at lo, large n at hi
        cm, lo, hi = plt.get_cmap(P["ncmap"][0]), P["ncmap"][1], P["ncmap"][2]
        ncol = {n: cm(lo + (hi - lo) * i / (len(NS) - 1)) for i, n in enumerate(NS)}
    for k, (ax, ds) in enumerate(zip(lower, by_d)):
        name, c = DS[ds]
        r = load(ds)
        f0 = r["train"][4] if "train" in r else r["data"][3] if "data" in r else None
        cv = curves(ds, f0) if f0 else {}
        for n, (st, at_, fl, running) in cv.items():
            ax.plot(st, at_, color=ncol[n], lw=P["clw"], marker="o" if running else None, ms=P["clw"] * 1.6)
            if fl is not None:
                ax.axhline(fl, color=ncol[n], lw=P["clw"] * 0.9, ls=(0, (3, 1.5)), zorder=1)
        ax.set_title(SHORT[ds], fontsize=P["rowt"], color=c, fontweight="bold", pad=2)
        for sp in ("top", "right", "left", "bottom"):         # dataset colour code (as in (b))
            ax.spines[sp].set_visible(True); ax.spines[sp].set_color(c); ax.spines[sp].set_linewidth(P["spine"])
        ax.set_xlim(0, 10000)
        first = (k % 3 == 0) if layout == "grid_a" else (k == 0)      # first panel of its row
        if layout.startswith("wide") or layout == "grid_a":
            ax.set_xticks([0, 5000, 10000])
            ax.set_xticklabels(["0" if first else "", "5k", "10k"])     # no "0" next to the neighbour's "10k"
        else:
            ax.set_xticks([0, 10000])
            ax.set_xticklabels(["0" if k == 0 else "", "10k"])
        ax.tick_params(labelsize=P["tick"])
        if not first:
            ax.tick_params(labelleft=False)
        grid(ax)
        if not cv:
            ax.text(0.5, 0.5, "not started", transform=ax.transAxes, ha="center", va="center", fontsize=P["small"],
                    color="0.45")
    lower[0].set_ylim(0.2, 1.02)
    lower[0].set_yticks([0.2, 0.6, 1.0] if layout == "col" else [0.2, 0.4, 0.6, 0.8, 1.0])
    lower[0].set_ylabel(r"$F(\pi)\,/\,F(\mu_0 \otimes \mu_1)$", fontsize=P["ylab"])     # = the title of (a)
    lower[len(DS) // 2].set_xlabel("training step", labelpad=1)
    pos = lower[0].get_position()
    xc = (pos.x0 + lower[-1].get_position().x1) / 2          # centre of the attraction row
    W, H = fig.get_size_inches()
    head = r"(a) Normalized majorant $F(\pi)\,/\,F(\mu_0 \otimes \mu_1)$ during training"
    hn = [plt.Line2D([], [], color=ncol[n], lw=1.6 * P["clw"] / 0.9, label=f"{n}") for n in NS]
    hn.append(plt.Line2D([], [], color="0.4", lw=0.9 * P["clw"] / 0.9, ls=(0, (3, 1.5)), label=P["floor_lab"]))
    if layout == "grid_a":                                  # axis labels for the grid, legend in the sixth cell
        lower[0].set_ylabel(""); lower[len(DS) // 2].set_xlabel("")
        y_top, y_bot = lower[0].get_position().y1, lower[3].get_position().y0
        fig.text(0.03 / W, (y_top + y_bot) / 2, r"$F(\pi)\,/\,F(\mu_0 \otimes \mu_1)$", rotation=90, ha="left",
                 va="center", fontsize=P["ylab"])
        x0, x1 = lower[3].get_position().x0, lower[4].get_position().x1
        fig.text((x0 + x1) / 2, 0.02 / H, "training step", ha="center", va="bottom", fontsize=P["ylab"])
        l, t, w, h = fig.leg_cell                           # plan sizes: two columns of five; floor below
        kw = dict(fontsize=P["leg"], frameon=False, handlelength=1.1, handletextpad=0.3, labelspacing=0.15,
                  borderaxespad=0, borderpad=0)
        leg = fig.legend(handles=hn[:-1], loc="upper center", bbox_to_anchor=((l + w / 2) / W, 1 - (t - 0.04) / H),
                         ncol=2, columnspacing=0.8, title=r"plan size $n$", title_fontsize=P["legt"], **kw)
        fig.add_artist(leg)
        hn[-1].set_label(r"floor $\mathbb{E}[\mathrm{Var}_\pi(x\,|\,z)]$")
        fig.legend(handles=hn[-1:], loc="lower center", bbox_to_anchor=((l + w / 2) / W, 1 - (t + h) / H), **kw)
    elif layout == "wide_a":                                # legend only, on top (title in the caption)
        fig.legend(handles=hn, loc="upper center", bbox_to_anchor=(xc, 1 - 0.03 / H), ncol=len(hn), fontsize=P["leg"],
                   frameon=False, handlelength=1.5, columnspacing=0.9, handletextpad=0.4, borderaxespad=0.0)
    elif layout == "wide":
        fig.text(xc, pos.y1 + 0.088, head, fontsize=P["head"], ha="center", va="bottom")
        fig.legend(handles=hn, loc="lower center", bbox_to_anchor=(xc, pos.y1 + 0.03), ncol=len(hn), fontsize=P["leg"],
                   frameon=False, handlelength=1.5, columnspacing=0.9, handletextpad=0.4)
    else:
        if P.get("no_titles"):                              # tag only, top-left corner of the figure
            fig.text(0.02 / W, 1 - 0.03 / H, "(a)", fontsize=P["head"], ha="left", va="top")
        else:
            fig.text(xc, 1 - P.get("head_y", 0.03) / H, head, fontsize=P["head"], ha="center", va="top")
        fig.legend(handles=hn, loc="upper center", bbox_to_anchor=(xc, 1 - P.get("leg_y", 0.19) / H), ncol=6,
                   fontsize=P["leg"], frameon=False, handlelength=1.2, columnspacing=0.7, handletextpad=0.3,
                   labelspacing=0.2, borderpad=P.get("leg_pad", 0.4), borderaxespad=P.get("leg_pad", 0.5))


# the gap panel (fig:gap-pool): MNIST noise-bank runs of ../stationarity_gap_mnist (keys read by draw_gap_pool)
PANELS = {"col_gap": dict(name="MNIST", dir=GAP_RES, no_titles=True, gap_side=(2.50, 0.06),   # key block: left, top (in)
                          gap_cmap=("plasma", 0.92, 0.05))}   # plasma range of the 2D figures (make_fig_mm_batch.py)


def draw_gap_pool(d_ax, P, D):
    """(d) stationarity gap of the MNIST noise bank vs re-solve k (one per epoch, 100 epochs;
    ../stationarity_gap_mnist/configs/fig_gap_pool.sh, slopes in ../stationarity_gap_mnist/gap_numbers.py): K = 4 for pool sizes 2k-60k (colour), K = 8 (30k, 60k; dashed) and K = 16 (60k;
    dash-dot) as the continuation of the colour gradient; geometric mean over 2 seeds; O(1/k) guide."""
    TOL, R = 1e-8, D["dir"]
    pools = (2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000, 60000)
    series = [(4, Pp, f"bank4_ep100_P{Pp}_w128", "-") for Pp in pools] + \
             [(8, Pp, f"bank8_ep100_K8_P{Pp}_w128", "--") for Pp in (30000, 60000)] + \
             [(16, 60000, "bank16_ep100_K16_P60000_w128", (0, (4, 1.2, 1, 1.2)))]
    # colour gradient: light = small pools, dark = large pools, then K = 8, 16. Default viridis; gap_cmap = (name, top,
    # bottom) overrides it (the paper figure takes the plasma range of the 2D figures, 0.92 .. 0.05)
    cname, c_hi, c_lo = D.get("gap_cmap", ("viridis", 0.93, 0.0))
    cm = plt.get_cmap(cname)
    cols = {(K, Pp): cm(c_hi - (c_hi - c_lo) * i / (len(series) - 1)) for i, (K, Pp, _, _) in enumerate(series)}
    d_ax.cla()
    c0 = None
    for K, Pp, stem, ls in series:
        rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(R, f"{stem}_s[0-9].json")))]
        if not rs:
            continue
        n = min(len(r["hist"]["gap"]) for r in rs)
        G = np.array([r["hist"]["gap"][:n] for r in rs])[:, 1:]            # drop k = 1 (step 1)
        k = np.arange(2, n + 1, dtype=float)
        Lm = np.nanmean(np.log(np.where(G > TOL, G, np.nan)), 0)
        d_ax.loglog(k, np.exp(Lm), color=cols[(K, Pp)], ls=ls, lw=P["lw"][0] * (0.9 if K == 4 else 1.1))
        if K == 4 and Pp == max(pools):                                    # guide through the largest K = 4 pool
            c0 = float(np.exp(np.nanmean(Lm[:20] + np.log(k[:20]))))
    if c0:
        kk = np.geomspace(2, 101, 40)
        d_ax.loglog(kk, c0 / kk, color="k", ls=":", lw=0.7)
    d_ax.set_ylim(1e-6, 0.1); d_ax.set_xlim(1.7, 120)   # 5 decades
    d_ax.set_xlabel("re-solve $k$ (one per epoch)", labelpad=1)
    d_ax.set_ylabel(r"stationarity gap $\gamma_k$")
    if not D.get("no_titles"):
        d_ax.set_title(f"({D.get('letters', 'cd')[1]}) MMC + bank: gap", fontsize=P["sub"])
    hd = [plt.Line2D([], [], color="0.25", ls="-", lw=0.9, label="$n_z$=4"),
          plt.Line2D([], [], color="0.25", ls="--", lw=0.9, label="$n_z$=8"),
          plt.Line2D([], [], color="0.25", ls=(0, (4, 1.2, 1, 1.2)), lw=0.9, label="$n_z$=16"),
          plt.Line2D([], [], color="k", ls=":", lw=0.7, label="$O(1/k)$")]
    side = D.get("gap_side")
    if side:                                # key block right of the axes: pool-size colour bar, then line styles
        fig = d_ax.figure
        W, H = fig.get_size_inches()
        x0, y0 = side
        cax = fig.add_axes([x0 / W, 1 - (y0 + 0.17) / H, 0.6 / W, 0.05 / H])
        fig.legend(handles=hd, loc="upper left", bbox_to_anchor=(x0 / W, 1 - (y0 + 0.31) / H), fontsize=P["leg"],
                   frameon=False, handlelength=2.2, labelspacing=0.2, handletextpad=0.4, borderaxespad=0, borderpad=0)
    else:
        d_ax.legend(handles=hd, fontsize=P["leg"] - 1.2, frameon=False, loc="upper right", ncol=2, handlelength=1.8,
                    columnspacing=0.6, labelspacing=0.1, handletextpad=0.3, borderaxespad=0.15)
        # pool-size colour key: a thin colour bar in the upper left
        cax = d_ax.inset_axes([0.04, 0.9, 0.3, 0.04])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1),
                                      cmap=matplotlib.colors.ListedColormap([cols[(4, Pp)] for Pp in pools]))
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.5 / len(pools), 1 - 0.5 / len(pools)]); cb.set_ticklabels(["2k", "60k"])
    fs = P["leg"] if side else P["leg"] - 1.5
    cb.ax.tick_params(labelsize=fs, length=1.5, pad=1)
    cb.outline.set_linewidth(0.3)
    cax.set_title("pool size", fontsize=fs, pad=1.5)
    grid(d_ax)


def build(layout, verbose=False):
    P = STY[layout]
    with plt.rc_context(P["rc"]):
        fig, lower, fan, dims = make_axes(layout)
        if fan is not None or lower is not None:
            if fan is not None:
                dsum = draw_fan(fan, P, verbose)
            else:                                           # row only: the d ordering comes from a throwaway fan
                tmp = plt.figure()
                dsum = draw_fan(tmp.add_subplot(), P, False)
                plt.close(tmp)
            if lower is not None:
                draw_row(fig, lower, dsum, P, layout)
        if hasattr(fig, "gap_ax"):
            draw_gap_pool(fig.gap_ax, P, PANELS[layout])
        save(fig, P["name"])


def main():
    verbose = "--verbose" in sys.argv
    build("col_b", verbose=verbose)  # paper: fig:floor (b), floor trends (fig_floor_scaling_b.pdf)
    build("grid_a")                 # paper: fig:floor (a), normalized majorant (fig_floor_majorant_grid.pdf)
    build("col_gap")                # paper: fig:gap-pool, stationarity gap (fig_gap_pool.pdf)


if __name__ == "__main__":
    main()
