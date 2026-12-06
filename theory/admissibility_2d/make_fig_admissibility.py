"""fig:admissibility (end of Sec. 5, related_methods.tex): the three choices of the admissibility term G on the 2D suite.

Replots saved results only (no training). Rows = targets (checkerboard, 8 Gaussians, two moons), with a sample of each
target on the left; middle: one-step maps, right: flow maps; dotted grey = W2 between two independent data samples.
Inputs, in $ADM_RESULTS (default theory/results/admissibility):
  marginal_admissibility_6k.json          exp_marginal_admissibility_6k.py: one-step MMC, attraction only ("mm_coupling")
  marginal_admissibility_v2.json          exp_marginal_admissibility_v2.py: flow maps, ReFlow ("reflow_no_correction")
                                          and the MMC flow map ("reflow_correction")
  marginal_admissibility_repulsion.json   exp_marginal_admissibility_repulsion.py: one-step MMC with the debiased step
                                          (m = 1), raw weights ("mmc_repulsion_m1_raw")
  marginal_admissibility_raw.json         exp_marginal_admissibility_raw.py: W-Flow (Sinkhorn field) and drifting with the
                                          MMD field, raw weights ("drifting_w2_raw", "drifting_mmd_raw")
  admissibility_data_floor.json           data_floor() below (computed and cached if missing)
Writes fig_admissibility.{pdf,png} to $THEORY_FIG_DIR (default theory/figures_out).

  python make_fig_admissibility.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("ADM_RESULTS", os.path.join(HERE, "..", "results", "admissibility"))
OUT_DIR = os.environ.get("THEORY_FIG_DIR", os.path.join(HERE, "..", "figures_out"))

ORANGE, BLUE, RED, GREEN, GRAY = "#D9822B", "#2B5C8F", "#C8323C", "#2E8B57", "#6b6b6b"
PURPLE = "#7A5BA6"
REP_COLOR, REP_LS = "#0E8A8F", "-"   # one-step MMC with repulsion: teal, solid like the other one-step maps
GREENS = ["#0F5132", "#2E8B57", "#6DBE8D", "#B5DFC4"]   # dark -> light

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})

TARGETS = ["checkerboard", "8gaussians", "moons"]
TARGET_LS = {"checkerboard": "-", "8gaussians": (0, (4, 1.6)), "moons": (0, (1, 1.2))}


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def grid(ax):
    ax.grid(alpha=0.25, lw=0.4, which="major")


def plain_log_y(ax, ticks):
    """Log y-axis labelled with plain decimals at the given ticks (no 4x10^-1 clutter)."""
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())


def save(fig, name, out_dir=None):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=400)
    plt.close(fig)


def curve(ax, r, color, ls, lw=0.9, band=True, xmax=None):
    x, m, ci = (np.asarray(r[k], float) for k in ("x", "mean", "ci95"))
    if xmax is not None:
        keep = x <= xmax
        x, m, ci = x[keep], m[keep], ci[keep]
    if band:
        ax.fill_between(x, m - ci, m + ci, color=color, alpha=0.13, lw=0)
    ax.plot(x, m, color=color, ls=ls, lw=lw)


def data_floor(n=1024, draws=20, seed=0):
    """W2 between two independent n-samples of each target (exact assignment): the floor of the W2 estimator of
    fig:admissibility. Cached in $ADM_RESULTS/admissibility_data_floor.json."""
    path = os.path.join(RES, "admissibility_data_floor.json")
    if os.path.exists(path):
        return load("admissibility_data_floor.json")
    import sys
    sys.path.insert(0, os.path.join(HERE, ".."))
    from scipy.optimize import linear_sum_assignment
    from jko_couplings.datasets.toy2d import TARGETS as SAMPLERS
    np.random.seed(seed)
    out = {}
    for t in TARGETS:
        v = []
        for _ in range(draws):
            X, Y = SAMPLERS[t](n).numpy(), SAMPLERS[t](n).numpy()
            C = ((X[:, None] - Y[None]) ** 2).sum(-1)
            r, c = linear_sum_assignment(C)
            v.append(float(np.sqrt(C[r, c].mean())))
        out[t] = dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=n, draws=draws)
    with open(path, "w") as f:
        json.dump(out, f)
    return out


def fig_admissibility_main(out_dir=None, xlog=False):
    """arXiv draft, main text (end of sec:related, 11-29): rows = targets, with a sample of each target on the left;
    one-step maps (middle) and flow maps (right); dotted grey = W2 between two independent data samples (estimator
    floor). Legends grouped by the marginal term G of tab:costs: soft (drifting), hard (MMC), none (ReFlow).
    Line style: solid = MMC (hard Minimize step), dashed = no hard projection."""
    import sys
    sys.path.insert(0, os.path.join(HERE, ".."))
    from jko_couplings.datasets.toy2d import TARGETS as SAMPLERS
    pot, v2 = load("marginal_admissibility_6k.json"), load("marginal_admissibility_v2.json")
    rep = load("marginal_admissibility_repulsion.json")
    raw = load("marginal_admissibility_raw.json")   # soft arms rerun with ema_decay=None (11-30)
    floor = data_floor()
    XMAX = 4000
    dash, dashdot = (0, (4, 1.6)), (0, (5, 1.5, 1, 1.5))
    # one-step column: every arm scored on RAW weights (EMA 0.999 lags ~2000 steps from init)
    soft = [(raw, "drifting_w2_raw", "#5B8FC7", dash, "W-Flow, Sinkhorn field"),
            (raw, "drifting_mmd_raw", "#93B8E0", dashdot, "Drifting, MMD field")]
    hard1 = [(pot, "mm_coupling", "#173F6E", "-", "MMC, attraction only"),
             (rep, "mmc_repulsion_m1_raw", REP_COLOR, "-", r"MMC, debiased step")]
    none = [(v2, "reflow_no_correction", "#F2A65A", dash, "ReFlow")]
    hard2 = [(v2, "reflow_correction", "#B4441C", "-", "MMC flow map")]
    one_step, flow = soft + hard1, none + hard2
    FLOOR_C, FLOOR_LS = "#8a8a8a", (0, (1, 1.3))
    names = {"checkerboard": "checkerboard", "8gaussians": "8 Gaussians", "moons": "two moons"}
    fig = plt.figure(figsize=(6.5, 3.3))
    gs = fig.add_gridspec(3, 5, left=0.012, right=0.985, top=0.836, bottom=0.105, hspace=0.14, wspace=0.0,
                          width_ratios=[0.42, 0.13, 1, 0.07, 1])
    ylims = {"checkerboard": (0.1, 1.3), "8gaussians": (0.11, 1.15), "moons": (0.03, 0.8)}
    yticks = {"checkerboard": [0.2, 0.5, 1.0], "8gaussians": [0.2, 0.5, 1.0], "moons": [0.05, 0.1, 0.2, 0.5]}
    rng_state = np.random.get_state(); np.random.seed(3)
    axes = np.empty((3, 2), dtype=object)
    for row, t in enumerate(TARGETS):
        th = fig.add_subplot(gs[row, 0])
        P = SAMPLERS[t](1500).numpy()
        th.scatter(*P.T, s=0.6, color="#7d7d7d", lw=0, rasterized=True)
        th.set_aspect("equal"); th.set_xticks([]); th.set_yticks([])
        lim = 1.55 if t != "moons" else 1.2
        th.set_xlim(-lim, lim); th.set_ylim(-lim, lim)
        for sp in th.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color("#aaaaaa")
        th.set_ylabel(names[t], fontsize=7, labelpad=2)
        if row == 0:
            th.set_title("target $\mu_1$", fontsize=7, pad=3)
        for col, methods in enumerate((one_step, flow)):
            ax = fig.add_subplot(gs[row, 2 + 2 * col], sharex=axes[0, col] if row else None,
                                 sharey=axes[row, 0] if col else None)
            axes[row, col] = ax
            if col == 1:
                for b in range(1, XMAX // 1200 + 1):
                    ax.axvline(1200 * b, color="#4a4a4a", lw=0.6, ls=(0, (1.2, 1.6)), alpha=0.8, zorder=0)
            ax.axhline(floor[t]["mean"], color=FLOOR_C, lw=0.9, ls=FLOOR_LS, zorder=0)
            for res, key, c, ls, _ in methods:
                curve(ax, res[t][key], c, ls, lw=1.0, xmax=XMAX)
            ax.set_yscale("log"); ax.set_ylim(*ylims[t]); plain_log_y(ax, yticks[t])
            if col == 1:
                plt.setp(ax.get_yticklabels(), visible=False)
            if row < 2:
                plt.setp(ax.get_xticklabels(), visible=False)
            grid(ax)
    np.random.set_state(rng_state)
    axes[0, 1].set_xlim(0, XMAX + 30)
    if xlog:   # one-step column only: the flow column has equal-length rounds
        axes[0, 0].set_xscale("log"); axes[0, 0].set_xlim(30, XMAX)
        axes[0, 0].xaxis.set_major_locator(FixedLocator([30, 100, 300, 1000, 3000]))
        axes[0, 0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axes[0, 0].xaxis.set_minor_locator(NullLocator())
    else:
        axes[0, 0].set_xlim(0, XMAX + 30)
    axes[-1, 0].set_xlabel("training step", labelpad=1)
    axes[-1, 1].set_xlabel("training step (cumulative over rounds)", labelpad=1)
    axes[1, 0].set_ylabel(r"$W_2(\nu_k,\mu_1)$", labelpad=2)
    # column headers and legends grouped by the marginal term G (tab:costs)
    kw = dict(loc="lower left", frameon=False, handlelength=2.0, labelspacing=0.15, borderaxespad=0.0,
              fontsize=6, title_fontproperties={"size": 6.3, "style": "italic"})
    hdl = lambda ms: [Line2D([], [], color=c, ls=ls, lw=1.2, label=l) for _, _, c, ls, l in ms]
    for col, (head, groups) in enumerate([
            (r"One-step maps $T_\theta(z)$, batches of $B=256$",
             [(soft, r"soft $G$ (penalty)", 0.0), (hard1, r"hard $G$ (projection)", 0.5)]),
            (r"Flow maps, rounds of 1200 steps (dotted)",
             [(none, r"$G=0$", 0.0), (hard2, r"hard $G$", 0.3),
              ([(None, None, FLOOR_C, FLOOR_LS, "two data samples")], "reference", 0.66)])]):
        box = axes[0, col].get_position()
        fig.text(box.x0, box.y1 + 0.112, head, fontsize=7, fontweight="bold", va="bottom", ha="left")
        for ms, ttl, dx in groups:
            leg = fig.legend(handles=hdl(ms), title=ttl, bbox_to_anchor=(box.x0 + dx * box.width, box.y1 + 0.013), **kw)
            leg._legend_box.align = "left"
    save(fig, "fig_admissibility", out_dir)


if __name__ == "__main__":
    fig_admissibility_main()
    print("saved to", os.path.abspath(OUT_DIR))
