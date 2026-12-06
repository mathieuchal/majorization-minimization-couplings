"""fig:ts-flow (images/xp_figures/fig_ts_flow_samples.pdf): real windows vs MMC with flow maps on the six datasets.

python analysis/make_fig_ts_flow_samples.py [--samples figures_out/ts_samples] [--out figures_out]
Reads <samples>/figsamples_<d>.npz (analysis/extract_fig_samples.py): random windows (no selection, default_rng(0))
of the real training windows and of MMC with flow maps (b2048e5a, seed 0, accurate solver), in the [0, 1] scale of
the benchmark, plus per-step quantiles. Rows = Real | MMC (flow map), columns = datasets. Each panel: channel 1 of
N_SHOW windows over the 5-95% (light) and 25-75% (darker) per-step band of the REAL windows, the same band in both
rows of a column.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "cm",
    "font.size": 7, "axes.titlesize": 7.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})

DATASETS = [("sines", "Sines", 5), ("stocks", "Stocks", 6), ("etth", "ETTh", 7), ("mujoco", "MuJoCo", 14),
            ("energy", "Energy", 28), ("fmri", "fMRI", 50)]
CHANNEL, N_SHOW = 0, 5

# Landscape figure for the end of Sec. 6.2: flow map only, datasets as columns, one hue per dataset.
# Hues ordered so that neighbouring columns stay distinguishable (orange and gold, which look alike, sit in columns
# 2 and 6). Column titles carry the identity; colour is redundant.
INK, INK2 = "#1D2733", "#5B6670"
HUES = {"sines": "#3454D1", "stocks": "#F18F01", "etth": "#00A09E", "mujoco": "#EE4848", "energy": "#6A4CE2",
        "fmri": "#D9A400"}


def _mix(hex_color, other, w):
    """Blend hex_color with other (weight w on other)."""
    a = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    b = np.array([int(other[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple((1 - w) * a + w * b)


def flow_landscape(res, out):
    rows = [("real", "Real data"), ("flow", "MMC\n(flow map)")]
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(6.8, 2.45), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.84, bottom=0.13, hspace=0.12, wspace=0.12)
    t = np.arange(24)
    for c, (d, name, n_ch) in enumerate(DATASETS):
        z = np.load(os.path.join(res, f"figsamples_{d}.npz"))
        q = z["q_real"][:, :, CHANNEL]
        hue = HUES[d]
        w_all = np.concatenate([z[f"win_{k}"][:N_SHOW, :, CHANNEL] for k, _ in rows])
        lo = min(q[0].min(), w_all.min()); hi = max(q[-1].max(), w_all.max()); pad = 0.07 * (hi - lo)
        for r, (k, label) in enumerate(rows):
            ax = axes[r, c]
            ax.fill_between(t, q[0], q[4], color=_mix(hue, "#FFFFFF", 0.86), lw=0, zorder=0)
            ax.fill_between(t, q[1], q[3], color=_mix(hue, "#FFFFFF", 0.70), lw=0, zorder=0)
            line = _mix(hue, INK, 0.45) if k == "real" else hue
            for w in z[f"win_{k}"][:N_SHOW, :, CHANNEL]:
                ax.plot(t, w, color=line, lw=0.95, alpha=0.92, solid_capstyle="round", zorder=2)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlim(0, 23)
            ax.set_yticks([])
            ax.grid(axis="x", color="#E3E8EC", lw=0.4, zorder=-1)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#A9B6C1")
            if c == 0:
                ax.set_ylabel(label, color=INK, fontsize=7.5, fontweight="bold", labelpad=4)
        top = axes[0, c]
        top.set_title(name, color=INK, fontsize=8, fontweight="bold", pad=12)
        top.text(0.5, 1.045, f"channel 1 of {n_ch}", transform=top.transAxes, ha="center", va="bottom",
                 fontsize=6, color=INK2)
        top.tick_params(axis="x", length=0)
        # coloured bar above each column: the dataset's hue
        top.plot([0.0, 1.0], [1.0, 1.0], transform=top.transAxes, color=hue, lw=2.6, solid_capstyle="butt",
                 clip_on=False, zorder=5)
        top.spines["top"].set_visible(False)
    for ax in axes[-1]:
        ax.set_xticks([0, 10, 20])
        ax.tick_params(axis="x", colors=INK2, labelsize=6)
    fig.text(0.53, 0.015, "time step", ha="center", va="bottom", fontsize=7, color=INK2)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig_ts_flow_samples.pdf"))
    fig.savefig(os.path.join(out, "fig_ts_flow_samples.png"), dpi=300)
    print("saved", os.path.abspath(os.path.join(out, "fig_ts_flow_samples.pdf")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="figures_out/ts_samples", help="folder of figsamples_<d>.npz")
    ap.add_argument("--out", default="figures_out")
    cli = ap.parse_args()
    flow_landscape(cli.samples, cli.out)
