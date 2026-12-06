"""Matplotlib style and small helpers shared by make_fig_floor_scaling.py.

Copied unchanged from the research figure module that make_fig_floor_scaling.py imported them from (colours, rcParams
set at import, grid / plain_log / save); only the output folder changed: figures go to $THEORY_FIG_DIR (default:
theory/figures_out).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.environ.get("THEORY_FIG_DIR", os.path.join(HERE, "..", "figures_out"))

GRAY, BLUE, GREEN, ORANGE = "#8c8c8c", "#2B5C8F", "#2E8B57", "#D9822B"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times"], "mathtext.fontset": "cm",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7.5, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
})


def grid(ax, axis="both"):
    ax.grid(alpha=0.3, lw=0.4, axis=axis)


def plain_log(ax, ticks, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_locator(NullLocator())


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
