"""Figure fig:imagenet (images/xp_figures/fig_imagenet_l160.pdf): training curves of the L-scale ImageNet-256 runs of
tab:imagenet (post-training of Priming-L-160), only the runs reported in the table:
  Priming-160-L (Sinkhorn rerun)   l160_priming160_sinkhorn   official 1.191 / 7.586
  MMC, m=2                         l160_mmc_m2                official 1.101 / 7.333
  MMC, m=4                         l160_mmc_m4                official 1.064 / 6.922
  MMC, m=8                         l160_mmc_m8                official 1.047 / 6.802
  MMC, m=8, shaped source          l160_mmc_m8_shaped         official 1.028 / 6.722

Replots results/intraining_eval.json (analysis/collect_results.py; no training): in-training EMA (0.999) FID and
FDr5, one 50k-sample evaluation every 1250 updates (BF16 path; at 25k these read 0.045-0.075 above the official FID
for these runs).

    python analysis/make_fig_imagenet_l160.py [--out figures]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")

ORANGE = "#D9822B"
GREENS = ["#0F5132", "#2E8B57", "#6DBE8D", "#A8D8B9"]   # dark -> light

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
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42,
})

# (run, label, color, linestyle, linewidth); labels as the rows of tab:imagenet
RUNS = [
    ("l160_priming160_sinkhorn", "Priming-160-L (Sinkhorn)", ORANGE, "-", 1.1),
    ("l160_mmc_m2", r"MMC, $m{=}2$", GREENS[3], "-", 0.9),
    ("l160_mmc_m4", r"MMC, $m{=}4$", GREENS[2], "-", 0.9),
    ("l160_mmc_m8", r"MMC, $m{=}8$", GREENS[1], "-", 1.0),
    ("l160_mmc_m8_shaped", r"MMC, $m{=}8$, shaped source", GREENS[0], "-", 1.3),
]
START = 5000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "figures"))
    OUT_DIR = ap.parse_args().out
    with open(os.path.join(RES, "intraining_eval.json")) as f:
        data = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.5))
    for key, ax, title in (("fid", axes[0], "FID"), ("fdr5", axes[1], r"FDr$^5$")):
        for run, label, color, ls, lw in RUNS:
            ema = data[run]["0.999"]
            steps = sorted(int(s) for s in ema if int(s) >= START)
            assert steps[-1] == 25000 and len(steps) == 17, (run, steps)
            ax.plot(steps, [ema[str(s)][key] for s in steps], color=color, ls=ls, lw=lw, label=label,
                    marker="o", ms=1.6, mew=0)
        ax.set_title(title, pad=2)
        ax.set_xlim(START - 500, 25500)
        ax.xaxis.set_major_locator(MultipleLocator(5000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
        ax.set_xlabel("update", labelpad=1)
        ax.grid(True, lw=0.3, color="#dddddd")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handlelength=1.8, columnspacing=1.0)
    fig.subplots_adjust(left=0.09, right=0.99, top=0.9, bottom=0.36, wspace=0.28)
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig_imagenet_l160.{ext}"), dpi=300)
    print("wrote", os.path.join(OUT_DIR, "fig_imagenet_l160.pdf"))


if __name__ == "__main__":
    main()
