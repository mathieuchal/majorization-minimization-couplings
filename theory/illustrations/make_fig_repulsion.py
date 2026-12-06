"""Attraction minus repulsion on particles, idealized 2D cartoon (ICML draft, Sec. 4, fig:repulsion; 2026-11-20).

Target p1 = uniform on the unit disc. The model output law nu is uniform on a disc of radius s (top row: s = 1, the
model is right; bottom row: s = 0.6, the model is contracted). The same n = 12 particles x_i = s u_i are drawn in both
rows: u_i is an i.i.d. uniform draw on the disc, seed 102, picked among 300 seeds as a centred batch (|mean| < .12)
whose rim particles are pulled inwards (the typical, systematic part of the attraction bias) rather than a draw
dominated by one large gap.
Idealized limit k -> infinity of the debiased step (eq:debiased): the k targets of x_i fill the cell of mass 1/n that
x_i receives in the semi-discrete l2 transport from the n particles to p1 (a power cell), and its k repulsion samples
fill its cell in the transport to nu. Cells are computed on a grid (dual ascent on the power weights).
  (a) attraction: x_i -> barycentre of its p1-cell, b_i(p1);
  (b) repulsion: x_i -> x_i - (b_i(nu) - x_i), away from the barycentre of its nu-cell;
  (c) net force (a)+(b) = b_i(p1) - b_i(nu): exactly 0 when nu = p1, outwards when nu is contracted.
Finite-k check (../debiased_step_checks/check_partners.py, tab:partners): at nu = p1, k E|ybar - x'bar|^2 is flat in k (disc, B=12:
.29/.26/.25/.25 for k = 1/4/16/64; N(0, I_16), B=16: 26.9/26.1/26.4 for k = 1/4/16), while the radial slope of the
attraction moves little (disc -.22/-.16/-.15/-.13; Gaussian -.63/-.59/-.58).

python make_fig_repulsion.py [out.pdf] [preview.png]
"""
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig_repulsion.pdf"
PNG = sys.argv[2] if len(sys.argv) > 2 else None
N, S_LOW, G = int(os.environ.get("NPART", 12)), 0.6, 500  # particles, radius of the contracted model, grid resolution
rng = np.random.default_rng(int(os.environ.get("SEED", 102)))
a = 2 * np.pi * rng.random(N)
u = np.sqrt(rng.random(N))[:, None] * np.stack([np.cos(a), np.sin(a)], 1)
u = u[np.argsort(np.arctan2(u[:, 1], u[:, 0]))]  # colour by angle
cols = mpl.colormaps["plasma"](0.05 + 0.85 * np.arange(N) / (N - 1))
lim = 1.2
g = np.linspace(-lim, lim, G)
GX, GY = np.meshgrid(g, g)
P = np.stack([GX.ravel(), GY.ravel()], 1)


def power_cells(x, r, iters=1000, lr=0.2, gc=200):
    """Equal-mass power cells of the uniform law on the disc of radius r for sites x (semi-discrete l2 OT).
    Power weights by dual (gradient) ascent on a coarse gc x gc grid, cells and barycentres on the fine grid."""
    gq = np.linspace(-lim, lim, gc)
    Q = np.stack(np.meshgrid(gq, gq), -1).reshape(-1, 2)
    Q = Q[(Q ** 2).sum(1) <= r ** 2]
    d2 = ((Q[:, None] - x[None]) ** 2).sum(-1)
    w = np.zeros(len(x))
    for _ in range(iters):
        mass = np.bincount(np.argmin(d2 - w, 1), minlength=len(x)) / len(Q)
        w += lr * r ** 2 * (1 / len(x) - mass)
    inside = (P ** 2).sum(1) <= r ** 2
    Q = P[inside]
    lab = np.argmin(((Q[:, None] - x[None]) ** 2).sum(-1) - w, 1)
    bary = np.stack([Q[lab == i].mean(0) for i in range(len(x))])
    img = np.full(len(P), -1)
    img[inside] = lab
    return img.reshape(G, G), bary, np.abs(np.bincount(lab, minlength=len(x)) / len(Q) - 1 / len(x)).max()


rows = []
for s in (1.0, S_LOW):
    x = s * u
    img_d, b_d, e1 = power_cells(x, 1.0)
    img_m, b_m, e2 = power_cells(x, s)
    print(f"s={s}: mass error {max(e1, e2):.4f}; |att| {np.linalg.norm(b_d - x, axis=1).mean():.3f} "
          f"|rep| {np.linalg.norm(b_m - x, axis=1).mean():.3f} |net| {np.linalg.norm(b_d - b_m, axis=1).mean():.3f} "
          f"radial att {((b_d - x) * x).sum(1).mean() / (x * x).sum(1).mean():+.3f}")
    rows.append((x, s, img_d, b_d, img_m, b_m))

# ---------------------------------------------------------------- figure, column width
mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.5})
fig, axs = plt.subplots(2, 3, figsize=(3.35, 2.32))
cell_cmap = ListedColormap(0.45 * cols[:, :3] + 0.55)  # light versions of the particle colours
C_ATT, C_REP, C_NET = "#c0392b", "#2f6fd6", "black"
arr = dict(length_includes_head=True, head_width=0.075, head_length=0.085, lw=0.6, zorder=4)


def base(ax, img, r, cells=True):
    ax.add_patch(plt.Circle((0, 0), 1.0, color="0.9", lw=0, zorder=0))
    if cells:
        m = np.ma.masked_less(img, 0)
        ax.imshow(m, origin="lower", extent=(-lim, lim, -lim, lim), cmap=cell_cmap, vmin=0, vmax=N - 1,
                  interpolation="nearest", zorder=1, alpha=0.9)
        ax.contour(g, g, img, levels=np.arange(N) - 0.5, colors="white", linewidths=0.35, zorder=2)
    if r < 1:
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ec="0.35", lw=0.5, ls=(0, (2, 1.5)), zorder=3))


def particles(ax, x):
    ax.scatter(x[:, 0], x[:, 1], c=cols, s=6, edgecolors="black", linewidths=0.35, zorder=5)


def arrows(ax, x, v, c):
    for i in range(len(x)):
        if np.linalg.norm(v[i]) > 1e-3:
            ax.arrow(x[i, 0], x[i, 1], v[i, 0], v[i, 1], color=c, **arr)


for row, (x, s, img_d, b_d, img_m, b_m) in enumerate(rows):
    ax = axs[row, 0]
    base(ax, img_d, s)
    arrows(ax, x, b_d - x, C_ATT)
    particles(ax, x)
    ax = axs[row, 1]
    base(ax, img_m, s)
    arrows(ax, x, x - b_m, C_REP)
    particles(ax, x)
    ax = axs[row, 2]
    base(ax, None, s, cells=False)
    arrows(ax, x, b_d - b_m, C_NET)  # exactly 0 in the top row
    particles(ax, x)
axs[0, 2].text(0, -0.62, "no net force", ha="center", va="center", fontsize=6, color="0.35", style="italic")
axs[0, 0].set_title("(a) Attraction", pad=1)
axs[0, 1].set_title("(b) Repulsion", pad=1)
axs[0, 2].set_title("(c) Net $=$ (a)$+$(b)", pad=1)
axs[0, 0].text(-1.32, 0, r"$\nu_k=\mu_1$", rotation=90, ha="center", va="center")
axs[1, 0].text(-1.32, 0, r"$\nu_k$ contracted", rotation=90, ha="center", va="center")
for ax in axs.ravel():
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
fig.subplots_adjust(left=0.06, right=1.0, top=0.93, bottom=0.0, wspace=0.0, hspace=0.0)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
if PNG:
    fig.savefig(PNG, dpi=400, bbox_inches="tight", pad_inches=0.01)
