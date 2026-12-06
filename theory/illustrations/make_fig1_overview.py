"""Figure 1 of the ICML draft: MM landscape (left) + 2D couplings before/after the Minimize step (right).

Left : concave learnability F over the coupling space, tangent majorant Q_k >= F at pi^k,
       admissible set Pi(p0, p1) (hard G = indicator), and pi^{k+1} = argmin_{Pi} Q_k.
Right: pi^k = (Id, T_theta^k)_# p0 (target marginal violated) and the corrected
       pi^{k+1} = (Id, grad phi_k o T_theta^k)_# p0 (mini-batch OT onto p1), on 3 Gaussian blobs.

Sized for one ICML column (3.25in). Paper: images/fig1_overview.pdf, the left part of fig:overview (landscape and the
two coupling panels; the right part of fig:overview, ImageNet samples, is an image of generated samples).
Usage: python make_fig1_overview.py [out_dir]   (default: $THEORY_FIG_DIR, else theory/figures_out)
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import FancyArrowPatch, Patch
from mpl_toolkits.mplot3d import proj3d
from scipy.optimize import linear_sum_assignment

OUT_DIR = (sys.argv[1] if len(sys.argv) > 1 else
           os.environ.get("THEORY_FIG_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures_out")))

# Colors of the MM scheme (math_commands.tex)
ORANGE, BLUE, RED, GREEN = "#D9822B", "#2B5C8F", "#C8323C", "#2E8B57"
GRAY = "#6b6b6b"
MODE_COLORS = [plt.cm.plasma(t) for t in (0.08, 0.50, 0.80)]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 7.5,
    "axes.linewidth": 0.5,
    "pdf.fonttype": 42,
})

class Arrow3D(FancyArrowPatch):
    def __init__(self, xs, ys, zs, **kw):
        super().__init__((0, 0), (0, 0), **kw)
        self._xyz = xs, ys, zs

    def do_3d_projection(self, renderer=None):
        xs, ys, zs = proj3d.proj_transform(*self._xyz, self.axes.M)
        self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
        return np.min(zs)


# --------------------------------------------------------------------------- left: landscape
A_F = np.array([0.19, 0.23])           # F(u, v) = 1 - a u^2 - b v^2 - c u^3 + e u v (concave on the disk)
C3, EUV = 0.014, 0.03
LIM = 2.0
ZLIM, BOX_Z, ELEV, AZIM = (0.15, 1.05), 0.37, 20, -75
ZSCALE = (BOX_Z / (ZLIM[1] - ZLIM[0])) * (2 * LIM)   # on-screen stretch of z relative to u, v


def F(u, v):
    return 1.0 - A_F[0] * u ** 2 - A_F[1] * v ** 2 - C3 * u ** 3 + EUV * u * v


def gradF(u, v):
    return np.array([-2 * A_F[0] * u - 3 * C3 * u ** 2 + EUV * v, -2 * A_F[1] * v + EUV * u])


# screen-right and towards-camera directions in the (u, v) plane
_az = np.deg2rad(AZIM)
RIGHT, CAM = np.array([-np.sin(_az), np.cos(_az)]), np.array([np.cos(_az), np.sin(_az)])
_d = RIGHT + 0.75 * CAM
X0 = 0.45 * _d / np.linalg.norm(_d)     # tangent point pi^k, close to the apex
G0 = gradF(*X0)                        # gradient of F at pi^k = slope of Q_k
DOWN = -G0 / np.linalg.norm(G0)        # steepest descent direction of the linear Q_k
PERP = np.array([-DOWN[1], DOWN[0]])


def Q(u, v):
    return F(*X0) + G0[0] * (u - X0[0]) + G0[1] * (v - X0[1])


# admissible set: convex polytope downhill of pi^k; the linear Q_k is minimized at its
# furthest-downhill vertex. Vertices in the local (DOWN, PERP) frame around EC.
EC = X0 + 0.87 * DOWN + 0.1 * PERP
_V_LOCAL = 1.2 * np.array([[0.40, -0.04], [0.18, 0.31], [-0.20, 0.33], [-0.38, 0.06], [-0.24, -0.28], [0.16, -0.31]])
VERTS = EC[:, None] + np.outer(DOWN, _V_LOCAL[:, 0]) + np.outer(PERP, _V_LOCAL[:, 1])   # (2, n_vertices)
P1 = VERTS[:, np.argmin(G0 @ VERTS)]             # argmin of the linear Q_k over Pi = a vertex


def poly_boundary(n_edge=30):
    """Closed boundary of the polytope, densely sampled so it follows the curved surface F."""
    a, b = VERTS, np.roll(VERTS, -1, axis=1)
    m = np.linspace(0, 1, n_edge, endpoint=False)
    pts = (a[:, :, None] + (b - a)[:, :, None] * m).reshape(2, -1)
    return np.c_[pts, pts[:, :1]]


def visible(u, v):
    """Front-facing test for points of the graph of F (NaN where hidden), used for the wireframe."""
    el = np.deg2rad(ELEV)
    view = np.array([np.cos(el) * np.cos(_az), np.cos(el) * np.sin(_az), np.sin(el)])
    fu, fv = gradF(u, v)
    n_dot_v = -ZSCALE * (fu * view[0] + fv * view[1]) + view[2]
    return np.where(n_dot_v > 0, 1.0, np.nan)


def wire(ax, u, v, **kw):
    m = visible(u, v)
    ax.plot(u * m, v * m, F(u, v) * m, **kw)


def dot(ax, p, z, **kw):
    ax.scatter(*p, z, depthshade=False, zorder=10, **kw)


def draw_landscape(ax):
    rr, tt = np.meshgrid(np.linspace(0, LIM, 40), np.linspace(0, 2 * np.pi, 121))
    uu, vv = rr * np.cos(tt), rr * np.sin(tt)
    ax.plot_surface(uu, vv, F(uu, vv), cmap="Blues", vmin=-1.2, vmax=2.1, rstride=1, cstride=1,
                    linewidth=0, alpha=1.0, shade=False, antialiased=False, zorder=1, rasterized=True)
    t = np.linspace(0, 2 * np.pi, 200)
    for r in np.linspace(LIM / 6, LIM, 6)[:-1]:         # light wireframe: rings and spokes
        wire(ax, r * np.cos(t), r * np.sin(t), color="white", lw=0.3, alpha=0.5, zorder=1)
    r = np.linspace(LIM / 6, LIM, 50)
    for a in np.linspace(0, 2 * np.pi, 18, endpoint=False):
        wire(ax, r * np.cos(a), r * np.sin(a), color="white", lw=0.3, alpha=0.5, zorder=1)
    wire(ax, LIM * np.cos(t), LIM * np.sin(t), color=BLUE, lw=0.5, alpha=0.7, zorder=1)

    # admissible set Pi(p0, p1), drawn on F (filled) ...
    bu, bv = poly_boundary()
    r = np.linspace(0, 1, 8)[:, None]
    eu, ev = EC[0] + r * (bu - EC[0]), EC[1] + r * (bv - EC[1])
    ax.plot_surface(eu, ev, F(eu, ev) + 0.004, color="white", alpha=0.55, linewidth=0, shade=False, zorder=2)
    ax.plot(bu, bv, F(bu, bv), color=BLUE, lw=1.1, zorder=3)

    # ... tangent majorant Q_k: a lid touching F at pi^k, overhanging Pi ...
    lo_d, hi_d = -1.0, np.dot(P1 - X0, DOWN) + 0.12
    lo_p, hi_p = -1.15, 1.15
    corners = [X0 + a * DOWN + b * PERP for a, b in [(lo_d, lo_p), (hi_d, lo_p), (hi_d, hi_p), (lo_d, hi_p)]]
    cu, cv = np.array(corners).T
    pu = np.array([[cu[0], cu[1]], [cu[3], cu[2]]])
    pv = np.array([[cv[0], cv[1]], [cv[3], cv[2]]])
    ax.plot_surface(pu, pv, Q(pu, pv), color=ORANGE, alpha=0.22, linewidth=0, shade=False, zorder=4)
    loop = np.r_[np.arange(4), 0]
    ax.plot(cu[loop], cv[loop], Q(cu[loop], cv[loop]), color=ORANGE, lw=0.7, zorder=5)
    ax.plot(bu, bv, Q(bu, bv), color=ORANGE, lw=0.9, ls=(0, (2.5, 1.2)), zorder=6)
    for p in VERTS.T:
        if not np.allclose(p, P1):
            ax.plot([p[0]] * 2, [p[1]] * 2, [F(*p), Q(*p)], color=GRAY, lw=0.4, alpha=0.8, zorder=5)
    ax.scatter(*VERTS, F(*VERTS), s=4, color=BLUE, lw=0, depthshade=False, zorder=6)

    # ... and the iterates: Minimize Q_k over Pi (arrow on the lid), then drop onto F
    a, b = X0 + 0.07 * (P1 - X0), X0 + 0.93 * (P1 - X0)
    ax.add_artist(Arrow3D([a[0], b[0]], [a[1], b[1]], [Q(*a), Q(*b)], arrowstyle="-|>",
                          mutation_scale=6, lw=0.9, color="#222222", zorder=8))
    ax.plot([P1[0]] * 2, [P1[1]] * 2, [F(*P1), Q(*P1)], color=GREEN, lw=0.7, ls=":", zorder=7)
    dot(ax, P1, Q(*P1), s=9, facecolor="white", edgecolor=GREEN, linewidth=0.7)
    dot(ax, X0, F(*X0), s=22, color=RED, edgecolor="white", linewidth=0.6)
    dot(ax, P1, F(*P1), s=22, color=GREEN, edgecolor="white", linewidth=0.6)
    return corners


# --------------------------------------------------------------------------- right: couplings
SRC = np.array([-2.0, 0.0])
CENTERS = np.array([[2.0, -1.4], [2.0, 0.0], [2.0, 1.4]])
S0, S1 = 0.36, 0.15


def make_couplings(n=36, seed=0):
    rng = np.random.default_rng(seed)
    z = SRC + S0 * rng.normal(size=(n, 2))
    # fitted map T_theta^k: under-separates the modes (mass between blobs, middle blob depleted)
    s = (z[:, 1] - SRC[1]) / S0
    t = np.stack([2.0 + 0.75 * (z[:, 0] - SRC[0]) + 0.10 * rng.normal(size=n),
                  1.45 * np.tanh(1.1 * s) + 0.08 * rng.normal(size=n)], 1)
    # p1 batch: three equal-mass blobs; Minimize step = assignment T(z) -> p1 batch
    lab = np.repeat(np.arange(3), n // 3)
    x = CENTERS[lab] + S1 * rng.normal(size=(n, 2))
    _, c = linear_sum_assignment(((t[:, None] - x[None]) ** 2).sum(-1))
    bg_x = CENTERS[rng.integers(0, 3, 500)] + S1 * rng.normal(size=(500, 2))
    bg_z = SRC + S0 * rng.normal(size=(500, 2))
    return z, t, x[c], lab[c], np.r_[bg_x, bg_z]


def draw_coupling(ax, z, out, lab, bg, ghost=None):
    ax.scatter(*bg.T, s=0.8, color="#d4d4d4", lw=0, zorder=0, rasterized=True)
    for i in range(len(z)):
        ax.plot([z[i, 0], out[i, 0]], [z[i, 1], out[i, 1]], color=MODE_COLORS[lab[i]],
                lw=0.4, alpha=0.6, zorder=1, solid_capstyle="round")
    if ghost is not None:
        ax.scatter(*ghost.T, s=4, facecolor="none", edgecolor="#a0a0a0", lw=0.35, zorder=2)
    ax.scatter(*z.T, s=3, color="#4a4a4a", lw=0, zorder=3)
    ax.scatter(*out.T, s=5, c=[MODE_COLORS[l] for l in lab], lw=0, zorder=3)
    ax.set_xlim(-3.0, 3.2)
    ax.set_ylim(-2.05, 2.05)
    ax.set_xticks([]); ax.set_yticks([])


def main():
    fig = plt.figure(figsize=(3.25, 2.0))

    # ---- left: landscape
    axL = fig.add_axes([-0.075, -0.085, 0.73, 1.24], projection="3d", computed_zorder=False)
    corners = draw_landscape(axL)
    axL.view_init(elev=ELEV, azim=AZIM)
    axL.set_xlim(-LIM, LIM); axL.set_ylim(-LIM, LIM); axL.set_zlim(*ZLIM)
    axL.set_box_aspect((1, 1, BOX_Z), zoom=1.14)
    axL.set_axis_off()

    # labels placed in screen space next to their projected 3D anchors (offsets in points)
    fig.canvas.draw()

    def label(p3, txt, dx, dy, **kw):
        xs, ys, _ = proj3d.proj_transform(*p3, axL.M)
        axL.annotate(txt, (xs, ys), xytext=(dx, dy), textcoords="offset points",
                     ha="center", va="center", zorder=20,
                     path_effects=[patheffects.withStroke(linewidth=1.8, foreground="white")], **kw)

    lf = -1.5 * RIGHT + 0.3 * CAM
    label((*lf, F(*lf)), r"$F(\pi)$", -10, 10, color=BLUE, fontsize=8)
    c = corners[3]
    label((*c, Q(*c)), r"$L(\theta^k,\cdot)\geq F$", 0, 9, color=ORANGE, fontsize=8)
    label((*X0, F(*X0)), r"$\pi^k$", -4, 6.5, color=RED, fontsize=8.5)
    label((*P1, F(*P1)), r"$\pi^{k+1}$", 16, -3, color=GREEN, fontsize=8.5)
    dome = plt.cm.Blues(0.6)
    fig.legend(handles=[Patch(facecolor=dome, edgecolor=BLUE, lw=0.6, label=r"$\mathcal{P}_{\mu_0}$"),
                        Patch(facecolor=0.45 * np.array(dome) + 0.55, edgecolor=BLUE, lw=1.1,
                              label=r"$\Pi(\mu_0,\mu_1)$")],
               loc="lower center", bbox_to_anchor=(0.31, -0.01), ncol=2, frameon=False, fontsize=7.5,
               handlelength=1.4, handleheight=0.9, handletextpad=0.5, columnspacing=1.5)

    # ---- right: two stacked coupling panels
    z, t, x_new, lab_new, bg = make_couplings()
    x0, w, h = 0.645, 0.352, 0.445
    axT = fig.add_axes([x0, 0.535, w, h])
    axB = fig.add_axes([x0, 0.02, w, h])
    draw_coupling(axT, z, t, lab_new, bg)
    draw_coupling(axB, z, x_new, lab_new, bg)
    for ax, col, name, sub in [(axT, RED, r"$\pi^k$", r"$\nu_{\pi^k}\neq \mu_1$"),
                               (axB, GREEN, r"$\pi^{k+1}$", r"$\nu_{\pi^{k+1}}=\mu_1$")]:
        for sp in ax.spines.values():
            sp.set_edgecolor(col); sp.set_linewidth(0.8)
        ax.text(0.04, 0.95, name, transform=ax.transAxes, color=col, fontsize=8.5, va="top", ha="left")
        ax.text(0.5, 0.04, sub, transform=ax.transAxes, color=GRAY, fontsize=6.5, va="bottom", ha="center")
    axT.text(SRC[0], -1.45, r"$\mu_0$", color=GRAY, fontsize=7, ha="center", va="center")
    axT.text(2.85, 1.72, r"$\mu_1$", color=GRAY, fontsize=7, ha="center", va="center")

    # bent arrows tying each iterate on the landscape to its coupling panel
    def to_fig(p3):
        xs, ys, _ = proj3d.proj_transform(*p3, axL.M)
        return fig.transFigure.inverted().transform(axL.transData.transform((xs, ys)))

    for p3, ax, col, rad in [((*X0, F(*X0)), axT, RED, -0.35), ((*P1, F(*P1)), axB, GREEN, 0.5)]:
        (_, y0), (_, y1) = ax.get_position().get_points()
        fig.add_artist(FancyArrowPatch(to_fig(p3), (x0 - 0.008, 0.5 * (y0 + y1)), transform=fig.transFigure,
                                       connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=7,
                                       lw=0.8, color=col, alpha=0.75, shrinkA=4, shrinkB=0, zorder=0.5))


    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"fig1_overview.{ext}"), dpi=400)
    print("saved to", os.path.abspath(OUT_DIR))


if __name__ == "__main__":
    main()
