"""One Minimize step on a batch, 8-Gaussian ring (ICML draft, Fig. mm-batch, just before Sec. 3.2; 2026-11-20).

Same target, noise and colours as the cost-construction figure of the appendix (fig:costfig): 8 Gaussian modes on a
ring, N(0, s0^2 I) noise at the centre, plasma colours. Every panel shows a large sample of the target in light grey.
  (a) the current model's coupling pi_{T_theta^k} = (Id, T_theta^k)_# p0 on a batch: noise z_i -> outputs T(z_i).
      T is smooth but wrong: its outputs fall between and short of the 8 modes, and its direction swirls
      with the noise norm, so the pairs cross (scrambled coupling);
  (b) Minimize: exact assignment (Hungarian, l2) of the same outputs T(z_i) to a data batch x_j (dark grey, also
      shown in (a)); the model's coupling of (a), faint, in the same colours;
  (c) the new coupling pi^{k+1}: each z_i paired with the data point assigned to T(z_i).
Each atom i keeps one colour in all panels: the mode of its data point in pi^{k+1}.

python make_fig_mm_batch.py [out.pdf] [preview.png] [--eq]
  --eq: arXiv version (2026-11-23): same width as fig_floor_eq.pdf (4.4in) and, as there, each panel titled by the
        equation of the object it shows: (a) the model's coupling, (b) the assignment problem solved on the batch,
        (c) the new coupling (Prop. "Minimize step = OT", (ii)).
"""
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

EQ = "--eq" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--eq"]
OUT = ARGS[0] if len(ARGS) > 0 else "fig_mm_batch.pdf"
PNG = ARGS[1] if len(ARGS) > 1 else None
SC = 1.3 if EQ else 1.0  # length scale of marks: panels are 1.3x wider in the --eq layout
TFS = {"fontsize": 7.2} if EQ else {}  # title size of fig_floor_eq.pdf; default titles unchanged
rng = np.random.default_rng(0)
M, PER, R, S_MODE, S0 = 8, 10, 5.0, 0.45, 0.8  # modes, batch points per mode, ring radius, mode std, noise std
ang = 2 * np.pi * np.arange(M) / M
centres = R * np.stack([np.cos(ang), np.sin(ang)], 1)
cols = mpl.colormaps["plasma"](0.05 + 0.87 * np.arange(M) / (M - 1))


def sample_data(n_per):
    lab = np.repeat(np.arange(M), n_per)
    return centres[lab] + S_MODE * rng.standard_normal((len(lab), 2)), lab


def T(z):
    """Current model: a smooth but wrong map. The output direction is not the noise direction: it swirls with the noise
    norm (so atoms of one direction spread over several modes) and is distorted by a smooth irregular term; it is
    pulled part-way towards the 4 directions half-way between two modes. The radius falls short of the ring and
    wobbles, and a smooth z-dependent jitter makes the outputs look noisy."""
    phi = np.arctan2(z[:, 1], z[:, 0])
    rho = np.linalg.norm(z, axis=1) / S0
    a0, step = np.pi / M, 4 * np.pi / M  # 22.5 deg and 90 deg
    k = np.round((phi - a0) / step)
    psi = a0 + step * k + 0.7 * (phi - a0 - step * k)
    psi = psi + 2.3 * (rho - 1) + 0.5 * np.sin(2 * phi + 0.3) + 0.1 * np.sin(5 * phi + 2.5)
    r = 0.78 * R + 0.3 * (rho - 1) + 0.45 * np.sin(2 * phi + 0.7)
    out = r[:, None] * np.stack([np.cos(psi), np.sin(psi)], 1)
    return out + 0.45 * np.stack([np.sin(4.0 * z[:, 1] + 1.3), np.cos(3.5 * z[:, 0] + 0.4)], 1)


x, lab = sample_data(PER)  # data batch
n = len(x)
phi0 = 2 * np.pi * (np.arange(n) + rng.random(n)) / n  # N(0, s0^2 I) noise, angles stratified so that every
z = S0 * np.sqrt(-2 * np.log(rng.random(n)))[:, None] * np.stack([np.cos(phi0), np.sin(phi0)], 1)  # blob gets n/4
y = T(z)
_, sig = linear_sum_assignment(((y[:, None] - x[None]) ** 2).sum(-1))  # Minimize: exact assignment
col = cols[lab[sig]]  # colour of atom i = mode of its new data point
bg, _ = sample_data(120)  # light-grey sample of the target
print(f"mean |T(z) - x_sigma|^2 = {((y - x[sig]) ** 2).sum(1).mean():.2f}")

# ---------------------------------------------------------------- figure (style of fig:costfig), column width
mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.5})
fig, axs = plt.subplots(1, 3, figsize=(4.4, 1.62) if EQ else (3.35, 1.3))
dot = dict(s=3.2 * SC**2, edgecolors="white", linewidths=0.15 * SC, zorder=3)
for ax in axs:
    ax.scatter(bg[:, 0], bg[:, 1], s=1.2 * SC**2, c="0.86", linewidths=0, zorder=0)


def links(ax, a, b, c, lw=0.3, alpha=0.6):
    for i in range(n):
        ax.plot([a[i, 0], b[i, 0]], [a[i, 1], b[i, 1]], color=c[i], lw=lw * SC, alpha=alpha, zorder=1)


ax = axs[0]  # current model's coupling, over the data batch (dark grey)
ax.scatter(x[:, 0], x[:, 1], c="0.35", **dot)
links(ax, z, y, col)
ax.scatter(z[:, 0], z[:, 1], c=col, **dot)
ax.scatter(y[:, 0], y[:, 1], c=col, **dot)
ax.set_title(r"(a) $\pi_{T_{\theta^k}}=(\mathrm{Id},T_{\theta^k})_{\#}\mu_0$" if EQ else r"(a) Model $\pi_{T_{\theta^k}}$",
             pad=1, **TFS)
ax = axs[1]  # Minimize: assignment of the same outputs to the data batch; faint: the model's coupling of (a)
links(ax, z, y, col, lw=0.25, alpha=0.18)
ax.scatter(z[:, 0], z[:, 1], c=col, s=2.0 * SC**2, linewidths=0, alpha=0.3, zorder=1)
links(ax, y, x[sig], col, lw=0.45, alpha=0.9)
ax.scatter(x[:, 0], x[:, 1], c="0.35", **dot)
ax.scatter(y[:, 0], y[:, 1], c=col, **dot)
ax.set_title(r"(b) $\mathrm{min}_{\sigma}\,{\sum}_{i}\,\Vert T_{\theta^k}(z_i)-x_{\sigma(i)}\Vert^2$" if EQ else r"(b) Minimize",
             pad=1, **TFS)
ax = axs[2]  # new coupling
links(ax, z, x[sig], col)
ax.scatter(z[:, 0], z[:, 1], c=col, **dot)
ax.scatter(x[sig, 0], x[sig, 1], c=col, **dot)
ax.set_title(r"(c) $\pi^{k+1}=(\mathrm{Id},\nabla\varphi_k\circ T_{\theta^k})_{\#}\mu_0$" if EQ
             else r"(c) Coupling $\pi^{k+1}$", pad=1, **TFS)
lim = R + 3 * S_MODE
for ax in axs:
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
fig.subplots_adjust(left=0.0, right=1.0, top=0.9, bottom=0.0, wspace=0.04 if EQ else 0.03)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
if PNG:
    fig.savefig(PNG, dpi=400, bbox_inches="tight", pad_inches=0.01)
