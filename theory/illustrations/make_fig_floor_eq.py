"""Illustration of eq. (6) (arXiv draft, fig:floor-eq, right below eq:floor at the end of Sec. 2; 2026-11-23).

F(pi) = E_{p0}[Var_pi(x | z)] + min_theta ||T_theta - m_pi||^2: an exact regression on a coupling pi sends z to the
conditional mean m_pi(z) = E_pi[x | z], and the conditional variance is a floor no model can fit.
Same target, noise and style as make_fig_mm_batch.py: p1 = 8 Gaussian modes (std 0.45) on a ring of radius 5,
p0 = N(0, 0.8^2 I). Three couplings with target marginal p1, from most to least spread:
  (a) independent p0 x p1: kappa_z = p1 for every z, m_pi = 0, floor = Var(p1);
  (b) stochastic: z is attached to mode k with von Mises weights w_k(z) ~ exp(KAPPA cos(angle z - alpha_k)), then to a
      fresh point of that mode; the weights average to 1/8 by rotational symmetry, so the target marginal is p1;
  (c) deterministic pi_S, S(z) = c_k + s (u_r e_r + u_t e_t) with k the mode nearest to the direction of z,
      u_t = Phi^{-1}(position of the angle in its sector), u_r = Phi^{-1}(Rayleigh CDF of |z|/s0): S_# p0 = p1 exactly.
For three noise points z: samples of kappa_z (small dots), residuals x - m_pi(z) (thin lines), m_pi(z) (large dot).
Dark grey: the outputs m_pi(z) of the exact regression for z ~ p0. Titles: Var_pi(x | z), the same for every z.

python make_fig_floor_eq.py [out.pdf] [preview.png]
"""
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

OUT = sys.argv[1] if len(sys.argv) > 1 else "fig_floor_eq.pdf"
PNG = sys.argv[2] if len(sys.argv) > 2 else None
rng = np.random.default_rng(0)
M, R, S_MODE, S0, KAPPA = 8, 5.0, 0.45, 0.8, 3.0
alpha = 2 * np.pi * np.arange(M) / M
centres = R * np.stack([np.cos(alpha), np.sin(alpha)], 1)
VAR_P1 = R**2 + 2 * S_MODE**2


def sample_p1(n):
    return centres[rng.integers(M, size=n)] + S_MODE * rng.standard_normal((n, 2))


def weights(z):  # stochastic coupling (b): mode probabilities given z
    phi = np.arctan2(z[:, 1], z[:, 0])
    w = np.exp(KAPPA * np.cos(phi[:, None] - alpha[None]))
    return w / w.sum(1, keepdims=True)


def S(z):  # deterministic coupling (c), S_# p0 = p1
    phi = np.mod(np.arctan2(z[:, 1], z[:, 0]) + np.pi / M, 2 * np.pi)  # sector k covers [alpha_k - pi/M, alpha_k + pi/M)
    k = np.floor(phi / (2 * np.pi / M)).astype(int) % M
    u_t = norm.ppf(np.clip(phi / (2 * np.pi / M) - np.floor(phi / (2 * np.pi / M)), 1e-6, 1 - 1e-6))
    rho = np.linalg.norm(z, axis=1) / S0
    u_r = norm.ppf(np.clip(1 - np.exp(-rho**2 / 2), 1e-6, 1 - 1e-6))
    e_r = np.stack([np.cos(alpha[k]), np.sin(alpha[k])], 1)
    e_t = np.stack([-np.sin(alpha[k]), np.cos(alpha[k])], 1)
    return centres[k] + S_MODE * (u_r[:, None] * e_r + u_t[:, None] * e_t)


# three noise points: pointing at a mode, between two modes, in between; all away from the sector boundaries of S
PROBES = np.array([(1.3, 8.0), (1.0, 146.0), (0.9, 282.0)])  # (radius / s0, angle in degrees); modes 0, 3, 6
pz = S0 * PROBES[:, :1] * np.stack([np.cos(np.radians(PROBES[:, 1])), np.sin(np.radians(PROBES[:, 1]))], 1)
# palette of the other 2D figures (make_fig_mm_batch.py): plasma colour of a mode; a noise point takes the colour of
# the mode of S(z), as an atom takes the colour of the mode of its data point in fig:mm-batch
mode_cols = mpl.colormaps["plasma"](0.05 + 0.87 * np.arange(M) / (M - 1))
pcols = [mode_cols[int(np.argmin(((S(pz[i:i + 1]) - centres) ** 2).sum(1)))] for i in range(3)]
N_PART, N_OUT = 40, 700
zs = S0 * rng.standard_normal((N_OUT, 2))  # noise sample for the regressed outputs

panels = []
# (a) independent
parts = [sample_p1(N_PART) for _ in pz]
panels.append(dict(title="(a) Independent coupling", parts=parts, means=np.zeros((3, 2)),
                   outs=np.zeros((1, 2)), floor=1.0))
# (b) stochastic
wz = weights(pz)
parts = [centres[rng.choice(M, size=N_PART, p=w)] + S_MODE * rng.standard_normal((N_PART, 2)) for w in wz]
m_out = weights(zs) @ centres
floor_b = float(np.mean(2 * S_MODE**2 + R**2 - (m_out**2).sum(1)) / VAR_P1)
panels.append(dict(title="(b) Stochastic coupling", parts=parts, means=wz @ centres, outs=m_out, floor=floor_b))
# (c) deterministic
sp = S(pz)
panels.append(dict(title=r"(c) Deterministic $\pi_S$", parts=[sp[i:i + 1] for i in range(3)], means=sp,
                   outs=S(zs), floor=0.0))
print(f"floor (b) = {floor_b:.3f} Var(p1)")

mpl.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 7.5})
fig, axs = plt.subplots(1, 3, figsize=(4.4, 1.58))
bg = sample_p1(120 * M)
noise_pool = S0 * rng.standard_normal((500, 2))  # light pool of samples of p0
C_NOISE = 0.3 * mode_cols[0][:3] + 0.7  # light tint of the plasma indigo, as the light cells of make_fig_repulsion.py
lim = R + 3 * S_MODE
for ax, P in zip(axs, panels):
    ax.scatter(bg[:, 0], bg[:, 1], s=1.2, c="0.86", linewidths=0, zorder=0)
    ax.scatter(noise_pool[:, 0], noise_pool[:, 1], s=1.2, c=[C_NOISE], linewidths=0, zorder=0.5)
    ax.scatter(P["outs"][:, 0], P["outs"][:, 1], s=1.0 if len(P["outs"]) > 1 else 6, c="0.35",
               linewidths=0, alpha=0.55 if len(P["outs"]) > 1 else 1, zorder=1)
    for i in range(3):
        x, m = P["parts"][i], P["means"][i]
        for xx in x:  # residuals x - m_pi(z)
            ax.plot([m[0], xx[0]], [m[1], xx[1]], color=pcols[i], lw=0.25, alpha=0.35, zorder=2)
        ax.scatter(x[:, 0], x[:, 1], s=2.2, c=[pcols[i]], linewidths=0, alpha=0.8, zorder=3)
        ax.plot([pz[i, 0], m[0]], [pz[i, 1], m[1]], color=pcols[i], lw=0.7, ls=(0, (2, 1)), zorder=4)
        ax.scatter([m[0]], [m[1]], s=14, c=[pcols[i]], edgecolors="white", linewidths=0.5, zorder=5)
        ax.scatter([pz[i, 0]], [pz[i, 1]], s=8, marker="D", c=[pcols[i]], edgecolors="black", linewidths=0.3,
                   zorder=6)
    fl = r"\mathrm{Var}(\mu_1)" if P["floor"] == 1 else ("0" if P["floor"] == 0 else rf"{P['floor']:.2f}\,\mathrm{{Var}}(\mu_1)")
    # Var_pi(x | z) is the same for every z in all three panels: in (b) it only depends on the angle of z and stays in
    # [0.353, 0.356] Var(p1) for kappa = 3
    ax.set_title(P["title"].split(")")[0] + ") " + rf"$\mathrm{{Var}}_\pi(x\,|\,z)={fl}$", pad=1, fontsize=7.2)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")
fig.subplots_adjust(left=0.0, right=1.0, top=0.9, bottom=0.0, wspace=0.04)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
if PNG:
    fig.savefig(PNG, dpi=400, bbox_inches="tight", pad_inches=0.01)
print("saved", OUT)
