"""Partners at the solution nu_k = p1 (paper: tab:partners, app:repulsion).
Fixed batch of B outputs, m partners per output (exact assignment with capacity m, replicated rows). Reports the radial
slope of the attraction alone, sum <ybar - x, x> / sum |x|^2 (negative = towards the centre), and the second moment of
the debiased force E|ybar - x'bar|^2 (times m: flat if its variance is ~1/m). Laws: uniform unit disc in 2D (B=12, as
the cartoon fig:repulsion) and N(0, I_16) (B=16). Seed 0; the rng stream follows the loop order below.
Reported in tab:partners (m = 1/4/16): disc m*E|net|^2 .29/.26/.25, slope -.22/-.16/-.15 (m=64: .25, -.13);
gauss16 26.9/26.1/26.4, slope -.63/-.59/-.58 (the Gaussian m=64 row was not completed and is not reported).
CPU only: the disc rows take a few minutes; the Gaussian m=64 row (1024 x 1024 assignments) is the slow part.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
rng = np.random.default_rng(0)
def disc(m):
    a = 2*np.pi*rng.random(m); return np.sqrt(rng.random(m))[:, None]*np.stack([np.cos(a), np.sin(a)], 1)
def gauss(m, d=16): return rng.standard_normal((m, d))
def means(x, t, m):
    c = ((x[:, None]-t[None])**2).sum(-1); r, col = linear_sum_assignment(np.repeat(c, m, axis=0))
    return t[col[np.argsort(r)]].reshape(len(x), m, -1).mean(1)
for name, samp, B, reps in (("disc2", disc, 12, 300), ("gauss16", gauss, 16, 150)):
    for m in (1, 4, 16, 64):
        sl, f2 = [], []
        for _ in range(reps):
            x = samp(B); yb = means(x, samp(B*m), m); xb = means(x, samp(B*m), m)
            sl.append(((yb-x)*x).sum()/(x*x).sum()); f2.append(((yb-xb)**2).sum(1).mean())
        sl, f2 = np.array(sl), np.array(f2)
        print(f"{name} B={B} m={m:3d}: attraction slope {sl.mean():+.3f} (se {sl.std()/np.sqrt(reps):.3f})  "
              f"E|net|^2 {f2.mean():.4f}  m*E|net|^2 {m*f2.mean():.4f}", flush=True)
