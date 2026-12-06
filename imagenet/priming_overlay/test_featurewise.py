"""[featurewise] CPU unit test of MatchingMM.pairing_cost(index) and featurewise_plans against brute force."""
import sys
from types import SimpleNamespace
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, '.')
import posttrain_mm as M
from concurrent.futures import ThreadPoolExecutor

torch.manual_seed(0)
C, B, k = 2, 8, 4
dims = {'a': 5, 'b': 17, 'c': 3}
weights = {'a': .5, 'b': 1.3, 'c': .2}
bw = {'a': 1.1, 'b': 2.0, 'c': .7}
m = M.MatchingMM.__new__(M.MatchingMM)
ident = lambda t: t
m.cross = SimpleNamespace(weights=weights, bandwidths=bw, global_classes_per_step=C,
                          context=SimpleNamespace(differentiable_sum=ident, detached_sum=ident))
m.plan_solver = ThreadPoolExecutor(4)
feat = {n: torch.randn(C * B, d, dtype=torch.float64).float() for n, d in dims.items()}
other = {n: torch.randn(C * B * k, d).float() + .3 for n, d in dims.items()}

base = m.pairing_cost(feat, other, C, B, k)
idx = {n: torch.arange(B * k).reshape(1, B, k).repeat(C, 1, 1) for n in dims}
assert torch.allclose(base, m.pairing_cost(feat, other, C, B, k, idx)), 'identity index != joint layout'
joint, collect = m.featurewise_plans(feat, other, C, B, k)
assert torch.allclose(joint, base, rtol=1e-5), (joint, base)
plans = collect()
fw = m.pairing_cost(feat, other, C, B, k, plans)
# brute force: per feature and class, exact plan with rows replicated k times, float64 direct differences
total = 0.
for n in dims:
    s = weights[n] / (2 * bw[n] ** 2)
    q = feat[n].double().reshape(C, B, -1).numpy()
    p = other[n].double().reshape(C, B * k, -1).numpy()
    for c in range(C):
        D = s * ((q[c][:, None] - p[c][None]) ** 2).sum(-1)
        r, cols = linear_sum_assignment(np.repeat(D, k, 0))
        total += D[r // k, cols].mean()
        got = np.sort(plans[n][c].numpy().ravel())
        assert (got == np.arange(B * k)).all(), 'each partner used exactly once'
        assert abs(D[np.arange(B)[:, None], plans[n][c].numpy()].mean() - D[r // k, cols].mean()) < 1e-6
total /= C
assert abs(fw.item() - total) < 1e-5, (fw.item(), total)
assert fw.item() < base.item()
# gradient flows through the indexed cost
g = {n: v.clone().requires_grad_(True) for n, v in feat.items()}
m.pairing_cost(g, other, C, B, k, plans).backward()
assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in g.values())
print(f'featurewise test ok: joint {base.item():.4f} -> featurewise {fw.item():.4f} (brute force {total:.4f})')
