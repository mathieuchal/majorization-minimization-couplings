"""[regions] CPU unit test of region_layout, MatchingMM.region_plans and region_cost against brute force, and of the
r = 1 region path against the featurewise path."""
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, '.')
import posttrain_mm as M

# --- layout: a 4 x 4 x 3 map with its mean and 2 x 2 pooled map, a 3 x 3 x 2 map with its mean, a global vector
dims = {'a': 48, 'a_mean': 3, 'a_mean_2': 12, 'b': 18, 'b_mean': 2, 'g': 5}
lay = M.region_layout(dims, 2)
assert [len(v) for v in lay.values()] == [4, 1, 4, 4, 1, 1], {n: len(v) for n, v in lay.items()}
assert lay['a'][0].tolist() == [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17]          # positions (0,0) (0,1) (1,0) (1,1)
assert lay['a'][3].tolist() == [30, 31, 32, 33, 34, 35, 42, 43, 44, 45, 46, 47]    # positions (2,2) (2,3) (3,2) (3,3)
assert [len(c) // 2 for c in lay['b']] == [4, 2, 2, 1]                              # 3 x 3 map: rows/cols {0,1} | {2}
assert [len(c) // 3 for c in lay['a_mean_2']] == [1, 1, 1, 1]
assert len(M.region_layout(dims, 4)['a']) == 16 and len(M.region_layout(dims, 4)['a_mean_2']) == 4
assert all(len(v) == 1 for v in M.region_layout(dims, 1).values())

# --- matcher stub
torch.manual_seed(0)
C, B, k = 2, 8, 4
weights = {n: w for n, w in zip(dims, (.5, .3, .7, 1.3, .2, .4))}
bw = {n: s for n, s in zip(dims, (1.1, .9, 1.4, 2.0, .7, 1.2))}


def matcher(regions):
    m = M.MatchingMM.__new__(M.MatchingMM)
    ident = lambda t: t
    m.cross = SimpleNamespace(weights=weights, bandwidths=bw, global_classes_per_step=C,
                              context=SimpleNamespace(differentiable_sum=ident, detached_sum=ident))
    m.plan_solver = ThreadPoolExecutor(4)
    m.regions, m._layout, m.pair_cost = regions, None, 'direct'
    return m


x = {n: torch.randn(C * B, 1, d) for n, d in dims.items()}
x['a_mean'] = x['a'].reshape(C * B, 16, 3).mean(1, keepdim=True)                  # consistent means (layout check)
x['b_mean'] = x['b'].reshape(C * B, 9, 2).mean(1, keepdim=True)
x = {n: v.reshape(C * B, -1) for n, v in x.items()}
other = {n: torch.randn(C * B * k, d) + .3 for n, d in dims.items()}

# --- r = 1 region path == featurewise path (plans, value, gradient)
m1, m2 = matcher(1), matcher(2)
joint_f, coll_f = m1.featurewise_plans(x, other, C, B, k)
plans_f = coll_f()
lay1 = {n: [torch.arange(d)] for n, d in dims.items()}
joint_r, coll_r = m1.region_plans(x, other, C, B, k, lay1)
plans_r = coll_r()
assert torch.allclose(joint_f, joint_r, rtol=1e-6), (joint_f, joint_r)
assert all(torch.equal(plans_f[n], plans_r[n][0]) for n in dims), 'r = 1 plans differ'
g1 = {n: v.clone().requires_grad_(True) for n, v in x.items()}
g2 = {n: v.clone().requires_grad_(True) for n, v in x.items()}
v1 = m1.pairing_cost(g1, other, C, B, k, plans_f)
v2 = m1.region_cost(g2, other, C, B, k, {n: plans_r[n] for n in dims}, lay1)
v1.backward(), v2.backward()
assert torch.allclose(v1, v2, rtol=1e-5), (v1, v2)
assert all(torch.allclose(g1[n].grad, g2[n].grad, rtol=1e-4, atol=1e-7) for n in dims), 'r = 1 gradients differ'

# --- r = 2: plans and value against float64 brute force; gradient against the direct per-region sum
joint2, coll2 = m2.featurewise_plans(x, other, C, B, k)
assert torch.allclose(joint2, joint_f, rtol=1e-5), 'joint E-step cost must not depend on the split'
plans2 = coll2()
layout = m2.region_columns(x)
assert [len(v) for v in layout.values()] == [4, 1, 4, 4, 1, 1]
total = 0.
for n in dims:
    s = weights[n] / (2 * bw[n] ** 2)
    q = x[n].double().reshape(C, B, -1).numpy()
    p = other[n].double().reshape(C, B * k, -1).numpy()
    for g, cols in enumerate(lay[n]):
        for c in range(C):
            D = s * ((q[c][:, cols][:, None] - p[c][:, cols][None]) ** 2).sum(-1)
            r, cc = linear_sum_assignment(np.repeat(D, k, 0))
            total += D[r // k, cc].mean() / C
            got = plans2[n][g, c].numpy()
            assert (np.sort(got.ravel()) == np.arange(B * k)).all(), 'each partner used exactly once'
            assert abs(D[np.arange(B)[:, None], got].mean() - D[r // k, cc].mean()) < 1e-6
g3 = {n: v.clone().requires_grad_(True) for n, v in x.items()}
v3 = m2.pairing_cost(g3, other, C, B, k, plans2)
assert abs(v3.item() - total) < 1e-5, (v3.item(), total)
assert v3.item() < v1.item(), 'regions must lower the cost'
v3.backward()
g4 = {n: v.clone().requires_grad_(True) for n, v in x.items()}
direct = 0.
ar = torch.arange(C)[:, None, None]
for n in dims:
    q = g4[n].reshape(C, B, -1)
    p = other[n].reshape(C, B * k, -1)
    for g, cols in enumerate(layout[n]):
        pg = p[..., cols][ar, plans2[n][g]]
        direct = direct + weights[n] * ((q[..., cols][:, :, None] - pg).square().sum(-1) / (2 * bw[n] ** 2)).mean((-1, -2))
(direct.sum() / C).backward()
assert all(torch.allclose(g3[n].grad, g4[n].grad, rtol=1e-4, atol=1e-7) for n in dims), 'r = 2 gradients differ'
# layout check catches a channels-first map
bad = dict(x, a=x['a'].reshape(C * B, 16, 3).transpose(1, 2).reshape(C * B, -1))
try:
    matcher(2).region_columns(bad)
    raise SystemExit('layout check did not fire')
except ValueError:
    pass
# --- [emd] network-simplex step plans (mm.step_solver = emd): same optimal costs as linear_sum_assignment
for mm_ in (m1, m2):
    mm_.step_solve = M._solve_k_emd
plans_e = m1.featurewise_plans(x, other, C, B, k)[1]()
ve = m1.pairing_cost({n: v.clone() for n, v in x.items()}, other, C, B, k, plans_e)
assert torch.allclose(ve, v1.detach(), rtol=1e-6), (ve, v1)
plans_e2 = m2.featurewise_plans(x, other, C, B, k)[1]()
ve2 = m2.pairing_cost({n: v.clone() for n, v in x.items()}, other, C, B, k, plans_e2)
assert abs(ve2.item() - total) < 1e-5, (ve2.item(), total)
assert all(sorted(plans_e2[n][g, c].flatten().tolist()) == list(range(B * k))
           for n in dims for g in range(len(layout[n])) for c in range(C)), 'emd: each partner used exactly once'
rng = np.random.default_rng(0)
for kk, mm in ((4, 64), (8, 64), (3, 5)):
    Cm = rng.random((mm, mm * kk)) + rng.random((mm, 1))
    a, b = M._solve_k(Cm, kk), M._solve_k_emd(Cm, kk)
    assert abs(a[2] - b[2]) <= 1e-9 * a[2] and a[1] == b[1], (kk, a[1:], b[1:])
print(f'regions test ok: featurewise {v1.item():.4f} -> r=2 regions {v3.item():.4f} (brute force {total:.4f}); '
      f'emd plans: same costs')
