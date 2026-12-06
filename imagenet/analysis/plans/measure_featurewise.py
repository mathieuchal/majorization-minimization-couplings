"""Table tab:imagenet-plans: matched cost and net-force energy of joint vs featurewise exact plans (and of the Sinkhorn
baseline's mini-batch plans) on the frozen final m = 4 joint-plan model (b160_mmc_m4_joint, step 25000, online weights).

Per class c (classes with >= n training images): m fresh atoms -> x = G(atom, c), n real images y of class c and n fresh
generated x' (repulsion population). Per feature f, scaled costs C_f(a, b) = w_f |phi_f(a) - phi_f(b)|^2 / (2 s_f^2)
(the post-training OT feature cost; sum_f C_f is the cost the pairing E-step matches on). Schemes, each solved on
the attraction side (x -> y) and the repulsion side (x -> x'):
  random    atom i <-> partners k i .. k i + k - 1 (the E-step's 'cost before')
  joint     the training plan: one exact plan on sum_f C_f, k partners per atom, m atoms vs n = k m
  group_fw  the joint plan picks each step group's partners (m / B groups of B = 64 atoms, B k partners each); inside
            the group one exact plan per feature (k partners)
  full_fw   one exact plan per feature over all n (k partners)
  ot_sink   official OT minibatch: B atoms vs 2B reals (cross) and vs B x' (self), featurewise Sinkhorn, eps mixture
  ot_exact  same minibatch, featurewise exact plans (2 partners cross, 1 self)
Per scheme: attraction and repulsion cost (sum over features of the plan-weighted cost, mean over atoms), their gap,
and the net-force energy mean_i sum_f |ybar_if - x'bar_if|^2 (scaled features; ybar, x'bar = plan-weighted partner
means), the squared norm of each sample's feature-space gradient of the debiased loss up to 2 x coefficient (phi(x_i)
cancels between the two terms). First class of each shard: also the joint plan from a TF32 cost (as the E-step
computes it) scored under the FP32 cost.

    CUDA_VISIBLE_DEVICES=0 python measure_featurewise.py --checkpoint .../step_025000.pth --shard 0 --shards 4 \
        --out outputs/plans_b160_mmc_m4_joint_25k
(see run_plans.sh; aggregate_featurewise.py prints the table.) Table rows: random, joint, group_fw ("per feature, within
each update's partners"), full_fw ("over all 1024 partners"), ot_sink ("Sinkhorn baseline, entropic"), ot_exact
("Sinkhorn baseline mini-batch, exact per feature"); columns attract ("matched cost") and force energy.
"""
import argparse
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(os.environ.get('PRIMING_ROOT', Path(__file__).resolve().parents[2] / 'Priming'))   # the Priming clone


def solve_k(cost, k):
    """Exact OT between m rows and k m columns, uniform masses (rows replicated k times): partners (m, k)."""
    _, cols = linear_sum_assignment(np.repeat(np.asarray(cost, np.float64), k, axis=0))
    return cols.reshape(len(cost), k)


def hard_cost(C, part):
    """mean_i (1/k) sum_j C[i, part[i, j]]"""
    return float(np.take_along_axis(C, part, 1).mean())


def hard_energy(YY, PP, YP, a, b):
    """mean_i |mean_j y_a[i,j] - mean_j x'_b[i,j]|^2 from squared distances (|u - v|^2 = mean d(u_j, v_l)
    - mean d(u_j, u_l) / 2 - mean d(v_j, v_l) / 2 for uniform weights)."""
    yy = YY[a[:, :, None], a[:, None, :]].mean((1, 2))
    pp = PP[b[:, :, None], b[:, None, :]].mean((1, 2))
    yp = YP[a[:, :, None], b[:, None, :]].mean((1, 2))
    return yp - .5 * yy - .5 * pp


def soft_energy(YY, PP, YP, A, Bw):
    """Same with dense weights A (m, ny), Bw (m, np) whose rows sum to 1."""
    yy = np.einsum('ij,jk,ik->i', A, YY, A)
    pp = np.einsum('ij,jk,ik->i', Bw, PP, Bw)
    yp = np.einsum('ij,jk,ik->i', A, YP, Bw)
    return yp - .5 * yy - .5 * pp


def selftest():
    rng = np.random.default_rng(0)
    F, m, n, d, k = 3, 8, 32, 5, 4
    y, p = rng.normal(size=(F, n, d)), rng.normal(size=(F, n, d)) + .3
    sq = lambda u, v: ((u[:, None] - v[None]) ** 2).sum(-1)
    a, b = rng.integers(0, n, (m, k)), rng.integers(0, n, (m, k))
    for f in range(F):
        direct = ((y[f][a].mean(1) - p[f][b].mean(1)) ** 2).sum(-1)
        assert np.allclose(direct, hard_energy(sq(y[f], y[f]), sq(p[f], p[f]), sq(y[f], p[f]), a, b))
        A, Bw = rng.random((m, n)), rng.random((m, n))
        A, Bw = A / A.sum(1, keepdims=True), Bw / Bw.sum(1, keepdims=True)
        direct = ((A @ y[f] - Bw @ p[f]) ** 2).sum(-1)
        assert np.allclose(direct, soft_energy(sq(y[f], y[f]), sq(p[f], p[f]), sq(y[f], p[f]), A, Bw))
    C = rng.random((m, m * k))
    part = solve_k(C, k)
    assert sorted(part.ravel().tolist()) == list(range(m * k))
    assert hard_cost(C, part) <= hard_cost(C, np.arange(m * k).reshape(m, k)) + 1e-12
    print('selftest ok')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint')
    ap.add_argument('--config', default='configs/posttrain/b160_mmc_m4_joint.yaml')
    ap.add_argument('--weights', default='online', choices=('online', 'ema'))
    ap.add_argument('--out')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--classes', type=int, default=48)
    ap.add_argument('--m', type=int, default=256)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--group', type=int, default=64)
    ap.add_argument('--feature-batch', type=int, default=128)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    m, k, B, fb = args.m, args.k, args.group, args.feature_batch
    n = m * k
    if m % B or 2 * B > n:
        raise ValueError('m must be a multiple of the group size and n >= 2 x group')
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'))  # numpy/scipy only

    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    from utils.paths import configure_environment
    hf_home, torch_home = configure_environment(out / f'cache_{args.shard}', phase='mm_measure')
    import torch
    from concurrent.futures import ThreadPoolExecutor
    import posttrain as P
    from data.imagenet import RealImages
    from losses.discrepancy import featurewise_sinkhorn_plan
    from models.encoders.load import FrozenEncoders
    torch.backends.cuda.matmul.allow_tf32 = False                     # FP32 costs (TF32 only for the check)
    dev = torch.device(args.device)

    config = P.load_config(args.config)
    mcfg, sampling = config['matching'], dict(config['sampling'])
    eps_mix = [(float(e), float(w)) for e, w in mcfg['epsilon_mixture'].items()]
    model = P.make_model(config, device=dev)
    state = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=False)
    weights = state['model'] if args.weights == 'online' else state['model_ema']['shadows']['0.999']
    missing = model.load_state_dict(weights, strict=args.weights == 'online')
    model.eval()
    step = state.get('current_step')
    del state, weights
    enc = FrozenEncoders(config['data']['encoder_cache'], stack=mcfg['stack'], device=args.device,
                         microbatch=mcfg['microbatch'], hf_home=hf_home, torch_home=torch_home,
                         mae_bf16_channels_last=mcfg.get('mae_bf16_channels_last', False), compile_encoders=False)
    names = tuple(sorted(enc.bandwidths))
    w = np.array([float(enc.weights[nm]) for nm in names])
    if not (w > 0).all():
        raise ValueError('expected positive feature weights')
    scale = {nm: math.sqrt(float(enc.weights[nm]) / (2. * float(enc.bandwidths[nm]) ** 2)) for nm in names}
    F = len(names)
    reference = RealImages(config['data']['encoder_cache'], config['data']['data_path'], workers=16)
    fetcher = ThreadPoolExecutor(max_workers=16)
    labels_sorted = reference.labels.numpy()
    counts = np.bincount(labels_sorted, minlength=1000)
    eligible = np.flatnonzero(counts >= n)
    classes = np.random.default_rng(args.seed).choice(eligible, args.classes, replace=False)[args.shard::args.shards]
    shape = (model.in_channels, model.input_size, model.input_size)
    print(f'shard {args.shard}: step {step}, {args.weights} weights, classes {classes.tolist()}, m={m} n={n} k={k} '
          f'B={B}, {F} features, missing={missing}', flush=True)

    @torch.no_grad()
    def feats(images):
        f = enc(images)
        return [f[nm].float().flatten(1) * scale[nm] for nm in names]

    @torch.no_grad()
    def generate(noise, c):
        lab = torch.full((len(noise),), int(c), device=dev, dtype=torch.long)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            img = model.sample_images_with_grad(noise, lab, sampling_args=dict(sampling)) * .5 + .5
        return img.float()

    def noise(seed, count):
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        return torch.randn(count, *shape, generator=g, device=dev)

    def blocks(count):
        return [slice(i, min(i + fb, count)) for i in range(0, count, fb)]

    def whole(count, make):
        out_f = None
        for sl in blocks(count):
            fs = make(sl)
            if out_f is None:
                out_f = [torch.empty(count, x.shape[1], device=dev) for x in fs]
            for o, x in zip(out_f, fs):
                o[sl] = x
            del fs
        return out_f

    def sqd(a, b):
        return (a.square().sum(1)[:, None] + b.square().sum(1)[None, :] - 2. * a @ b.T).clamp_min(0)

    def pairwise(A, Bs):   # per-feature (len A, len B) float32 numpy
        return np.stack([sqd(a, b).cpu().numpy() for a, b in zip(A, Bs)])

    def sinkhorn(cost_w):  # cost_w (F, r, c) weighted costs -> mixture plan rescaled to rows summing to 1
        unweighted = torch.from_numpy(cost_w / w[:, None, None]).float().to(dev)[:, None]
        plan = sum(wt * featurewise_sinkhorn_plan(unweighted, epsilon=e, num_iterations=mcfg['num_iterations'],
                                                  tolerance=mcfg['tolerance'])[0] for e, wt in eps_mix)
        return (plan[:, 0] * cost_w.shape[1]).double().cpu().numpy()

    results = []
    for ci, c in enumerate(classes.tolist()):
        t0 = time.time()
        rng = np.random.default_rng([args.seed, c])
        rows = np.flatnonzero(labels_sorted == c)
        ids = reference.order[rng.choice(rows, n, replace=False)]
        z_x = noise(args.seed * 100003 + 2 * c, m)
        z_p = noise(args.seed * 100003 + 2 * c + 1, n)
        X = whole(m, lambda sl: feats(generate(z_x[sl], c)))
        Y = whole(n, lambda sl: feats(torch.stack(list(fetcher.map(reference._image, ids[sl]))).to(dev)))
        XY, YY = pairwise(X, Y), pairwise(Y, Y)
        tf32_joint = None
        if ci == 0:
            torch.backends.cuda.matmul.allow_tf32 = True
            tf32_joint = sum(sqd(a, b).double().cpu().numpy() for a, b in zip(X, Y))
            torch.backends.cuda.matmul.allow_tf32 = False
        YP = np.empty((F, n, n), np.float32)
        for sl in blocks(n):
            fs = feats(generate(z_p[sl], c))
            for f, (yf, pf) in enumerate(zip(Y, fs)):
                YP[f][:, sl] = sqd(yf, pf).cpu().numpy()
            del fs
        del Y
        torch.cuda.empty_cache()
        Pf = whole(n, lambda sl: feats(generate(z_p[sl], c)))
        XP, PP = pairwise(X, Pf), pairwise(Pf, Pf)
        del X, Pf
        torch.cuda.empty_cache()
        t_feat = time.time() - t0

        side = {'att': XY, 'rep': XP}
        parts = {}
        rand = np.arange(n).reshape(m, k)
        joint_j = {s: pool.submit(solve_k, C.sum(0, dtype=np.float64), k) for s, C in side.items()}
        full_j = {s: [pool.submit(solve_k, C[f], k) for f in range(F)] for s, C in side.items()}
        ot_j = {'att': [pool.submit(solve_k, XY[f][:B, :2 * B], 2) for f in range(F)],
                'rep': [pool.submit(solve_k, XP[f][:B, :B], 1) for f in range(F)]}
        tf32_j = pool.submit(solve_k, tf32_joint, k) if tf32_joint is not None else None
        joint = {s: j.result() for s, j in joint_j.items()}
        groups = [np.arange(g, g + B) for g in range(0, m, B)]
        grp_j = {s: [[pool.submit(solve_k, side[s][f][g][:, joint[s][g].ravel()], k) for f in range(F)]
                     for g in groups] for s in side}
        for s in side:
            parts[('random', s)] = np.broadcast_to(rand, (F, m, k))
            parts[('joint', s)] = np.broadcast_to(joint[s], (F, m, k))
            parts[('full_fw', s)] = np.stack([j.result() for j in full_j[s]])
            gp = np.empty((F, m, k), np.int64)
            for g, jobs in zip(groups, grp_j[s]):
                cols = joint[s][g].ravel()
                for f, j in enumerate(jobs):
                    gp[f][g] = cols[j.result()]
            parts[('group_fw', s)] = gp
        rec = dict(cls=c, step=step, schemes={})
        for scheme in ('random', 'joint', 'group_fw', 'full_fw'):
            a, b = parts[(scheme, 'att')], parts[(scheme, 'rep')]
            att_f = np.array([hard_cost(XY[f], a[f]) for f in range(F)])
            rep_f = np.array([hard_cost(XP[f], b[f]) for f in range(F)])
            energy = sum(hard_energy(YY[f], PP[f], YP[f], a[f], b[f]) for f in range(F))
            rec['schemes'][scheme] = dict(att=att_f.sum(), rep=rep_f.sum(), gap=att_f.sum() - rep_f.sum(),
                                          energy=float(energy.mean()), att_f=att_f.tolist())
        # official OT minibatch: atoms [:B], reals [:2B], x' [:B]
        a2 = np.stack([j.result() for j in ot_j['att']])
        b1 = np.stack([j.result() for j in ot_j['rep']])
        att_f = np.array([hard_cost(XY[f][:B, :2 * B], a2[f]) for f in range(F)])
        rep_f = np.array([hard_cost(XP[f][:B, :B], b1[f]) for f in range(F)])
        energy = sum(hard_energy(YY[f][:2 * B, :2 * B], PP[f][:B, :B], YP[f][:2 * B, :B], a2[f], b1[f]) for f in range(F))
        rec['schemes']['ot_exact'] = dict(att=att_f.sum(), rep=rep_f.sum(), gap=att_f.sum() - rep_f.sum(),
                                          energy=float(energy.mean()), att_f=att_f.tolist())
        Aw, Bw = sinkhorn(XY[:, :B, :2 * B]), sinkhorn(XP[:, :B, :B])
        att_f = (Aw * XY[:, :B, :2 * B]).sum(-1).mean(-1)
        rep_f = (Bw * XP[:, :B, :B]).sum(-1).mean(-1)
        energy = sum(soft_energy(YY[f][:2 * B, :2 * B].astype(np.float64), PP[f][:B, :B].astype(np.float64),
                                 YP[f][:2 * B, :B].astype(np.float64), Aw[f], Bw[f]) for f in range(F))
        eff = float(np.mean(np.exp(-np.sum(np.where(Aw > 0, Aw * np.log(np.maximum(Aw, 1e-300)), 0.), -1))))
        rec['schemes']['ot_sink'] = dict(att=att_f.sum(), rep=rep_f.sum(), gap=att_f.sum() - rep_f.sum(),
                                         energy=float(energy.mean()), att_f=att_f.tolist(), eff_targets=eff)
        if tf32_j is not None:
            J = XY.sum(0, dtype=np.float64)
            rec['tf32'] = dict(max_abs_err=float(np.abs(tf32_joint - J).max()), mean_cost=float(J.mean()),
                               plan_cost_fp32=hard_cost(J, joint['att']), plan_cost_tf32=hard_cost(J, tf32_j.result()),
                               same_partners=float(np.mean(np.sort(tf32_j.result(), 1) == np.sort(joint['att'], 1))))
        rec['seconds'] = dict(features=t_feat, total=time.time() - t0)
        results.append(rec)
        line = '  '.join(f"{s} {v['att']:.4f}/{v['rep']:.4f} E={v['energy']:.4f}" for s, v in rec['schemes'].items())
        print(f'class {c} ({time.time() - t0:.0f}s, features {t_feat:.0f}s): {line}', flush=True)
        if 'tf32' in rec:
            print('  tf32 check:', rec['tf32'], flush=True)
        (out / f'shard{args.shard}.json').write_text(json.dumps(dict(names=names, results=results), indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
