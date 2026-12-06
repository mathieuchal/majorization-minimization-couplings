"""Check the E-step cost options of posttrain_mm.py on CPU with a fake generator, encoder and dataset:
  FeatureSketch   deterministic for a seed, balanced buckets, linear, |S u|^2 unbiased with relative std ~ sqrt(2 / d)
  _sq_costs       = brute-force squared distances
  estep_atoms_once  chunk_costs_once = brute-force feature costs (atoms -> targets, atoms -> repulsion atoms)
  estep_sketch    build_sketch writes every row's sketch (float16) and its metadata; prepare_sketch loads it and rejects
                  a mismatched cache; chunk_costs_sketch = brute-force costs in sketch space
  estep_check     check_chunk / report_check: plans from the reference costs keep 100%, sketched plans keep most of the
                  cost reduction at large d and the gate raises when they keep less than mm.estep_min_recovery
  validate_estep  accepts the production settings, rejects bad ones
The GPU path (the original two-pass chunk_costs as reference, real encoders) is checked by mm.estep_check_chunks in
the run itself.

    CUDA_VISIBLE_DEVICES="" python test_estep.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(os.environ.get('PRIMING_ROOT', Path(__file__).resolve().parent))   # the Priming clone
if (ROOT / 'posttrain.py').exists():
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import posttrain_mm as pm

torch.manual_seed(0)
failures = []


def check(name, ok, detail=''):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        failures.append(name)


# ------------------------------------------------------------------ FeatureSketch
D, d = 20011, 512
s1, s2 = pm.FeatureSketch(D, d, 7, device='cpu'), pm.FeatureSketch(D, d, 7, device='cpu')
x, y = torch.randn(5, D), torch.randn(5, D)
check('sketch deterministic for a seed', torch.equal(s1(x), s2(x)))
check('sketch differs across seeds', not torch.allclose(s1(x), pm.FeatureSketch(D, d, 8, device='cpu')(x)))
check('sketch linear', torch.allclose(s1(x - y), s1(x) - s1(y), atol=1e-4))
inverse = torch.empty_like(s1.perm)
inverse[s1.perm] = torch.arange(len(s1.perm))
counts = torch.bincount(inverse[:D] // s1.L, minlength=d)
check('sketch buckets balanced', int(counts.max()) <= s1.L and int(counts.sum()) == D,
      f'(max {int(counts.max())} <= L = {s1.L})')
u = torch.randn(1, D)
ratios = torch.tensor([float(pm.FeatureSketch(D, d, seed, device='cpu')(u).square().sum() / u.square().sum())
                       for seed in range(300)])
check('|S u|^2 unbiased', abs(float(ratios.mean()) - 1) < 4 * (2 / d) ** .5 / 300 ** .5,
      f'(mean {float(ratios.mean()):.4f})')
check('|S u|^2 relative std ~ sqrt(2/d)', .7 < float(ratios.std()) / (2 / d) ** .5 < 1.3,
      f'(std {float(ratios.std()):.4f} vs {(2 / d) ** .5:.4f})')
try:
    s1(torch.randn(2, D + 1))
    check('sketch rejects a wrong width', False)
except ValueError:
    check('sketch rejects a wrong width', True)

a, b = torch.randn(6, 33), torch.randn(9, 33)
check('_sq_costs = brute force', np.allclose(pm._sq_costs(a, b), torch.cdist(a.double(), b.double()).square().numpy(),
                                             rtol=1e-4, atol=1e-4))


# ------------------------------------------------------------------ fake E-step state
class FakeModel:
    in_channels, input_size = 3, 8
    training = False

    def sample_images_with_grad(self, z, labels, sampling_args=None):
        return torch.tanh(z + .05 * labels.float()[:, None, None, None])

    def eval(self):
        pass

    def train(self, mode=True):
        pass


P_ROWS, CLASSES = 96, 3
labels = np.repeat(np.arange(CLASSES), P_ROWS // CLASSES)
images = torch.rand(P_ROWS, 3, 8, 8) + torch.from_numpy(labels).float()[:, None, None, None] * .2
reference = SimpleNamespace(order=np.arange(P_ROWS), original_labels=labels, _image=lambda i: images[int(i)])
WIDTH = 3 * 8 * 8 * 4                                         # flat feature width


def flat(matcher, imgs):                                     # fake encoder: a fixed nonlinear map, 4 x the pixels
    v = imgs.flatten(1).float()
    return torch.cat([v, v.square(), torch.sin(3 * v), torch.cos(2 * v)], 1)


def make_state(fb=8, k=2, sketch_dim=0, path=None, seed=4321):
    st = object.__new__(pm.PairingState)
    st.rank, st.world, st.fb, st.k, st.P = 0, 1, fb, k, P_ROWS
    st.device, st.labels, st.reference = 'cpu', labels, reference
    st.names, st.scale = ('f',), {'f': 1.}
    st.fetcher = pm.ThreadPoolExecutor(max_workers=2)
    st.sketch_dim, st.sketch_path, st.sketcher, st.cache = sketch_dim, path, None, None
    st.flat_features = flat
    st.fetch = lambda rows, classes: images[torch.as_tensor(np.asarray(rows))]

    def noise(r, positions, shape):
        out = torch.empty(len(positions), *shape)
        for i, p in enumerate(positions):
            out[i].normal_(generator=torch.Generator().manual_seed(1000 * r + int(p)))
        return out
    st.noise = noise
    pm.MM['estep_sketch_seed'] = seed
    return st


model, matcher, sampling = FakeModel(), SimpleNamespace(encoder=SimpleNamespace(manifest_digest='fake')), {}
k, r, c = 2, 3, 1
targets = np.random.default_rng(0).permutation(P_ROWS)       # position -> class-sorted row
tpos = np.flatnonzero(labels[targets] == c)[:20]              # a chunk of k m = 20 positions, m = 10 atoms
atoms = tpos[::k]
st = make_state(k=k)


def outputs(keys, offset):
    z = st.noise(r, np.asarray(keys) + offset, (3, 8, 8))
    return flat(None, model.sample_images_with_grad(z, torch.full((len(keys),), c)) * .5 + .5)   # as the E-step


brute_att = torch.cdist(outputs(atoms, 0).double(), flat(None, images[targets[tpos]]).double()).square().numpy()
brute_rep = torch.cdist(outputs(atoms, 0).double(), outputs(tpos, pm.REP).double()).square().numpy()
att, rep = st.chunk_costs_once(model, matcher, sampling, r, c, atoms, tpos, targets)
check('atoms-once costs = brute force (attraction)', att.shape == (10, 20) and np.allclose(att, brute_att, rtol=1e-4))
check('atoms-once costs = brute force (repulsion)', rep.shape == (10, 20) and np.allclose(rep, brute_rep, rtol=1e-4))

# ------------------------------------------------------------------ sketch cache: build, load, costs, metadata
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'sketch.npy'
    st = make_state(k=k, sketch_dim=64, path=path)
    st.prepare_sketch(matcher)
    meta = json.loads(path.with_suffix('.json').read_text())
    ref = pm.FeatureSketch(WIDTH, 64, 4321, device='cpu')
    want = ref(flat(None, images)).half().numpy()
    check('cache built: every row sketched', np.array_equal(np.load(path), want) and not Path(tmp, 'sketch.partial.npy').exists())
    check('cache metadata', meta['rows'] == P_ROWS and meta['D'] == WIDTH and meta['d'] == 64 and meta['seed'] == 4321
          and meta['encoder'] == 'fake', str({key: meta[key] for key in ('rows', 'D', 'd', 'seed')}))
    a_s, b_s = st.chunk_costs_sketch(model, matcher, sampling, r, c, atoms, tpos, targets)
    want_a = torch.cdist(ref(outputs(atoms, 0)).double(), torch.from_numpy(want[targets[tpos]]).double()).square().numpy()
    want_b = torch.cdist(ref(outputs(atoms, 0)).double(), ref(outputs(tpos, pm.REP)).double()).square().numpy()
    check('sketched costs = brute force in sketch space', np.allclose(a_s, want_a, rtol=1e-3, atol=1e-3)
          and np.allclose(b_s, want_b, rtol=1e-3, atol=1e-3))
    st2 = make_state(k=k, sketch_dim=64, path=path)
    st2.prepare_sketch(matcher)                                # loads, no rebuild
    check('cache reloaded', st2.cache.shape == (P_ROWS, 64))
    st3 = make_state(k=k, sketch_dim=64, path=path, seed=99)
    try:
        st3.prepare_sketch(matcher)
        check('cache with another seed rejected', False)
    except ValueError:
        check('cache with another seed rejected', True)

# ------------------------------------------------------------------ check_chunk / report_check (exact path faked by once)
with tempfile.TemporaryDirectory() as tmp:
    for dim, low, should_pass in ((WIDTH // 2, .5, True), (2, .999, False)):
        path = Path(tmp) / f'sketch_{dim}.npy'
        st = make_state(fb=8, k=k, sketch_dim=dim, path=path)
        st.prepare_sketch(matcher)
        st.chunk_costs = st.chunk_costs_once                   # the CUDA-only original path, replaced by its equal
        pm.MM['estep_min_recovery'] = low
        tp = np.flatnonzero(labels[targets] == c)[:32]
        a_s, b_s = st.chunk_costs_sketch(model, matcher, sampling, r, c, tp[::k], tp, targets)
        sums, maxes = st.check_chunk(model, matcher, sampling, r, c, tp[::k], tp, targets, a_s, b_s, pm._solve_k)
        once_keep = (sums[0] - sums[3]) / (sums[0] - sums[1]), (sums[5] - sums[8]) / (sums[5] - sums[6])
        try:
            metrics = st.report_check(sums, maxes)
            passed = True
        except RuntimeError as e:
            metrics, passed = {}, False
        check(f'check d = {dim}: atoms-once plans keep 100%', np.allclose(once_keep, 1.) and maxes[0] < 1e-6)
        check(f'check d = {dim}: gate {"passes" if should_pass else "raises"}', passed == should_pass,
              f"(sketched keep {metrics.get('coupling/check_sketch_att', float('nan')):.3f} / "
              f"{metrics.get('coupling/check_sketch_rep', float('nan')):.3f}, cache diff {maxes[1]:.1e})")
    pm.MM['estep_min_recovery'] = .9
    # atoms-once gate on plan recovery (>= 0.999), not on the largest cost-entry difference (the L-160 GPU check
    # found 3.2e-2 with plans keeping 1.0000 / 1.0000). sums per side: before, after, tf32, once, sketched; then count
    for once, mx0, should_pass in ((5., .05, True), (5.02, 0., False), (5., 0., True)):
        s = np.array([10., 5., 5.003, once, 5.1] * 2 + [1.])
        try:
            st.report_check(s, np.array([mx0, 1e-3]))
            passed = True
        except RuntimeError:
            passed = False
        check(f'atoms-once gate: keep {(10 - once) / 5:.3f}, max diff {mx0:g} -> {"passes" if should_pass else "raises"}',
              passed == should_pass)

# ------------------------------------------------------------------ validate_estep
good = dict(pm.MM, loss='pairing', estep_atoms_once=False, estep_sketch=32768,
            estep_sketch_cache='data/estep_sketch/x.npy', estep_check_chunks=2)
pm.validate_estep(good)
check('validate_estep accepts the production settings', True)
for bad in (dict(loss='ot_pair'), dict(estep_sketch_cache=''), dict(estep_sketch=-1), dict(estep_min_recovery=0.),
            dict(estep_atoms_once='yes'), dict(estep_check_chunks=1.5)):
    try:
        pm.validate_estep(dict(good, **bad))
        check(f'validate_estep rejects {bad}', False)
    except ValueError:
        check(f'validate_estep rejects {bad}', True)

print('ALL OK' if not failures else f'{len(failures)} FAILED: {failures}')
sys.exit(1 if failures else 0)
