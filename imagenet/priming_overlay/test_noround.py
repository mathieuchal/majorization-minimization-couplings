"""[estep_plan] Check mm.estep_plan = 'random' (no round matching) of posttrain_mm.py on CPU:
  e_step         every atom of a chunk gets k target and k repulsion positions of its own chunk, each position dealt
                 exactly once per side, with no model, encoder or matcher access; the deal is random (not the chunk's
                 order) and differs between rounds and between the two sides
  ranks          a rank-1-of-2 state draws the same partners as rank 0 (no all-reduce in this path)
  next_groups    steps take B atoms per class with k targets of the same class; no position is reused within a round
  validate_estep accepts the run's settings, rejects random with a joint step plan or with the E-step cost options
  defaults       MM['estep_plan'] is 'exact' and PairingState.__init__ keeps the exact round unless asked
  real scale     (inside a prepared Priming clone) the run's config passes posttrain.load_config and validate_estep; on the real labels
                 (1,281,167 rows, 16 classes x 64 atoms, k = 8, rounds of 125 then 250 updates) 1,300 updates roll over
                 the rounds without a short class, and a round's deal takes well under a second

    CUDA_VISIBLE_DEVICES="" python test_noround.py
"""
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(os.environ.get('PRIMING_ROOT', Path(__file__).resolve().parent))   # the Priming clone
ON_BOX = (ROOT / 'posttrain.py').exists()           # inside a prepared clone (configs, dataset labels)
if ON_BOX:
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import posttrain_mm as pm

failures = []


def check(name, ok, detail=''):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        failures.append(name)


class Bomb:
    """model / matcher / sampling stand-in: any use fails the test"""
    def __getattr__(self, name):
        raise AssertionError(f'random round touched {name}')

    def __iter__(self):
        raise AssertionError('random round touched sampling')


def make_state(labels, G, B, k, N, N_early=0, early_until=0, chunk=320, rank=0, world=1, seed=1234):
    st = object.__new__(pm.PairingState)
    st.rank, st.world, st.G, st.B, st.k = rank, world, G, B, k
    st.labels, st.P, st.seed = labels, len(labels), seed
    st.N, st.chunk = N, chunk
    st.N_early, st.early_until = N_early or N, early_until
    st.update, st.next_period, st.offset = 0, 0, 0
    st.unique, st.r, st.metrics = False, None, {}
    st.atoms_once, st.sketch_dim, st.sketcher, st.cache, st.check_chunks = False, 0, None, None, 0
    st.random_round = True
    return st


# ------------------------------------------------------------------ small fake dataset
CLASSES, PER = 6, 40
labels = np.repeat(np.arange(CLASSES), PER)                         # class-sorted rows
G, B, k, N = 2, 4, 3, 5                                             # S = 5 x 2 x 3 x 4 = 120 positions per round
bomb = Bomb()
st = make_state(labels, G, B, k, N, chunk=3)                        # chunks of <= 3 atoms: several per class
st.e_step(bomb, bomb, bomb)
S = N * G * k * B
cls = labels[st.targets]
chunks_ok, once_ok, same_chunk_ok, identity_cut, n_atoms = True, True, True, 0, 0
rng = np.random.default_rng([st.seed, 11, 0])                       # the chunks of round 0, as e_step builds them
for c in np.unique(cls):
    pos = rng.permutation(np.flatnonzero(cls == c))
    m_all = len(pos) // k
    for part in np.array_split(np.arange(m_all), max(1, int(np.ceil(m_all / st.chunk)))):
        if not len(part):
            continue
        tpos = pos[part[0] * k:(part[-1] + 1) * k]
        atoms = tpos[::k]
        a, b = st.att[atoms], st.rep[atoms]
        chunks_ok &= a.shape == (len(atoms), k) and b.shape == (len(atoms), k)
        once_ok &= np.array_equal(np.sort(a.ravel()), np.sort(tpos)) and np.array_equal(np.sort(b.ravel()), np.sort(tpos))
        same_chunk_ok &= bool((labels[st.targets[a]] == c).all())
        identity_cut += sum(np.array_equal(np.sort(a[j]), np.sort(tpos[k * j:k * j + k])) for j in range(len(atoms)))
        n_atoms += len(atoms)
check('every atom: k targets and k repulsion positions of its chunk', chunks_ok and same_chunk_ok)
check('each chunk position dealt exactly once per side', once_ok)
check('deal is random, not the chunk order', identity_cut <= .2 * n_atoms, f'({identity_cut} of {n_atoms} atoms)')
check('targets and repulsion dealt independently', not np.array_equal(st.att, st.rep))
check('no cost metrics, time and round logged', set(st.metrics) == {'coupling/time', 'coupling/period'}
      and st.metrics['coupling/time'] < 5, str(st.metrics))

st1 = make_state(labels, G, B, k, N, chunk=3, rank=1, world=2)
st1.e_step(bomb, bomb, bomb)
check('same deal on every rank', np.array_equal(st.att, st1.att) and np.array_equal(st.rep, st1.rep)
      and np.array_equal(st.targets, st1.targets))
first_att = st.att.copy()

# ------------------------------------------------------------------ next_groups over several rounds
st = make_state(labels, G, B, k, N, chunk=3)
used, rounds, groups_ok = {}, set(), True
for step in range(4 * N):
    classes, atoms, rows, reps = st.next_groups(bomb, bomb, bomb)
    rounds.add(st.r)
    groups_ok &= atoms.shape == (G, B) and rows.shape == (G, B, k) and reps.shape == (G, B, k)
    groups_ok &= bool((labels[rows] == classes[:, None, None]).all())
    groups_ok &= bool((labels[st.targets[reps]] == classes[:, None, None]).all())
    for side, p in (('att', st.att[atoms]), ('rep', reps)):
        key = (st.r, side)
        seen = used.setdefault(key, set())
        groups_ok &= not (seen & set(p.ravel().tolist()))
        seen.update(p.ravel().tolist())
check('next_groups: B atoms per class, k same-class targets and repulsion atoms, no reuse within a round',
      groups_ok, f'({len(rounds)} rounds)')
check('rounds draw different deals', len(rounds) >= 4 and not np.array_equal(st.att, first_att))

# ------------------------------------------------------------------ validate_estep and defaults
check("MM['estep_plan'] defaults to 'exact'", pm.MM['estep_plan'] == 'exact')
run = dict(pm.MM, loss='pairing', step_plan='featurewise', estep_plan='random', estep_atoms_once=False, estep_sketch=0,
           estep_sketch_cache='', estep_check_chunks=0)
pm.validate_estep(run)
check('validate_estep accepts the no-round settings', True)
for bad in (dict(step_plan='joint'), dict(loss='ot_pair'), dict(estep_sketch=32768, estep_sketch_cache='x.npy'),
            dict(estep_check_chunks=2), dict(estep_atoms_once=True), dict(estep_plan='none')):
    try:
        pm.validate_estep(dict(run, **bad))
        check(f'validate_estep rejects {bad}', False)
    except ValueError:
        check(f'validate_estep rejects {bad}', True)

stream = SimpleNamespace(rank=0, world_size=1, global_classes_per_step=G, samples_per_class=B)
matcher = SimpleNamespace(cross=SimpleNamespace(bandwidths={'f': 1.}, weights={'f': 1.}))
reference = SimpleNamespace(labels=SimpleNamespace(numpy=lambda: labels))
saved = dict(pm.MM)
pm.MM.update(loss='pairing', partners=k, refresh_every=N, chunk_size=3)
check('PairingState keeps the exact round by default', pm.PairingState(reference, stream, matcher).random_round is False)
pm.MM['estep_plan'] = 'random'
check('PairingState takes the random round when asked', pm.PairingState(reference, stream, matcher).random_round is True)
pm.MM.clear()
pm.MM.update(saved)

# ------------------------------------------------------------------ real scale (prepared clone only)
if ON_BOX:
    import posttrain as P
    from utils.config import load_yaml
    from utils.paths import resolve
    from data.imagenet import RealImages
    cfg_path = 'configs/posttrain/l160_mmc_m8_shaped.yaml'
    config = P.load_config(cfg_path)                                 # production checks
    mm = dict(pm.MM, **load_yaml(resolve(cfg_path, canonical=True))['mm'])
    pm.validate_estep(mm)
    lean = load_yaml(resolve('configs/posttrain/l160_mmc_m8_shaped_lean.yaml', canonical=True))['mm']
    estep_keys = {'estep_sketch', 'estep_sketch_cache', 'estep_sketch_seed', 'estep_check_chunks', 'estep_min_recovery'}
    same = {key: v for key, v in lean.items() if key not in estep_keys}
    check('run config: production checks pass, estep_plan random, rest = the lean shaped run',
          mm['estep_plan'] == 'random' and all(mm[key] == v for key, v in same.items())
          and mm['estep_sketch'] == 0 and mm['estep_check_chunks'] == 0 and not mm['estep_atoms_once'],
          f"(k {mm['partners']}, rounds {mm['early_refresh']} -> {mm['refresh_every']}, chunk {mm['chunk_size']})")
    real = RealImages(config['data']['encoder_cache'], config['data']['data_path'], workers=1).labels.numpy()
    st = make_state(real, 16, 64, int(mm['partners']), int(mm['refresh_every']), int(mm['early_refresh']),
                    int(mm['early_steps']), int(mm['chunk_size']), seed=int(mm['bank_seed']))
    t0, deal_times, starts, ok = time.time(), [], [], True
    for step in range(1300):
        before = st.r
        classes, atoms, rows, reps = st.next_groups(bomb, bomb, bomb)
        if st.r != before:
            deal_times.append(st.metrics['coupling/time'])
            starts.append((step, st.cur_N))
        ok &= bool((real[rows] == classes[:, None, None]).all()) and rows.shape == (16, 64, int(mm['partners']))
    # a round ends at its nominal length or a little earlier, when fewer than 16 classes keep 64 atoms (as in the exact
    # runs: l160_mmc_m8_shaped_lean's rounds last ~110-119 of 125, then ~230-240 of 250 updates)
    lengths = [(b[0] - a[0], a[1]) for a, b in zip(starts, starts[1:])]
    ok &= all(.8 * n <= n_done <= n for n_done, n in lengths)
    check('real scale: 1,300 updates roll over the rounds (125 then 250 updates) with same-class partners', ok,
          f'({len(deal_times)} rounds, lengths {[n for n, _ in lengths]}, deal max {max(deal_times):.2f}s, '
          f'total {time.time() - t0:.0f}s)')
    check('real scale: a round deal takes < 10 s', max(deal_times) < 10)

print('ALL OK' if not failures else f'{len(failures)} FAILED: {failures}')
sys.exit(1 if failures else 0)
