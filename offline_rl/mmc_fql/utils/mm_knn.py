"""State-neighbour index for the debiased MMQL step (agents/mmql.py, rep_knn > 0).

For every transition, its k nearest transitions in standardized state space among the OTHER episodes: other visits
of the behaviour policy to nearby states, used as the extra partners of an atom. Partner states are chosen from the
states only, so data actions and policy samples at these states still have the same law when the policy equals the
behaviour policy (Prop. debias (i)). Computed once per dataset on the GPU and cached.
Usage (precompute): python -m utils.mm_knn <env_name> <k>
"""
import os

import numpy as np

# Cache directory (one .npy per OGBench task name and k); relative paths resolve against the working directory (mmc_fql/).
CACHE = os.path.expanduser(os.environ.get('MMC_KNN_CACHE', 'knn_cache'))


def cache_path(env_name, k):
    return os.path.join(CACHE, f'{env_name}_k{k}.npy')


def knn_other_episodes(dataset, k, path, chunk=256):
    if os.path.exists(path):
        return np.load(path)
    import jax
    import jax.numpy as jnp

    N = dataset.size
    obs = np.asarray(dataset['observations']).reshape(N, -1).astype(np.float32)
    X = (obs - obs.mean(0)) / (obs.std(0) + 1e-3)
    ep = np.searchsorted(dataset.terminal_locs, np.arange(N), side='left')  # episode index of every transition
    Xd, epd = jnp.asarray(X), jnp.asarray(ep)
    sq = jnp.sum(Xd**2, 1)

    @jax.jit
    def nearest(q, eq):
        d = jnp.sum(q**2, 1)[:, None] + sq[None] - 2 * jnp.matmul(q, Xd.T, precision='highest')
        d = jnp.where(eq[:, None] == epd[None], jnp.inf, d)
        return jax.lax.top_k(-d, k)[1]

    out = []
    for i in range(0, N, chunk):
        q, eq = X[i:i + chunk], ep[i:i + chunk]
        n = len(q)
        if n < chunk:  # pad the last chunk to keep one compiled shape
            q, eq = np.pad(q, ((0, chunk - n), (0, 0))), np.pad(eq, (0, chunk - n), constant_values=-1)
        out.append(np.asarray(nearest(q, eq))[:n])
    idx = np.concatenate(out).astype(np.int32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, idx)
    return idx


if __name__ == '__main__':
    import sys
    import time

    from envs.env_utils import make_env_and_datasets

    env_name, k = sys.argv[1], int(sys.argv[2])
    _, _, train_dataset, _ = make_env_and_datasets(env_name)
    t = time.time()
    idx = knn_other_episodes(train_dataset, k, cache_path(env_name, k))
    X = np.asarray(train_dataset['observations']).reshape(train_dataset.size, -1)
    X = (X - X.mean(0)) / (X.std(0) + 1e-3)
    rng = np.random.default_rng(0)
    q = rng.choice(train_dataset.size, 2000, replace=False)
    d_nn = np.mean(np.sum((X[q] - X[idx[q, 0]]) ** 2, 1)) / X.shape[1]
    d_k = np.mean(np.sum((X[q] - X[idx[q, -1]]) ** 2, 1)) / X.shape[1]
    d_rand = np.mean(np.sum((X[q] - X[rng.choice(train_dataset.size, 2000)]) ** 2, 1)) / X.shape[1]
    a = np.asarray(train_dataset['actions'])
    a_nn = np.mean(np.sum((a[q] - a[idx[q]].mean(1)) ** 2, 1)) / a.shape[1]
    a_rand = np.mean(np.sum((a[q] - a[rng.choice(train_dataset.size, 2000)]) ** 2, 1)) / a.shape[1]
    print(f'{env_name}: N={train_dataset.size} k={k} in {time.time() - t:.0f}s | per-dim sq. state dist: 1st nn '
          f'{d_nn:.4f}, {k}th nn {d_k:.4f}, random {d_rand:.3f} | action vs mean of the {k} nn {a_nn:.3f}, '
          f'vs random {a_rand:.3f}')
