"""Conditional persistent pool for MMQL (persistent couplings of the paper's appendix, applied to the relaxed
conditional projection).

Pool atoms p in [K N]: source = (state index src[p] = p mod N, fixed noise Z[p]); target = dataset index tgt[p].
Init tgt = src (the exact conditional plan). Every ``refine_every`` steps, draw a fresh random
partition of the pool into blocks of size ``block``; in each block solve the exact assignment between the
block's sources and the block's currently owned targets under the relaxed conditional cost, and overwrite tgt on the
block. Each block update is a bijection of the block's targets, so tgt stays a K-fold copy of the dataset
(target marginal exact). Between refinements no assignment is solved: training batches are pool atoms with
their frozen (noise, target) pairs (zero intra-round target variance).
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment


class PersistentPool:
    def __init__(self, dataset, action_dim, K=1, block=512, refine_every=1000, seed=0, threads=8):
        self.dataset = dataset
        self.N = dataset.size
        self.K = K
        self.block = block
        self.refine_every = refine_every
        self.rng = np.random.default_rng(seed + 991)
        self.src = np.tile(np.arange(self.N), K)
        self.Z = self.rng.standard_normal((K * self.N, action_dim)).astype(np.float32)
        self.tgt = self.src.copy()
        self.y = None  # Frozen regression targets (dataset actions, or the kappa-blend with the drift).
        self.threads = threads
        self.stats = {}
        self.nn_global = -1.0
        self.knn = None  # [N, k] other-episode nearest states (utils/mm_knn.py); set by main.py when pool_knn > 0.

    def knn_blocks(self):
        """m-fold bank with neighbour targets (pool_knn > 0). Blocks hold all K atoms of G = block / K random states;
        the block's candidate targets are, for each of its states, the state's own transition plus K - 1 distinct
        random picks among its k nearest states of OTHER episodes (fresh every round). So the K atoms of a state are
        offered K distinct actions that the behaviour policy took at (nearly) that state, instead of K copies of its
        own action. Returns (atoms [nb, G K], candidate targets [nb, G K]), both state-major."""
        N, K = self.N, self.K
        G = self.block // K
        states = self.rng.permutation(N)
        nb = N // G
        states = states[: nb * G].reshape(nb, G)  # Remainder states keep their targets this round.
        atoms = (states[:, :, None] + N * np.arange(K)[None, None, :]).reshape(nb, G * K)
        pick = self.rng.random(self.knn.shape).argsort(1)[:, : K - 1]
        cand = np.concatenate([np.arange(N)[:, None], np.take_along_axis(self.knn, pick, 1)], 1)  # [N, K]
        return atoms, cand[states].reshape(nb, G * K)

    def estimate_global_nn(self, n_query=2000, n_ref=200000):
        """Mean squared per-dim distance from a state to its nearest dataset neighbour (standardized states)."""
        obs = self.dataset['observations'][: self.N].reshape(self.N, -1).astype(np.float32)
        mu, sd = obs.mean(0), obs.std(0) + 1e-3
        ref = (obs[self.rng.choice(self.N, min(n_ref, self.N), replace=False)] - mu) / sd
        q = (obs[self.rng.choice(self.N, n_query, replace=False)] - mu) / sd
        rn = (ref**2).sum(1)
        best = []
        for i in range(0, n_query, 250):
            d = (q[i:i + 250]**2).sum(1)[:, None] + rn[None] - 2 * q[i:i + 250] @ ref.T
            d[d < 1e-6] = np.inf  # exclude the query itself
            best.append(d.min(1))
        self.nn_global = float(np.maximum(np.concatenate(best), 0).mean() / obs.shape[1])
        return self.nn_global

    def rp_blocks(self, block):
        """Fresh random-projection tree over the atoms' standardized states: recursive count-balanced splits along
        random directions until leaves hold ``block`` atoms, so each block contains nearby states."""
        if not hasattr(self, '_X'):
            obs = self.dataset['observations'][: self.N].reshape(self.N, -1).astype(np.float32)
            self._X = (obs - obs.mean(0)) / (obs.std(0) + 1e-3)
        X = self._X
        stack, leaves = [np.arange(len(self.src))], []
        while stack:
            idx = stack.pop()
            nb = -(-len(idx) // block)
            if nb <= 1:
                leaves.append(idx)
                continue
            u = self.rng.standard_normal(X.shape[1]).astype(np.float32)
            proj = X[self.src[idx]] @ u
            k = (nb // 2) * block
            part = np.argpartition(proj, k)
            stack += [idx[part[:k]], idx[part[k:]]]
        return leaves

    def _cost_prep(self):
        """Dataset-level pieces of the modified costs (cost_cat / cost_sw / cost_z), computed once."""
        if hasattr(self, '_Xg'):
            return
        obs = self.dataset['observations'][: self.N].reshape(self.N, -1).astype(np.float32)
        act = self.dataset['actions'][: self.N].astype(np.float32)
        self._Xg = (obs - obs.mean(0)) / (obs.std(0) + 1e-3)
        sub = self.rng.choice(self.N, min(100000, self.N), replace=False)
        # Discrete coordinates (e.g. scene's button lock one-hots): at most 2 distinct values in the data.
        self.cat_dims = np.array([d for d in range(obs.shape[1]) if len(np.unique(obs[sub, d])) <= 2], dtype=int)
        # Action-relevant metric: weight of state dim d = squared norm of its ridge coefficients predicting the
        # (standardized) action from the standardized state; normalized to mean 1 (uniform weights = baseline).
        X, A = self._Xg[sub], (act[sub] - act.mean(0)) / (act.std(0) + 1e-6)
        B = np.linalg.solve(X.T @ X + 1e-2 * len(sub) * np.eye(X.shape[1]), X.T @ A)
        w = (B**2).sum(1)
        self.state_w = (w / w.mean()).astype(np.float32)
        self._act_mu, self._act_sd = act.mean(0), act.std(0) + 1e-6
        self.stats_static = {'pool/n_cat_dims': len(self.cat_dims), 'pool/sw_max': float(self.state_w.max())}

    def modify_cost(self, C, pred, src_idx, tgt_idx, Z, cfg):
        """Add the optional cost terms to the block cost C (rows: pool sources, columns: owned targets)."""
        act_all = self.dataset['actions']
        if cfg.get('cost_sw', 0):
            # Replace the state term by the action-relevant weighted metric (block-NN normalized, as lam_scale=nn).
            Xs, Xt = self._Xg[src_idx], self._Xg[tgt_idx]
            sw = self.state_w
            Cs = ((Xs**2) * sw).sum(1)[:, None] + ((Xt**2) * sw).sum(1)[None] - 2 * (Xs * sw) @ Xt.T
            Cs = np.maximum(Cs, 0)
            nn = np.where(Cs < 1e-8, np.inf, Cs).min(1)
            nn = nn[np.isfinite(nn)].mean() if np.isfinite(nn).any() else 1.0
            Ca = ((pred[:, None, :] - act_all[tgt_idx][None]) ** 2).sum(-1)
            C = Ca + cfg['lam'] * Cs / (nn + 1e-8)
        if cfg.get('cost_z', 0.0) > 0:
            # Noise-aware term: pair noise z_i with the standardized action of target j, so that within a state's
            # neighbourhood the assignment orders actions by z (breaks the "policy ignores z" fixed point).
            At = (act_all[tgt_idx] - self._act_mu) / self._act_sd
            Cz = (Z**2).sum(1)[:, None] + (At**2).sum(1)[None] - 2 * Z @ At.T
            C = C + cfg['cost_z'] * Cz / (Cz.mean() + 1e-8)
        if cfg.get('cost_cat', 0) and len(self.cat_dims):
            # Never borrow across a different discrete state (e.g. drawer / window lock state).
            obs = self.dataset['observations']
            Ds = obs[src_idx][:, self.cat_dims]
            Dt = obs[tgt_idx][:, self.cat_dims]
            mismatch = (np.abs(Ds[:, None, :] - Dt[None]) > 0.5).any(-1)
            C = C + 1e3 * mismatch
        return C

    def sample(self, batch_size):
        p = self.rng.integers(0, len(self.src), batch_size)
        self.last_idxs = self.src[p]  # dataset rows of the batch (debiased partners of the hybrid, rep_hyb > 0)
        batch = self.dataset.sample(batch_size, idxs=self.src[p])
        batch['mm_noises'] = self.Z[p]
        batch['mm_targets'] = (self.dataset['actions'][self.tgt[p]] if self.y is None else self.y[p])
        return batch

    def refine(self, agent):
        """One refinement round: fresh random partition, exact Hungarian per block, overwrite tgt."""
        t0 = time.time()
        cand = None
        if self.knn is not None:
            blocks, cand = self.knn_blocks()
        elif agent.config.get('pool_part', 'random') == 'rptree':
            blocks = [b for b in self.rp_blocks(self.block) if len(b) > 1]
        else:
            perm = self.rng.permutation(len(self.src))
            nb = len(perm) // self.block
            blocks = perm[: nb * self.block].reshape(nb, self.block)  # Remainder atoms keep their target this round.
        nb = len(blocks)
        obs_all, act_all = self.dataset['observations'], self.dataset['actions']
        kappa = agent.config['kappa']
        beta = agent.config.get('awr_beta', 0.0)
        if agent.config.get('pool_nn', 'block') == 'global' and self.nn_global < 0:
            self.estimate_global_nn()
        new_tgt = self.tgt.copy()
        y = None if kappa == 1.0 else act_all[self.tgt].copy()
        moved, leak, gain, cross = [], [], [], []
        cfg = agent.config
        modified = cfg.get('cost_sw', 0) or cfg.get('cost_z', 0.0) > 0 or cfg.get('cost_cat', 0)
        if modified:
            self._cost_prep()

        def solve(C):
            r, c = linear_sum_assignment(C)
            out = np.empty(len(r), dtype=np.int64)
            out[r] = c
            return out

        # GPU part sequential (cost matrices), CPU Hungarian in a thread pool, a chunk of blocks at a time.
        with ThreadPoolExecutor(self.threads) as ex:
            for c0 in range(0, nb, 64):
                chunk = blocks[c0:c0 + 64]
                Cs, drs, metas = [], [], []
                for ci, b in enumerate(chunk):
                    if cand is not None:
                        t_idx = cand[c0 + ci]  # Own + K - 1 other-episode neighbour transitions of each state.
                    elif beta > 0:
                        # AWR tilt (awr_beta > 0, not used in the paper): tilt the block's own dataset atoms (src, not the previous round's targets, so
                        # the tilt never compounds) by exp(A / (beta std A)); systematic resampling keeps B equal-
                        # weight atoms, so the assignment stays a permutation of the resampled block.
                        base = self.src[b]
                        A = np.asarray(agent.advantage(obs_all[base], act_all[base], self.Z[b]), dtype=np.float64)
                        w = np.exp((A - A.max()) / (beta * (A.std() + 1e-8)))
                        cdf = np.cumsum(w / w.sum())
                        u = (self.rng.random() + np.arange(len(b))) / len(b)
                        t_idx = base[np.minimum(np.searchsorted(cdf, u), len(b) - 1)]
                    else:
                        t_idx = self.tgt[b]  # Targets owned by the block.
                    # Rows: sources (state src[b], noise Z[b]); columns: owned targets (state t_idx, action t_idx).
                    # The cost's state term compares source states with target states; pass both via one call by
                    # evaluating predictions at the source states and building C against target states below.
                    C, dr = agent.pool_cost_xy(obs_all[self.src[b]], self.Z[b], obs_all[t_idx], act_all[t_idx],
                                                 self.nn_global)
                    C = np.asarray(C, dtype=np.float64)
                    if modified:
                        C = self.modify_cost(C, np.asarray(dr, dtype=np.float64), self.src[b], t_idx, self.Z[b],
                                             agent.config)
                    Cs.append(C)
                    drs.append(np.asarray(dr))
                    metas.append(t_idx)
                sols = list(ex.map(solve, Cs))
                for b, t_idx, sol, C, dr in zip(chunk, metas, sols, Cs, drs):
                    old = new_tgt[b].copy()
                    new_tgt[b] = t_idx[sol]
                    moved.append(np.mean(new_tgt[b] != old))
                    gain.append(np.mean(np.diag(C)) - np.mean(C[np.arange(len(b)), sol]))
                    leak.append(np.mean(new_tgt[b] != self.src[b]))
                    if cand is not None:  # Target taken from another state's candidates (state-major blocks).
                        cross.append(np.mean(sol // self.K != np.arange(len(b)) // self.K))
                    if y is not None:
                        y[b] = (1 - kappa) * dr + kappa * act_all[new_tgt[b]]
        self.tgt = new_tgt
        self.y = y
        self.stats = {'pool/frac_changed': float(np.mean(moved)), 'pool/frac_borrowed': float(np.mean(leak)),
                      'pool/cost_gain': float(np.mean(gain)), 'pool/refine_time': time.time() - t0, 'pool/nn_global': self.nn_global}
        if cand is not None:
            self.stats['pool/frac_cross'] = float(np.mean(cross))
        if modified:
            self.stats.update(self.stats_static)
            if len(self.cat_dims):  # Fraction of atoms whose target comes from a different discrete state.
                o = self.dataset['observations']
                self.stats['pool/cross_cat'] = float(
                    (np.abs(o[self.src][:, self.cat_dims] - o[self.tgt][:, self.cat_dims]) > 0.5).any(-1).mean())
        return self.stats
