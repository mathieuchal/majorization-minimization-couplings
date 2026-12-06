import copy
import os
import pickle
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.mm_ops import capacity_assign, perm_assign, project, sqdist, standardize
from utils.networks import ActorVectorField, Value


class MMQLAgent(flax.struct.PyTreeNode):
    """MM-coupling Q-learning (MMQL): a one-step policy a = T(s, z) trained by Majorize-Minimize.

    Every update is one outer MM step (Algorithm 1 with J = 1, fresh batch):
      Minimize: predict a_hat_i = T(s_i, z_i), optionally drift it along grad_a Q (q_drift),
                and project onto the batch's dataset actions with the relaxed conditional cost
                    C_ij = |a_hat_i - a_j|^2 + lam |e(s_i) - e(s_j)|^2 - eta Qn(s_i, a_j).
      Majorize: regress T(s_i, z_i) onto y_i = (1 - kappa) a_hat_i + kappa a_sigma(i), plus the DPG term -Q.
    Same critic, networks and loss scaling as FQL, with the distillation target replaced by y (no BC flow, no
    teacher). ``assign='identity'`` is the exact conditional projection, i.e. TD3+BC with a noise input.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic loss (identical to FQL), or the in-sample IQL losses (critic_type = 'iql')."""
        if self.config['critic_type'] == 'iql':
            # In-sample IQL critic (Kostrikov et al. 2022), as in Advantage Guidance: no policy action enters the
            # critic, so the advantage tilt of ag_loss is a stationary target (no critic -> targets -> policy -> critic
            # loop). V: expectile regression on min-ensemble target Q of dataset actions; Q: TD onto r + gamma m V(s').
            tq = self.network.select('target_critic')(batch['observations'], actions=batch['actions']).min(axis=0)
            v = self.network.select('value')(batch['observations'], params=grad_params)
            u = jax.lax.stop_gradient(tq) - v
            value_loss = jnp.mean(jnp.abs(self.config['expectile'] - (u < 0).astype(jnp.float32)) * u ** 2)
            next_v = jax.lax.stop_gradient(self.network.select('value')(batch['next_observations']))
            # H-step chunks (setting C): rewards = sum_i gamma^i r_{t+i}, bootstrap gamma^H V(s_{t+H}) (AG / Q-chunking).
            target_q = batch['rewards'] + self.config['discount'] ** self.config['horizon_length'] * batch['masks'] * next_v
            q = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
            q_loss = jnp.square(q - target_q).mean()
            return q_loss + value_loss, {
                'critic_loss': q_loss, 'value_loss': value_loss, 'v_mean': v.mean(),
                'q_mean': q.mean(), 'q_max': q.max(), 'q_min': q.min(),
            }
        rng, sample_rng = jax.random.split(rng)
        next_actions = self.sample_actions(batch['next_observations'], seed=sample_rng)
        next_actions = jnp.clip(next_actions, -1, 1)

        next_qs = self.network.select('target_critic')(batch['next_observations'], actions=next_actions)
        if self.config['q_agg'] == 'min':
            next_q = next_qs.min(axis=0)
        else:
            next_q = next_qs.mean(axis=0)

        # H-step chunks (setting C): next_actions is the policy's next chunk at s_{t+H}, bootstrapped with gamma^H.
        target_q = batch['rewards'] + self.config['discount'] ** self.config['horizon_length'] * batch['masks'] * next_q

        q = self.network.select('critic')(batch['observations'], actions=batch['actions'], params=grad_params)
        critic_loss = jnp.square(q - target_q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    @jax.jit
    def pool_cost_xy(self, obs_src, noises, obs_tgt, act_tgt, nn_override=-1.0):
        """Cost of one persistent-pool block: rows = sources (s_i, z_i), columns = the block's owned targets
        (s'_j, a_j). Column j is the target currently owned by row j, so diag(C) is the current pairing's cost.
        Returns (C, drifted predictions)."""
        # With a teacher, the minimize step projects the Q-free BC teacher's predictions (no drift with the Q term).
        net = 'actor_bc' if self.config['teacher'] else 'actor_onestep_flow'
        pred = self.network.select(net)(obs_src, noises)
        C, drifted, _ = self.assign_cost(obs_src, pred, obs_tgt, act_tgt, nn_override)
        if self.config['adv_cost'] > 0:
            # Advantage tilt in the coupling (cf. Advantage Guidance): Q(s_i, a_j) of every candidate target action at
            # the source state, standardized per row, i.e. per state over the block's candidate actions (the
            # neighbours' data actions play the role of AG's imagined actions). Approximates the target
            # pi_hat(a|s) exp(A(s, a) / beta) with 1 / beta ~ adv_cost.
            B = act_tgt.shape[0]

            def q_row(o):  # Q(s_i, a_j) for one source state against all B candidate actions.
                return self.network.select('critic')(jnp.repeat(o[None], B, axis=0), actions=act_tgt).mean(axis=0)

            Qp = jax.lax.map(q_row, obs_src, batch_size=32)  # 32 rows at a time bounds the activation memory.
            Qn = (Qp - Qp.mean(1, keepdims=True)) / (Qp.std(1, keepdims=True) + 1e-6)
            C = C - self.config['adv_cost'] * jax.lax.stop_gradient(Qn)
        return C, drifted

    @jax.jit
    def advantage(self, observations, actions, noises):
        """A(s, a) = Q(s, a) - Q(s, T(s, z)): advantage of a dataset action over the current policy's action."""
        pi = jnp.clip(self.network.select('actor_onestep_flow')(observations, noises), -1, 1)
        q = self.network.select('critic')(observations, actions=actions).mean(axis=0)
        v = self.network.select('critic')(observations, actions=pi).mean(axis=0)
        return q - v

    def embed(self, observations):
        """State embedding e(s): batch-standardized observations (critic encoder features for pixels)."""
        if self.config['encoder'] is not None:
            observations = self.network.select('critic_encoder')(observations)
        return jax.lax.stop_gradient(observations).reshape(observations.shape[0], -1)

    def assign_cost(self, obs_src, pred, obs_tgt, act_tgt, nn_override=-1.0):
        """Relaxed conditional cost, with optional Q drift (q_drift) and Q-in-cost (eta).

        ``obs_tgt is obs_src`` in the fresh-batch minimize step (sources and targets share the batch states)."""
        cfg = self.config
        B = act_tgt.shape[0]
        shared = obs_tgt is obs_src
        pred = jax.lax.stop_gradient(jnp.clip(pred, -1, 1))
        info = {}

        # Optional soft Q drift (q_drift > 0) before the hard projection (deterministic policy-gradient step).
        if cfg['q_drift'] > 0:
            def q_fn(a):
                return self.network.select('critic')(obs_src, actions=a).mean(axis=0).sum()

            g = jax.grad(q_fn)(pred)
            g = g / (jnp.sqrt(jnp.mean(jnp.sum(g**2, -1))) + 1e-8)  # unit batch-RMS step, tau in action units
            drifted = pred + cfg['q_drift'] * g
            info['drift_norm'] = cfg['q_drift'] * jnp.sqrt(jnp.mean(jnp.sum(g**2, -1)))
        else:
            drifted = pred

        if shared:
            e_src = e_tgt = standardize(self.embed(obs_src))
        else:
            e = standardize(jnp.concatenate([self.embed(obs_src), self.embed(obs_tgt)], 0))
            e_src, e_tgt = e[: obs_src.shape[0]], e[obs_src.shape[0]:]
        C_act = sqdist(drifted, act_tgt)
        C_state = sqdist(e_src, e_tgt)
        if cfg['lam_scale'] == 'nn':
            # Scale-free price: lam = action cost paid to borrow from the typical in-batch nearest neighbour.
            excl = jnp.eye(B) * 1e9 if shared else jnp.where(C_state < 1e-8, 1e9, 0.0)
            nn = jnp.min(C_state + excl, axis=1).mean()
            # Pool with pool_nn='global': a dataset-level NN scale (a random block's NN is far in large state spaces).
            nn = jnp.where(nn_override > 0, nn_override, nn)
            C_state = C_state / (nn + 1e-8)
            info['state_nn'] = nn
        C = C_act + cfg['lam'] * C_state

        # Optional Q inside the relaxed cost (eta > 0) (borrow the best nearby action).
        if cfg['eta'] > 0:
            obs_rep = jnp.repeat(obs_src, B, axis=0)
            act_rep = jnp.tile(act_tgt, (B, 1))
            Qp = self.network.select('critic')(obs_rep, actions=act_rep).mean(axis=0).reshape(B, B)
            Qp = (Qp - Qp.mean()) / (Qp.std() + 1e-6)
            C = C - cfg['eta'] * Qp
        info['_C_act'] = C_act
        info['_C_state'] = C_state
        return jax.lax.stop_gradient(C), drifted, info

    def mm_targets(self, observations, actions, pred):
        """Minimize step: relaxed conditional projection of the (drifted) predictions onto dataset actions."""
        cfg = self.config
        B = actions.shape[0]
        C, drifted, info = self.assign_cost(observations, pred, observations, actions)
        C_act, C_state = info.pop('_C_act'), info.pop('_C_state')

        matched, perm = project(C, actions, mode=cfg['assign'], sinkhorn_eps=cfg['sinkhorn_eps'])
        targets = (1 - cfg['kappa']) * drifted + cfg['kappa'] * matched

        # Diagnostics: how often / how far actions are borrowed across states, and the coupling gain.
        ident_cost = jnp.mean(jnp.diag(C_act))
        info['ident_act_cost'] = ident_cost
        if perm is not None:
            idx = jnp.arange(B)
            info['frac_moved'] = jnp.mean(perm != idx)
            info['leak'] = jnp.mean(C_state[idx, perm])
            info['match_act_cost'] = jnp.mean(C_act[idx, perm])
            info['coupling_gain'] = ident_cost - info['match_act_cost']
        return jax.lax.stop_gradient(targets), info

    def debiased_partners(self, pred, obs_p, act_p, rep_p):
        """Minimize step of the debiased Majorize step (eq. debiased of the paper), on blocks of the batch.

        Block k holds ``nb`` atoms (s_i, z_i) and ``nb * m`` partner states: the atoms' own transitions followed by
        ``nb * (m - 1)`` fresh dataset transitions (random, or the atoms' state neighbours with rep_knn). Each atom is matched with capacity m, by the same exact rule and
        the same relaxed conditional cost, to the partners' data actions (attraction plan sigma) and to independent
        policy samples T(s'_j, z'_j) at the same partner states (repulsion plan tau). The two plans share the state
        cost, so if the policy equals the behaviour policy they have the same law (Prop. debias (i)).
        Returns the partner means (y_bar, x_bar) of every atom and diagnostics."""
        cfg = self.config
        B, da = pred.shape
        m, nb = cfg['rep_m'], cfg['rep_block']
        K = B // nb

        def blocks(x):  # [B + B(m-1), D] partner array -> [K, nb*m, D] with each block's own atoms first
            own_part = x[:B].reshape(K, nb, -1)
            return own_part if m == 1 else jnp.concatenate([own_part, x[B:].reshape(K, nb * (m - 1), -1)], 1)

        e = standardize(self.embed(obs_p))  # one embedding for all Bm partner states; atoms are the first B
        e_a, e_p = e[:B].reshape(K, nb, -1), blocks(e)
        y_p, x_p = blocks(act_p), blocks(rep_p)
        C_state = jax.vmap(sqdist)(e_a, e_p)  # [K, nb, nb*m]
        own = jnp.arange(nb)[None, :, None] == jnp.arange(nb * m)[None, None, :]
        if cfg['lam_scale'] == 'nn':
            # Price of borrowing from the typical nearest partner state (own transition excluded).
            nn = jnp.min(jnp.where(own, 1e9, C_state), axis=2).mean()
            C_state = C_state / (nn + 1e-8)
        x = jnp.clip(jax.lax.stop_gradient(pred), -1, 1).reshape(K, nb, da)
        C_att = jax.vmap(sqdist)(x, y_p) + cfg['lam'] * C_state
        C_rep = jax.vmap(sqdist)(x, x_p) + cfg['lam'] * C_state
        if cfg['rep_w'] > 0:
            cols = capacity_assign(jnp.concatenate([C_att, C_rep], 0), m)  # [2K, nb, m]
            c_att, c_rep = cols[:K], cols[K:]
        else:  # attraction only (ablation): the repulsion plan is not needed
            c_att = capacity_assign(C_att, m)
            c_rep = c_att
        take = jax.vmap(lambda v, c: v[c])  # [K, nb*m, D], [K, nb, m] -> [K, nb, m, D]
        y_bar = take(y_p, c_att).mean(2).reshape(B, da)
        x_bar = take(x_p, c_rep).mean(2).reshape(B, da)
        gather = jax.vmap(lambda M, c: jnp.take_along_axis(M, c, axis=1))
        info = {
            'self_partner': jnp.mean(jnp.any(c_att == jnp.arange(nb)[None, :, None], -1)),
            'att_state_cost': jnp.mean(gather(C_state, c_att)),
            'rep_state_cost': jnp.mean(gather(C_state, c_rep)),
            'state_nn': nn if cfg['lam_scale'] == 'nn' else 0.0,
        }
        return jax.lax.stop_gradient(y_bar), jax.lax.stop_gradient(x_bar), info

    def compute_flow_actions(self, observations, noises):
        """Behaviour-cloning flow pi_hat (FQL's actor_bc_flow), Euler method, clipped to the action box (ag = 1)."""
        actions = noises
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            actions = actions + self.network.select('actor_bc_flow')(observations, actions, t) / self.config['flow_steps']
        return jnp.clip(actions, -1, 1)

    def ag_proposal(self, observations, noises):
        """Imagined candidate actions of the tilted step (no gradient, clipped to the action box). ag_prop = flow: the BC flow
        pi_hat (FQL's teacher); self: the one-step policy itself (online actor, teacher-free); ema: its EMA copy;
        mmc: a one-step behaviour model T_b(s, z) trained by the debiased MMC step on data only (flow-free);
        pre: the same model pre-trained once per dataset (main.py --bc_pretrain) and frozen (the paper's T_b).
        ag_prop_noise scales the input noise (proposal temperature; 1.0 = unchanged, as in every paper run)."""
        noises = noises * self.config['ag_prop_noise']
        if self.config['ag_prop'] == 'flow':
            return self.compute_flow_actions(observations, noises)
        net = {'ema': 'ema_actor', 'mmc': 'actor_bc', 'pre': 'actor_bc'}.get(self.config['ag_prop'], 'actor_onestep_flow')
        return jax.lax.stop_gradient(jnp.clip(self.network.select(net)(observations, noises), -1, 1))

    def ag_candidates(self, observations, noises, K):
        """K imagined candidates per state [B, K, da] for B states (observations [B, ...], noises [B K, da]).
        ag_center = 1 (re-centred proposal, used on scene): re-centre the frozen proposal's K samples on the conditional-mean regressor bc_mean(s),
        a_k = mu(s) + sqrt(K / (K - 1)) (T_b(s, z_k) - mean_j T_b(s, z_j)): T_b keeps the shape (spread, modes), the
        exact-pair regression sets the centre (the relaxed state price of T_b's pre-training blurs its conditional mean)."""
        B = observations.shape[0]
        img = self.ag_proposal(jnp.repeat(observations, K, 0), noises).reshape(B, K, -1)
        if self.config['ag_center']:
            mu = self.network.select('bc_mean')(observations, jnp.zeros((B, img.shape[-1])))
            res = (img - img.mean(1, keepdims=True)) * jnp.sqrt(K / (K - 1))
            img = jax.lax.stop_gradient(jnp.clip(mu[:, None] + res, -1, 1))
        return img

    def ag_loss(self, batch, grad_params, rng):
        """Tilted debiased step (the MMC policy step on the advantage-tilted particle target, after Advantage Guidance).

        Per state s: candidates {data action, ag_k imagined actions from the BC flow pi_hat(.|s)}, advantages
        standardized per state over the candidates (A~ = (Q - mean) / sqrt(var + ag_delta)), weights softmax(A~ / ag_beta);
        systematic resampling draws ag_m equally weighted targets ~ pi_hat exp(A / beta) (SIR). ag_m fresh atoms at s are
        matched exactly (on-device permutation enumeration) to the targets (attraction) and to ag_m independent policy
        samples at s (repulsion); loss = attraction - rep_w repulsion + rep_clip box. All partners are on-state: no
        neighbours, no state cost. Fixed point = pi_hat exp(A / beta) up to the SIR error (debias Prop. (i)).
        Teacher-free (ag_prop = self / ema): the K imagined actions are the policy's own samples, no BC flow is trained;
        new mass enters only through the data action, so (idealized: exact SIR, fixed critic) the fixed point
        pi = pi_beta e^{A/beta} / ((K + 1) Z - K e^{A/beta}) stays on the behaviour support (a sharpened pi*).
        Returns (loss, BC flow loss, raw atom outputs [B m, da], their states, info)."""
        cfg = self.config
        obs, acts = batch['observations'], batch['actions']
        B, da = acts.shape
        K, m = cfg['ag_k'], cfg['ag_m']
        flow_rng, t_rng, img_rng, sir_rng, z_rng, rep_rng = jax.random.split(rng, 6)

        def rep(x, n):  # [B, ...] -> [B n, ...], state-major
            return jnp.repeat(x, n, axis=0)

        prop_info = {}
        if cfg['ag_prop'] == 'flow':
            # BC flow pi_hat: flow matching on dataset actions (FQL's loss).
            x0 = jax.random.normal(flow_rng, (B, da))
            t = jax.random.uniform(t_rng, (B, 1))
            vel = self.network.select('actor_bc_flow')(obs, (1 - t) * x0 + t * acts, t, params=grad_params)
            bc_flow_loss = jnp.mean((vel - (acts - x0)) ** 2)
        elif cfg['ag_prop'] == 'mmc':
            # Flow-free proposal: one-step behaviour model trained by the debiased MMC step (paper eq. debiased; capacity-m
            # plans to data partners, repulsion from its own samples, relaxed state cost lam), no Q term.
            bc_flow_loss, b_out, prop_info = self.debiased_loss(batch, grad_params, flow_rng, t_rng, net='actor_bc')
            prop_info = {f'prop_{k}': v for k, v in prop_info.items()}
            prop_info['prop_mse'] = jnp.mean((jnp.clip(b_out, -1, 1) - acts) ** 2)
        else:  # teacher-free (self / ema) or frozen pre-trained proposal (pre): nothing trained here
            bc_flow_loss = jnp.zeros(())
        if cfg['ag_center']:  # Re-centred proposal: conditional-mean regressor mu(s) on exact (s, a) pairs (MSE)
            mu_s = self.network.select('bc_mean')(obs, jnp.zeros_like(acts), params=grad_params)
            bc_flow_loss = jnp.mean((mu_s - acts) ** 2)
            prop_info = dict(prop_info, mean_mse=bc_flow_loss)

        # Candidates and per-state standardized advantages.
        img = self.ag_candidates(obs, jax.random.normal(img_rng, (B * K, da)), K)
        cand = jax.lax.stop_gradient(jnp.concatenate([acts[:, None], img.reshape(B, K, da)], 1))  # [B, K + 1, da]
        # ag_pess = 1: score the candidates with the slow Polyak target critic and the min over the 2 critics, to damp
        # the winner's curse of picking the best of K + 1 noisy estimates (overestimation fed back by the TD target).
        q_c = self.network.select('target_critic' if cfg['ag_pess'] else 'critic')(
            rep(obs, K + 1), actions=cand.reshape(B * (K + 1), da))
        # IQL / pessimistic scoring: min over the 2 critics (AG's aggregation); otherwise the ensemble mean.
        q_c = q_c.min(0) if (cfg['critic_type'] == 'iql' or cfg['ag_pess']) else q_c.mean(0)
        q_c = jax.lax.stop_gradient(q_c.reshape(B, K + 1))
        mu = q_c.mean(1, keepdims=True)
        sd = jnp.sqrt(q_c.var(1, keepdims=True) + cfg['ag_delta'])
        adv = (q_c - mu) / sd
        if cfg['ag_anchor'] > 0:
            # Anchored proposal: the data action keeps a fixed share rho of the targets; the tilt only reallocates the
            # rest among the K imagined actions. Fixed point (idealized) pi = rho pi_beta / (1 - (1 - rho) e^{A/beta} / Z):
            # on the behaviour support, with at least rho pi_beta everywhere. Without it (teacher-free proposal), the
            # self-proposal ranks the data action last (2% of targets) and the policy never reaches the data support.
            w = jnp.concatenate([jnp.full((B, 1), cfg['ag_anchor']),
                                 (1 - cfg['ag_anchor']) * jax.nn.softmax(adv[:, 1:] / cfg['ag_beta'], axis=1)], 1)
        else:
            w = jax.nn.softmax(adv / cfg['ag_beta'], axis=1)
        # Systematic resampling: m equally weighted targets per state.
        u = (jax.random.uniform(sir_rng, (B, 1)) + jnp.arange(m)[None]) / m
        idx = jnp.minimum(jax.vmap(jnp.searchsorted)(jnp.cumsum(w, 1), u), K)  # [B, m]
        y = jnp.take_along_axis(cand, idx[..., None], 1)  # [B, m, da]

        # m fresh atoms + m independent (clipped) policy samples per state; exact per-state plans.
        obs_m = rep(obs, m)
        x = self.network.select('actor_onestep_flow')(obs_m, jax.random.normal(z_rng, (B * m, da)), params=grad_params)
        xr = jax.lax.stop_gradient(jnp.clip(self.network.select('actor_onestep_flow')(
            obs_m, jax.random.normal(rep_rng, (B * m, da))), -1, 1)).reshape(B, m, da)
        xs = jnp.clip(jax.lax.stop_gradient(x), -1, 1).reshape(B, m, da)
        c_att = perm_assign(jax.vmap(sqdist)(xs, y))
        c_rep = perm_assign(jax.vmap(sqdist)(xs, xr))
        y_bar = jnp.take_along_axis(y, c_att[..., None], 1).reshape(B * m, da)
        x_bar = jnp.take_along_axis(xr, c_rep[..., None], 1).reshape(B * m, da)
        attraction = jnp.mean((x - y_bar) ** 2)
        repulsion = jnp.mean((x - x_bar) ** 2)
        box = jnp.mean(jax.nn.relu(jnp.abs(x) - 1) ** 2)
        loss = attraction - cfg['rep_w'] * repulsion + cfg['rep_clip'] * box
        info = {
            'bc_flow_loss': bc_flow_loss,
            'attraction': attraction, 'repulsion': repulsion, 'box': box,
            'out_of_box': jnp.mean(jnp.abs(x) > 1),
            'ess': jnp.mean(1.0 / jnp.sum(w ** 2, 1)),  # effective candidates per state (K + 1 = uniform, 1 = argmax)
            'frac_data_target': jnp.mean(idx == 0),  # share of targets that are the dataset action
            'adv_target': jnp.mean(jnp.take_along_axis(adv, idx, 1)),  # standardized advantage of the targets
            'q_sd': jnp.mean(jnp.sqrt(q_c.var(1))),  # raw per-state Q spread over the candidates
            'img_spread': jnp.mean(img.reshape(B, K, da).std(1)),  # BC flow spread over noise
            'force': jnp.sqrt(jnp.mean(jnp.sum((y_bar - x_bar) ** 2, -1))),
            '_mu': mu, '_sd': sd,
        }
        info.update(prop_info)
        return loss, bc_flow_loss, x, obs_m, info

    def debiased_loss(self, batch, grad_params, noise_rng, rep_rng, net='actor_onestep_flow'):
        """Debiased term attraction - rep_w * repulsion + rep_clip * box at fresh noise on the batch's states.
        Partners: the batch's own transitions + its xp_* transitions (rep_m > 1). Returns (loss, raw outputs, info).
        net = 'actor_bc': the one-step MMC behaviour model used as the tilted step's proposal (ag_prop = mmc), no Q term."""
        batch_size, action_dim = batch['actions'].shape
        noises = jax.random.normal(noise_rng, (batch_size, action_dim))
        actor_actions = self.network.select(net)(batch['observations'], noises, params=grad_params)
        obs_p, act_p = batch['observations'], batch['actions']
        if self.config['rep_m'] > 1:
            obs_p = jnp.concatenate([obs_p, batch['xp_observations']], 0)
            act_p = jnp.concatenate([act_p, batch['xp_actions']], 0)
        rep_p = jax.lax.stop_gradient(self.network.select(net)(
            obs_p, jax.random.normal(rep_rng, act_p.shape)))
        if self.config['rep_clip']:
            rep_p = jnp.clip(rep_p, -1, 1)
        if self.config['rep_match']:
            y_bar, x_bar, info = self.debiased_partners(actor_actions, obs_p, act_p, rep_p)
        else:
            # Local-average anchor (no matching): each atom keeps its own candidate set, i.e. its own transition
            # and its m - 1 neighbour transitions (atom-major rows). The force 2(x̄' - ȳ) is then the policy's
            # local mean minus the behaviour's local mean over the same states; the spread is left free.
            m = self.config['rep_m']

            def own_mean(v):
                return v[:batch_size] if m == 1 else (
                    v[:batch_size] + v[batch_size:].reshape(batch_size, m - 1, -1).sum(1)) / m

            y_bar, x_bar, info = jax.lax.stop_gradient(own_mean(act_p)), own_mean(rep_p), {}
        attraction = jnp.mean((actor_actions - y_bar) ** 2)
        repulsion = jnp.mean((actor_actions - x_bar) ** 2)
        box = jnp.mean(jax.nn.relu(jnp.abs(actor_actions) - 1) ** 2)
        info.update({'attraction': attraction, 'repulsion': repulsion, 'box': box,
                     'out_of_box': jnp.mean(jnp.abs(actor_actions) > 1),
                     'max_abs_action': jnp.max(jnp.abs(actor_actions)),
                     'force': jnp.sqrt(jnp.mean(jnp.sum((y_bar - x_bar) ** 2, -1)))})
        loss = attraction - self.config['rep_w'] * repulsion + self.config['rep_clip'] * box
        return loss, actor_actions, info

    def bc_loss(self, batch, grad_params, rng):
        """Behaviour-model pre-training: the debiased MMC step of the one-step behaviour model actor_bc alone (no critic, no
        policy; same partners / plans / lam as ag_prop = mmc). mse: to the batch's data actions; spread: std over 8
        noises per state of its clipped samples (same quantity as the tilted step's img_spread)."""
        noise_rng, rep_rng, sp_rng = jax.random.split(rng, 3)
        loss, out, info = self.debiased_loss(batch, grad_params, noise_rng, rep_rng, net='actor_bc')
        info['mse'] = jnp.mean((jnp.clip(out, -1, 1) - batch['actions']) ** 2)
        info['spread'] = self.action_spread(batch['observations'], sp_rng, net='actor_bc')
        return loss, {f'bc/{k}': v for k, v in info.items()}

    @jax.jit
    def bc_update(self, batch):
        """One pre-training step of actor_bc (every other module gets zero gradients, hence zero Adam updates)."""
        new_rng, rng = jax.random.split(self.rng)
        new_network, info = self.network.apply_loss_fn(loss_fn=lambda gp: self.bc_loss(batch, gp, rng))
        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def bc_eval(self, batch, rng):
        return self.bc_loss(batch, None, rng)[1]

    def actor_loss(self, batch, grad_params, rng):
        """Compute the MMQL actor loss."""
        batch_size, action_dim = batch['actions'].shape
        rng, noise_rng = jax.random.split(rng)

        teacher_info = {}
        q_obs, mse_ref, extra_loss = batch['observations'], batch['actions'], 0.0
        if self.config['ag']:
            # Tilted debiased step: ag_m atoms per state; Q term on all atoms.
            rng, ag_rng = jax.random.split(rng)
            bc_loss, extra_loss, actor_actions, q_obs, mm_info = self.ag_loss(batch, grad_params, ag_rng)
            mse_ref = jnp.repeat(batch['actions'], self.config['ag_m'], axis=0)
            ag_mu, ag_sd = mm_info.pop('_mu'), mm_info.pop('_sd')
            targets = None
        elif 'mm_noises' in batch and self.config['teacher'] == 1:
            # MM teacher: a one-step BC network regressed on the pool's frozen (noise, target) pairs (no Q term); the
            # actor distills it at fresh noise, as FQL distills its BC flow.
            t_pred = self.network.select('actor_bc')(batch['observations'], batch['mm_noises'], params=grad_params)
            teacher_loss = jnp.mean((t_pred - batch['mm_targets']) ** 2)
            noises = jax.random.normal(noise_rng, (batch_size, action_dim))
            actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)
            targets = self.network.select('actor_bc')(batch['observations'], noises)
            mm_info = {'pool_gain': jnp.mean((t_pred - batch['actions']) ** 2) - teacher_loss}
            teacher_info = {'teacher_loss': teacher_loss,
                            'teacher_spread': self.action_spread(batch['observations'], rng, net='actor_bc')}
        elif 'mm_noises' in batch:
            # Persistent pool (persistent couplings): noise atoms and their assigned targets are frozen within a round.
            noises = batch['mm_noises']
            actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)
            targets = batch['mm_targets']
            mm_info = {'pool_gain': jnp.mean((actor_actions - batch['actions']) ** 2) - jnp.mean(
                (actor_actions - targets) ** 2)}
            if self.config['teacher'] == 2:
                # Teacher used only as the minimize step's (Q-free) predictor; the actor still regresses onto the
                # matched dataset actions.
                t_pred = self.network.select('actor_bc')(batch['observations'], noises, params=grad_params)
                teacher_info = {'teacher_loss': jnp.mean((t_pred - targets) ** 2),
                                'teacher_spread': self.action_spread(batch['observations'], rng, net='actor_bc')}
        elif self.config['rep_m'] > 0:
            # Debiased Majorize step: fresh capacity-m plans, attraction to data actions minus repulsion from
            # independent policy samples at the same states (paper, eq. debiased).
            rng, rep_rng = jax.random.split(rng)
            bc_loss, actor_actions, mm_info = self.debiased_loss(batch, grad_params, noise_rng, rep_rng)
            targets = None
        else:
            noises = jax.random.normal(noise_rng, (batch_size, action_dim))
            actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)

            # Minimize step (assignment) then majorize regression onto the matched targets.
            targets, mm_info = self.mm_targets(batch['observations'], batch['actions'], actor_actions)
        if targets is not None:
            targets = jax.lax.stop_gradient(targets)
            bc_loss = jnp.mean((actor_actions - targets) ** 2)
            if 'mm_noises' in batch and self.config['rep_hyb'] > 0:
                # Hybrid: bank regression + rep_hyb x debiased term at fresh noise on the same states
                # (partners: own transition + m - 1 neighbour transitions); Q stays on the bank atoms.
                rng, rep_rng = jax.random.split(rng)
                rep_loss, _, rep_info = self.debiased_loss(batch, grad_params, noise_rng, rep_rng)
                mm_info.update({f'rep_{k}': v for k, v in rep_info.items()})
                mm_info['bank_loss'] = bc_loss
                bc_loss = bc_loss + self.config['rep_hyb'] * rep_loss

        # Q loss.
        actor_actions = jnp.clip(actor_actions, -1, 1)
        qs = self.network.select('critic')(q_obs, actions=actor_actions)
        q = jnp.mean(qs, axis=0)
        if self.config['ag']:  # achieved standardized advantage of the policy (AG's alignment, > 0 = better than pi_hat),
            # scored exactly like the candidates (same network and ensemble aggregation as in ag_loss).
            if self.config['ag_pess']:
                qd = self.network.select('target_critic')(q_obs, actions=actor_actions).min(0)
            elif self.config['critic_type'] == 'iql':
                qd = qs.min(0)
            else:
                qd = q
            mm_info['adv_policy'] = jnp.mean((jax.lax.stop_gradient(qd).reshape(-1, self.config['ag_m']) - ag_mu) / ag_sd)

        q_loss = -q.mean()
        if self.config['normalize_q_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
            q_loss = lam * q_loss

        actor_loss = self.config['alpha'] * bc_loss + self.config['q_coef'] * q_loss + extra_loss
        if teacher_info:
            actor_loss = actor_loss + teacher_info['teacher_loss']

        mse = jnp.mean((actor_actions - mse_ref) ** 2)
        info = {
            'actor_loss': actor_loss,
            'bc_loss': bc_loss,
            'q_loss': q_loss,
            'q': q.mean(),
            'mse': mse,
            'action_std_over_z': self.action_spread(batch['observations'], rng),
        }
        info.update({f'mm_{k}': v for k, v in mm_info.items()})
        info.update(teacher_info)
        return actor_loss, info

    def action_spread(self, observations, rng, n=8, net='actor_onestep_flow'):
        """Mean per-state std of T(s, .) over n noise draws (0 = noise ignored, i.e. collapsed policy)."""
        obs = observations[:32]
        reps = jnp.repeat(obs[None], n, axis=0).reshape(n * obs.shape[0], *obs.shape[1:])
        z = jax.random.normal(rng, (reps.shape[0], self.config['action_dim']))
        a = jnp.clip(self.network.select(net)(reps, z), -1, 1).reshape(n, obs.shape[0], -1)
        return jax.lax.stop_gradient(a.std(0).mean())

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'critic')
        if self.config['actor_ema'] > 0:  # Polyak-averaged copy of the one-step actor (evaluation only)
            r = self.config['actor_ema']
            new_network.params['modules_ema_actor'] = jax.tree_util.tree_map(
                lambda p, e: r * p + (1 - r) * e, new_network.params['modules_actor_onestep_flow'],
                self.network.params['modules_ema_actor'])

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions_ema(self, observations, seed=None, temperature=1.0):
        """Sample actions from the EMA copy of the one-step actor (actor_ema > 0)."""
        action_seed, _ = jax.random.split(seed)
        noises = jax.random.normal(
            action_seed, (*observations.shape[: -len(self.config['ob_dims'])], self.config['action_dim']))
        return jnp.clip(self.network.select('ema_actor')(observations, noises), -1, 1)

    @jax.jit
    def probe(self, obs, acts, z, eps):
        """Diagnostics on a FIXED probe set (states, data actions, policy noises z, BC-flow noises eps [B, K, da]):
        policy actions (online / EMA), critic values with the same scoring rule as the tilted-step candidates, and the
        tilted-step target weights over {data action, K imagined actions}. Compared across log steps in main.py."""
        cfg = self.config
        out = {'a_on': jnp.clip(self.network.select('actor_onestep_flow')(obs, z), -1, 1)}
        if cfg['actor_ema'] > 0:
            out['a_ema'] = jnp.clip(self.network.select('ema_actor')(obs, z), -1, 1)
        pess = bool(cfg['ag']) and bool(cfg['ag_pess'])
        crit = self.network.select('target_critic' if pess else 'critic')
        agg = (lambda q: q.min(0)) if (cfg['critic_type'] == 'iql' or pess) else (lambda q: q.mean(0))
        out['q_data'] = agg(crit(obs, actions=acts))
        out['q_pi'] = agg(crit(obs, actions=out['a_on']))
        if cfg['ag']:
            B, K, da = eps.shape
            img = self.ag_candidates(obs, eps.reshape(B * K, da), K)
            cand = jnp.concatenate([acts[:, None], img], 1)
            q_c = agg(crit(jnp.repeat(obs, K + 1, 0), actions=cand.reshape(B * (K + 1), da))).reshape(B, K + 1)
            mu = q_c.mean(1)
            sd = jnp.sqrt(q_c.var(1) + cfg['ag_delta'])
            out['w'] = jax.nn.softmax((q_c - mu[:, None]) / sd[:, None] / cfg['ag_beta'], 1)
            out['top'] = jnp.argmax(q_c, 1)
            out['adv_pi'] = (out['q_pi'] - mu) / sd
            out['d_top'] = jnp.linalg.norm(out['a_on'] - cand[jnp.arange(B), out['top']], axis=-1)
        return out

    @jax.jit
    def sample_actions(
        self,
        observations,
        seed=None,
        temperature=1.0,
    ):
        """Sample actions from the one-step policy (one network call)."""
        action_seed, noise_seed = jax.random.split(seed)
        noises = jax.random.normal(
            action_seed,
            (
                *observations.shape[: -len(self.config['ob_dims'])],
                self.config['action_dim'],
            ),
        )
        actions = self.network.select('actor_onestep_flow')(observations, noises)
        actions = jnp.clip(actions, -1, 1)
        return actions

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent."""
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]

        encoders = dict()
        if config['encoder'] is not None:
            encoder_module = encoder_modules[config['encoder']]
            encoders['critic'] = encoder_module()
            encoders['actor_onestep_flow'] = encoder_module()

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
            encoder=encoders.get('critic'),
        )
        actor_onestep_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
            encoder=encoders.get('actor_onestep_flow'),
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, ex_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, ex_actions)),
            actor_onestep_flow=(actor_onestep_flow_def, (ex_observations, ex_actions)),
        )
        if config['critic_type'] == 'iql':
            network_info['value'] = (Value(hidden_dims=config['value_hidden_dims'], layer_norm=config['layer_norm'],
                                           num_ensembles=1, encoder=encoders.get('critic')), (ex_observations,))
        if config['ag'] and config['ag_prop'] == 'flow':
            # Behaviour-cloning flow pi_hat (FQL's actor_bc_flow): source of the imagined candidate actions.
            network_info['actor_bc_flow'] = (copy.deepcopy(actor_onestep_flow_def),
                                             (ex_observations, ex_actions, ex_actions[..., :1]))
        if config['actor_ema'] > 0:
            network_info['ema_actor'] = (copy.deepcopy(actor_onestep_flow_def), (ex_observations, ex_actions))
        if config['teacher'] or (config['ag'] and config['ag_prop'] in ('mmc', 'pre')):
            # MM teacher T_b(s, z): same architecture as the one-step actor, trained by pure MM-BC on the pool
            # (teacher) or by the debiased MMC step (tilted-step proposal, ag_prop = mmc; pre-trained and frozen: pre).
            network_info['actor_bc'] = (copy.deepcopy(actor_onestep_flow_def), (ex_observations, ex_actions))
        if config['ag'] and config['ag_center']:
            # Re-centred proposal: conditional-mean regressor mu(s) = bc_mean(s, 0) (same architecture, MSE on exact pairs).
            network_info['bc_mean'] = (copy.deepcopy(actor_onestep_flow_def), (ex_observations, ex_actions))
        if encoders.get('critic') is not None:
            # Frozen-in-the-assignment state embedding e(s) for pixel observations.
            network_info['critic_encoder'] = (encoders.get('critic'), (ex_observations,))
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        assert config['lr_sched'] in ('const', 'cos'), config['lr_sched']
        lr = (optax.cosine_decay_schedule(config['lr'], int(config['lr_steps']), alpha=config['lr_final'])
              if config['lr_sched'] == 'cos' else config['lr'])
        network_tx = optax.adam(learning_rate=lr)
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_critic'] = params['modules_critic']
        if config['actor_ema'] > 0:
            params['modules_ema_actor'] = params['modules_actor_onestep_flow']
        if config['ag'] and config['ag_prop'] == 'pre':
            # Frozen pre-trained behaviour model: nothing in the loss differentiates it (ag_proposal stops the gradient
            # and uses the stored params), so its Adam updates are exactly zero.
            with open(os.path.expanduser(config['ag_prop_ckpt']), 'rb') as f:
                loaded = pickle.load(f)
            assert jax.tree_util.tree_structure(loaded) == jax.tree_util.tree_structure(params['modules_actor_bc']) \
                and all(a.shape == b.shape for a, b in zip(jax.tree_util.tree_leaves(loaded),
                                                           jax.tree_util.tree_leaves(params['modules_actor_bc']))), \
                'ag_prop_ckpt: architecture mismatch (actor_hidden_dims / actor_layer_norm)'
            params['modules_actor_bc'] = jax.tree_util.tree_map(jnp.asarray, loaded)

        if config['rep_m'] > 0 and not config['ag']:
            assert config['batch_size'] % config['rep_block'] == 0 and (not config['pool'] or config['rep_hyb'] > 0), \
                'rep_m: fresh blocks only (or the bank hybrid, rep_hyb > 0)'
        assert config['critic_type'] in ('fql', 'iql'), config['critic_type']
        if config['ag']:
            assert (config['rep_m'] == 0) == (config['ag_prop'] != 'mmc'), 'ag: rep_m > 1 only for the mmc proposal'
            assert config['ag_prop'] != 'mmc' or (config['rep_m'] > 1 and config['batch_size'] % config['rep_block'] == 0)
            assert not config['pool'] and config['encoder'] is None and not config['teacher'] \
                and 1 < config['ag_m'] <= 5, 'ag: fresh batches, state observations, 2 <= ag_m <= 5'
            assert config['ag_prop'] in ('flow', 'self', 'ema', 'mmc', 'pre') and (config['ag_prop'] != 'ema' or config['actor_ema'] > 0), \
                'ag_prop: flow | self | ema (needs actor_ema > 0) | mmc | pre (needs ag_prop_ckpt)'
            assert (config['ag_prop'] == 'pre') == bool(config['ag_prop_ckpt']), 'ag_prop_ckpt only (and always) with pre'
            assert not config['ag_center'] or (config['ag_prop'] == 'pre' and config['ag_k'] > 1), 'ag_center: pre, K > 1'
        if config['rep_hyb'] > 0:
            assert config['pool'] and config['rep_m'] > 0 and not config['teacher'], 'rep_hyb: bank + debiased term'
        assert config['horizon_length'] == 1 or (not config['pool'] and config['encoder'] is None), \
            'horizon_length > 1 (action chunks): fresh batches, state observations'
        if config['pool_knn'] > 0:
            assert config['pool'] and config['pool_k'] > 1 and config['pool_block'] % config['pool_k'] == 0 \
                and config['pool_knn'] >= config['pool_k'] - 1 and config['pool_part'] == 'random', 'pool_knn'
        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='mmql',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (will be set automatically).
            lr=3e-4,  # Learning rate.
            lr_sched='const',  # 'const' or 'cos': cosine decay of the shared Adam lr to lr * lr_final over lr_steps.
            lr_steps=1000000,
            lr_final=0.0,
            actor_ema=0.0,  # Polyak rate of an EMA copy of the one-step actor (0 = off); evaluated next to the online one.
            batch_size=256,  # Batch size (= assignment size B).
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            actor_layer_norm=False,  # Whether to use layer normalization for the actor.
            discount=0.99,  # Discount factor.
            # Setting C: action-chunk length H (1 = single actions). H > 1: actions are open-loop chunks of H dataset
            # actions flattened to H * da (main.py samples them, evaluation.py executes them), critic target r_H + gamma^H Q.
            horizon_length=1,
            tau=0.005,  # Target network update rate.
            q_agg='mean',  # Aggregation method for target Q values.
            alpha=10.0,  # BC coefficient on the MM regression (same role and scale as FQL's distillation alpha).
            q_coef=1.0,  # Weight of the DPG term -Q(s, T(s, z)) (0 = no policy-gradient term).
            normalize_q_loss=False,  # Whether to normalize the Q loss.
            # MM minimize step.
            assign='hungarian',  # identity (exact projection = TD3+BC) | hungarian (relaxed, hard) | sinkhorn (soft).
            lam=0.01,  # State-leakage price lambda (see lam_scale).
            lam_scale='nn',  # nn: state cost in units of the mean in-batch nearest-neighbour distance | raw.
            kappa=1.0,  # Hard/soft blend: y = (1 - kappa) a_drift + kappa a_sigma.
            q_drift=0.0,  # Drift predictions by q_drift * normalized grad_a Q before matching.
            eta=0.0,  # Weight of -Qn(s_i, a_j) inside the assignment cost.
            sinkhorn_eps=0.05,  # Entropic regularization for assign=sinkhorn.
            # Persistent pool (persistent couplings); pool=0 -> fresh-batch assignment every step.
            pool=0,  # 1 = persistent conditional pool (utils/mm_pool.py).
            pool_k=1,  # Noise atoms per dataset transition (bank size K N).
            pool_block=512,  # Chunk size of the exact block assignments.
            # m-fold bank with neighbour targets: the K = pool_k atoms of a state are matched to its own transition
            # and K - 1 transitions of its pool_knn nearest other-episode states (mm_pool.knn_blocks); 0 = off.
            pool_knn=0,
            pool_refine=1000,  # Refinement cadence R (steps per round).
            pool_nn='block',  # block: per-block NN scale | global: dataset NN scale estimated once (mm_pool).
            awr_beta=0.0,  # Pool only: tilt each block's targets by exp(A / (beta std A)); 0 = off.
            adv_cost=0.0,  # Pool only. Weight of -A~(s_i, a_j) in the block cost (Q standardized per source state).
            cost_cat=0,  # Pool only. 1: forbid borrowing across a different discrete state (binary obs coordinates).
            cost_sw=0,  # Pool only. 1: action-relevant state metric (ridge-weighted dims) instead of uniform.
            cost_z=0.0,  # Pool only. Weight of the noise-action term |z_i - std(a_j)|^2 (block-mean normalized).
            # Debiased Majorize step (fresh plans + repulsion, pool=0): rep_m > 0 turns it on.
            rep_m=0,  # Partners per atom m (capacity-m exact plans); the batch is completed by B (m - 1) fresh transitions.
            rep_block=64,  # Atoms per assignment block (each block is matched to rep_block * rep_m partners).
            rep_w=1.0,  # Weight of the repulsion (0 = attraction only with the same plans, ablation).
            rep_knn=0,  # Extra partners: 0 = random transitions | k = among each atom's k nearest other-episode states.
            rep_match=1,  # 0: no plans, each atom keeps its own m candidates (local-average anchor ablation).
            rep_hyb=0.0,  # Hybrid (pool=1, rep_m > 0): bank regression + rep_hyb x debiased term (fresh noise, same states).
            rep_clip=0,  # 1: repulsion samples = executed (clipped) actions + penalty |relu(|x| - 1)|^2 on raw outputs.
            # The debiased force on an atom, 2(x̄' - ȳ), does not depend on the atom's own output, so raw outputs
            # outside the action box are never pulled back and unclipped outlier repulsion samples inject unbounded
            # forces (observed: repulsion 3e4, grad norm 1e5 at 750k steps on cube). Zero for outputs in the box (Prop. (i) kept).
            # Tilted debiased step (after Advantage Guidance): ag = 1 turns it on (pool = 0, rep_m = 0);
            # uses rep_w / rep_clip for the repulsion and the box penalty.
            critic_type='fql',  # fql: TD on the policy's next action (FQL) | iql: in-sample IQL (expectile V), as in AG.
            expectile=0.9,  # IQL expectile (AG uses 0.9 on OGBench).
            ag=0,
            ag_k=7,  # Imagined actions per state from the BC flow (candidates = data action + ag_k).
            ag_m=4,  # Atoms and SIR targets per state (exact per-state plans by permutation enumeration).
            ag_beta=0.3,  # Temperature on the per-state standardized advantage (inf = BC, 0 = best of ag_k + 1).
            ag_pess=0,  # 1: candidate scores from the target critic, min over the ensemble.
            ag_delta=1e-4,  # Variance floor of the per-state standardization.
            # Source of the ag_k imagined candidates: flow = BC flow pi_hat (teacher, trained alongside) | self = the
            # one-step policy's own samples (teacher-free) | ema = its EMA copy (teacher-free, slow proposal) |
            # mmc = one-step behaviour model trained by the debiased MMC step (flow-free; partners from rep_m / rep_knn /
            # rep_block / lam) | pre = that model pre-trained once per dataset and frozen.
            ag_prop='flow',
            ag_prop_ckpt='',  # ag_prop = pre: pickled actor_bc params written by main.py --bc_pretrain=1.
            # Proposal temperature: candidates = proposal(s, c z), z ~ N(0, I). c < 1 tightens the proposal around
            # its mode (scene: the frozen MMC model's position spread is 35% wider than the BC flow's; c = 0.8 matches it).
            ag_prop_noise=1.0,
            # 1 = re-centre the proposal's K candidates on a jointly trained conditional-mean regressor
            # bc_mean(s) (MSE on the batch's exact (s, a) pairs); T_b keeps the shape. 0 = unchanged.
            ag_center=0,
            ag_anchor=0.0,  # > 0: fixed target share of the data action (the tilt reallocates the rest among the proposals).
            flow_steps=10,  # Euler steps of the BC flow sampler.
            pool_part='random',  # random: random blocks | rptree: random-projection-tree blocks of nearby states.
            teacher=0,  # Pool only. 1: MM-BC teacher T_b on the pool, the actor distills it + Q (FQL structure);
            # 2: T_b only drives the minimize step, the actor regresses onto the matched dataset actions + Q.
            encoder=ml_collections.config_dict.placeholder(str),  # Visual encoder name (None, 'impala_small', etc.).
        )
    )
    return config
