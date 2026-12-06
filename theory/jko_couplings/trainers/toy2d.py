"""2-D trainers for the three experiment families.

Every trainer follows the same EM/JKO loop -- predict destinations, re-pair them with
the real batch (E-step), regress the matched pairs (M-step) -- and differs only in the
E-step. They return ``(model, history)`` where ``history`` is ``{"step": [...], "ed": [...]}``.
"""
from __future__ import annotations

import copy
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from ..config import DEFAULT_CFG, Cfg, DEVICE, set_seed
from ..metrics import energy_distance, w2_exact
from ..models.toy2d import DirectMap, VelocityNet, integrate
from ..operators import hungarian_perm, project, sinkhorn_barycentric

TargetFn = Callable[[int], torch.Tensor]


def _pair_cost(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """0.5 * ||a_i - b_i||^2 averaged over the batch (matches operators.cost_matrix)."""
    return 0.5 * (a - b).pow(2).sum(-1).mean()


# --------------------------------------------------------------------------------------
# Remark 3.11 (Choice of potential): the reference field V_ref = -grad_x (dPsi/dnu) that
# Drifting uses is fixed by which soft marginal penalty Psi(nu) is chosen. train_wflow's
# original ("w2") implementation realizes the quadratic penalty Psi_eps = W2^2(., p1)/(2eps)
# via an entropic-OT (Sinkhorn) barycentric map. The two helpers below realize the other
# two potentials the remark names explicitly: a squared-MMD kernel mean-shift field, and
# the KL score-difference field (estimated via a Gaussian-KDE gradient, since no explicit
# density is available in this batch-of-samples setting).
# --------------------------------------------------------------------------------------
def _median_bandwidth(a: torch.Tensor, b: torch.Tensor, min_bw: float = 0.05) -> torch.Tensor:
    """Median-heuristic RBF bandwidth from the pairwise distances between two batches."""
    return torch.cdist(a, b).median().clamp_min(min_bw)


def _kernel_mean_grad(x: torch.Tensor, samples: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """grad_x of the RBF kernel mean embedding (1/M) sum_j kappa(x, samples_j)."""
    diff = x[:, None, :] - samples[None, :, :]                 # [B, M, D]
    sqd = (diff ** 2).sum(-1)                                   # [B, M]
    k = torch.exp(-sqd / (2 * sigma ** 2))                      # [B, M]
    grad = -(diff * k[..., None]) / (sigma ** 2)                # [B, M, D]
    return grad.mean(dim=1)                                     # [B, D]


def _kde_score(x: torch.Tensor, samples: torch.Tensor, bandwidth: torch.Tensor) -> torch.Tensor:
    """grad_x log p_hat(x) for a Gaussian-KDE p_hat built from `samples`, via the standard
    Nadaraya-Watson identity grad_x log p_hat(x) = (E_w[samples] - x) / bandwidth^2, with
    softmax-normalized kernel weights w_j prop to kappa(x, samples_j) (numerically stable:
    avoids ever dividing by a raw, possibly-tiny kernel-weight sum)."""
    diff = x[:, None, :] - samples[None, :, :]                  # [B, M, D]
    sqd = (diff ** 2).sum(-1)                                    # [B, M]
    w = torch.softmax(-sqd / (2 * bandwidth ** 2), dim=1)        # [B, M]
    mean_s = w @ samples                                         # [B, D]
    return (mean_s - x) / (bandwidth ** 2)


def _reference_velocity(potential: str, x: torch.Tensor, x2: torch.Tensor, y: torch.Tensor,
                        eps: float, sink_iters: int, bandwidth_min: float) -> torch.Tensor:
    """V_ref(x) for the chosen potential Psi (Remark 3.11): `x` is the current model batch
    (grad-carrying), `x2` an independent, detached second model batch standing in for the
    frozen empirical measure nu, `y` the real batch standing in for p1."""
    if potential == "w2":
        Txy = sinkhorn_barycentric(x, y, eps, sink_iters)
        Txx = sinkhorn_barycentric(x, x2, eps, sink_iters)
        return Txy - Txx
    if potential == "mmd":
        sigma_xy = _median_bandwidth(x, y, bandwidth_min)
        sigma_xx = _median_bandwidth(x, x2, bandwidth_min)
        return 2 * (_kernel_mean_grad(x, y, sigma_xy) - _kernel_mean_grad(x, x2, sigma_xx))
    if potential == "kl":
        h_y = _median_bandwidth(x, y, bandwidth_min)
        h_x2 = _median_bandwidth(x, x2, bandwidth_min)
        return _kde_score(x, y, h_y) - _kde_score(x, x2, h_x2)
    raise ValueError(f"unknown potential {potential!r}; expected one of 'w2', 'mmd', 'kl'")


# --------------------------------------------------------------------------------------
# Experiment A: Self-Coupling (hard/soft projection every step) vs W-Flow (drift)
# --------------------------------------------------------------------------------------
def train_self_coupling(target_fn: TargetFn, mode: str = "greedy", steps: Optional[int] = None,
                        batch: Optional[int] = None, in_dim: int = 2, eps: float = 0.05,
                        model: torch.nn.Module = None,
                        distance = energy_distance,
                        anneal_eps: bool = True, eval_every: Optional[int] = None, seed: int = 42,
                        lr: float = 1e-3, cfg: Cfg = DEFAULT_CFG, device=DEVICE,
                        inner_steps: int = 1, track_gap: bool = False, track_w2: bool = False,
                        track_eps: bool = False, eps_probe_steps: int = 50,
                        progress: bool = True):
    """Self-Coupling / MM-projection trainer.

    ``inner_steps`` (J) is the warm-start / inner regression budget: the number of SGD
    updates run against the SAME frozen E-step target before the coupling is
    re-estimated. ``inner_steps=1`` (default) is the original per-step-rematch
    behaviour; ``inner_steps>1`` is the discrete analogue of the damped scheme (P_tau)
    of Remark 3.10 / Proposition 5.9 -- larger J lets the fit progress further toward
    the projection target before the next E-step, raising the effective damping
    coefficient alpha.

    ``track_gap`` logs the stationarity gap gamma_k (Definition 5.4) at each eval:
    gamma_k = <c_thetak, pi_k> - min_pi <c_thetak, pi>, i.e. the just-updated network's
    loss under pi_k (the SAME E-step target it was just fit to) minus the Hungarian-
    optimal loss for that SAME network on the SAME (z, x1) batch. Both terms MUST share
    one batch: pi_k's target is one specific permutation of that batch's x1, and Hungarian
    is by construction the argmin over every permutation of that same batch's cost matrix,
    so gamma_k >= 0 is an exact, per-batch inequality (not merely a population-level one)
    -- evaluating the two terms on independent batches breaks this guarantee and can
    produce spurious negative values from ordinary Monte Carlo noise.

    ``track_w2`` logs the exact W2 distance between the model's output marginal and the
    target on a held-out batch (Lemma 3.13's ``dist_D(pi_S, Pi(p0,p1)) = W2(nu, p1)``),
    i.e. the marginal-admissibility residual used to compare the red/orange/green rows
    of Table 1.

    ``track_eps`` logs the majorize-step error eps_k of Eq. (45): the achieved-minus-
    attainable regression loss against pi_k, C(pi_k, theta_k) - min_theta C(pi_k, theta).
    The attainable term has no closed form (nonconvex network), so it is approximated
    per the paper's own prescription ("estimable by continued training") by probing a
    throwaway deep-copy of the model with ``eps_probe_steps`` EXTRA SGD updates against
    the SAME frozen (z, target) pair this outer step already fit against -- this never
    touches the real training trajectory. Unlike gamma_k (Definition 5.4), eps_k
    genuinely depends on the inner-step budget J: more inner updates close more of the
    achieved/attainable gap before the E-step target moves again.
    """
    steps = steps or cfg.d2_steps
    batch = batch or cfg.d2_batch
    eval_every = eval_every or max(1, steps // 30)
    set_seed(seed)
    if model is None:
        model = DirectMap(in_dim=in_dim).to(device)
    else:
        model = model.to(device)
        model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"step": [], "ed": []}
    if track_gap:
        hist["gap"] = []
    if track_w2:
        hist["w2"] = []
    if track_eps:
        hist["eps"] = []
    pbar = tqdm(range(1, steps + 1), disable=not progress)
    for step in pbar:
        z = torch.randn(batch, in_dim, device=device)
        x1 = target_fn(batch).to(device)
        cur_eps = max(0.002, eps * (1 - step / steps)) if anneal_eps else eps
        # E-step: project model belief onto the real batch (target in Pi(p0, p1))
        with torch.no_grad():
            xhat = model(z)
            target, _ = project(xhat, x1, mode=mode, eps=cur_eps, sinkhorn_iters=cfg.sinkhorn_iters)
        # M-step: J warm-started SGD updates against the frozen target (Remark 3.10 / Prop 5.9)
        for _ in range(inner_steps):
            opt.zero_grad()
            loss = F.mse_loss(model(z), target)
            loss.backward()
            opt.step()
        if step % eval_every == 0 or step == 1:
            with torch.no_grad():
                gen = model(torch.randn(cfg.d2_eval_n, in_dim, device=device))
                real = target_fn(cfg.d2_eval_n).to(device)
                ener = energy_distance(gen, real)
                hist["step"].append(step)
                hist["ed"].append(ener)
                if track_gap:
                    # Same (z, x1) batch for both terms -- see the track_gap docstring:
                    # target is one specific permutation of x1, Hungarian is the argmin
                    # over ALL permutations of this SAME cost matrix, so the difference is
                    # guaranteed >= 0 exactly (no independent-batch noise can make it dip
                    # negative).
                    xhat_post = model(z)                                      # theta_k (just-updated)
                    cost_current = _pair_cost(xhat_post, target)               # <c_theta_k, pi_k>
                    p_star = hungarian_perm(xhat_post, x1)
                    cost_hungarian = _pair_cost(xhat_post, x1[p_star])         # min_pi <c_theta_k, pi>
                    hist["gap"].append((cost_current - cost_hungarian).item())
                if track_w2:
                    n_w2 = min(1024, cfg.d2_eval_n)
                    hist["w2"].append(w2_exact(gen[:n_w2], real[:n_w2]))
            if track_eps:
                # Probe a throwaway clone with extra SGD steps against the SAME frozen
                # (z, target) this outer step's M-step already fit against, to
                # approximate the attainable minimum -- see the track_eps docstring.
                # Needs grad, so this runs outside the eval block's no_grad context; the
                # real `model`/`opt` are untouched.
                loss_achieved = F.mse_loss(model(z), target).item()
                probe = copy.deepcopy(model)
                probe_opt = torch.optim.Adam(probe.parameters(), lr=lr)
                for _ in range(eps_probe_steps):
                    probe_opt.zero_grad()
                    F.mse_loss(probe(z), target).backward()
                    probe_opt.step()
                with torch.no_grad():
                    loss_attainable = F.mse_loss(probe(z), target).item()
                hist["eps"].append(max(0.0, loss_achieved - loss_attainable))
        if progress:
            pbar.set_postfix(loss=f"{loss:.4f}", energy=f"{ener:.4f}")
    return model, hist


def train_wflow(target_fn: TargetFn, eta: float = 1.0, eps: float = 0.05, steps: Optional[int] = None,
                batch: Optional[int] = None, in_dim: int = 2, two_batch: bool = True, distance=energy_distance,
                model: torch.nn.Module = None,
                eval_every: Optional[int] = None, seed: int = 42, lr: float = 1e-3,
                sink_iters: Optional[int] = None, cfg: Cfg = DEFAULT_CFG, device=DEVICE,
                track_w2: bool = False, progress: bool = True, ema_decay: Optional[float] = 0.999,
                potential: str = "w2", bandwidth_min: float = 0.05):
    """One-step W-Flow: attractive minus repulsive self-transport, target ``sg(x + eta V)``.

    ``eta=1.0`` (undamped velocity step) is the default in every reference W-Flow
    configuration -- ablation, B/2, L/2, XL/2, and the FFHQ experiment all use eta=1.0
    (see DRIFTING_IMPLEMENTATION_MEMO.md); damping there comes only from the regression
    dynamics, never from scaling the velocity field itself. Pass a smaller ``eta`` only
    as a deliberate ablation of that choice.

    ``potential in {'w2', 'mmd', 'kl'}`` selects which soft marginal penalty Psi(nu) fixes
    the reference field V_ref = -grad_x(dPsi/dnu) (Remark 3.11, "Choice of potential"):

    * ``'w2'`` (default) -- the quadratic penalty Psi_eps = W2^2(., p1) / (2 eps): the
      ORIGINAL implementation, unchanged, an entropic-OT (Sinkhorn) barycentric map V =
      T(x->y) - T(x->x2) (attractive minus repulsive self-transport).
    * ``'mmd'`` -- a squared-MMD penalty: the kernel mean-shift field V_ref =
      -grad_x[mu_nu(x) - mu_p1(x)] with an RBF kernel (median-heuristic bandwidth).
    * ``'kl'`` -- the KL divergence: the score-difference field V_ref =
      grad_x log p1(x) - grad_x log nu(x), both scores estimated via a Gaussian-KDE
      gradient (Nadaraya-Watson identity) since no explicit density is available here.

    Both new potentials always use an independent second model batch to stand in for nu
    (the ``two_batch=True`` construction below); ``two_batch`` itself only governs the
    ``'w2'`` potential's masked-vs-independent-batch choice, unchanged from before.

    ``two_batch=True`` (default) draws an independent second batch for the self-
    transport term, matching the reference's validated best configuration (their
    Table 2c: two-batch FID 7.08 vs. masked-single-batch 7.45 vs. naive-single-batch
    17.57). ``two_batch=False`` now applies a real diagonal mask (forbidding self-
    matches in the Sinkhorn plan) rather than a same-batch perturbation -- this
    reproduces the reference's "masked" ablation variant, which the paper's Appendix A.2
    proves carries an O(1/B) bias relative to the two-batch estimator; kept only for
    comparison/ablation, not recommended as a default. Only applies to ``potential='w2'``.

    ``track_w2`` logs the exact W2 distance between the model output marginal and the
    target (same convention as ``train_self_coupling``'s ``track_w2``), for the
    marginal-admissibility comparison against the hard MM projection (Table 1's
    "Drifting" vs. "MM-Couplings" rows: soft asymptotic correction vs. exact per-step
    enforcement).

    ``ema_decay`` (default 0.999, matching the reference's value everywhere it's used)
    maintains a Polyak-averaged copy of the weights and uses it for every evaluation
    (periodic ``hist`` logging and the final returned model) -- the reference
    implementation *never* evaluates the raw model, only the EMA copy
    (``inference_ours.py`` loads ``ema_model`` by default). This matters more than it
    might look: at the reference's undamped ``eta=1.0``, the raw model chases a fresh,
    noisy per-batch velocity target every step and its own snapshots are visibly
    jittery (confirmed by a standalone diagnostic comparing raw vs. EMA evaluation on
    checkerboard -- EMA resolves a streaky/radial artifact that lr/grad-clip changes
    alone do not). Pass ``ema_decay=None`` to disable and evaluate the raw model.
    """
    steps = steps or cfg.d2_steps
    batch = batch or cfg.d2_batch
    eval_every = eval_every or max(1, steps // 30)
    sink_iters = sink_iters or cfg.sinkhorn_iters
    set_seed(seed)
    if model is None:
        model = DirectMap(in_dim=in_dim).to(device)
    else:
        model = model.to(device)
        model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ema_model = None
    if ema_decay is not None:
        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)
    hist = {"step": [], "ed": []}
    if track_w2:
        hist["w2"] = []
    pbar = tqdm(range(1, steps + 1), disable=not progress)
    for step in pbar:
        z = torch.randn(batch, in_dim, device=device)
        y = target_fn(batch).to(device)                     # real data
        x = model(z)                                        # current generated (keeps grad)
        with torch.no_grad():
            if potential == "w2" and not two_batch:
                Txy = sinkhorn_barycentric(x, y, eps, sink_iters)           # attractive
                diag_mask = torch.eye(batch, dtype=torch.bool, device=device)
                Txx = sinkhorn_barycentric(x, x.detach(), eps, sink_iters, class_mask=diag_mask)
                V = Txy - Txx                                               # Wasserstein velocity
            else:
                x2 = model(torch.randn(batch, in_dim, device=device)).detach()  # 2nd batch, stands in for nu
                V = _reference_velocity(potential, x, x2, y, eps, sink_iters, bandwidth_min)
            x_target = (x + eta * V).detach()                              # sg(x + eta V)
        opt.zero_grad()
        loss = F.mse_loss(x, x_target)
        loss.backward()
        opt.step()
        if ema_model is not None:
            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.mul_(ema_decay).add_(p, alpha=1.0 - ema_decay)
        eval_model = ema_model if ema_model is not None else model
        if step % eval_every == 0 or step == 1:
            with torch.no_grad():
                gen = eval_model(torch.randn(cfg.d2_eval_n, in_dim, device=device))
                real = target_fn(cfg.d2_eval_n).to(device)
                ener = energy_distance(gen, real)
                hist["step"].append(step)
                hist["ed"].append(ener)
                if track_w2:
                    n_w2 = min(1024, cfg.d2_eval_n)
                    hist["w2"].append(w2_exact(gen[:n_w2], real[:n_w2]))
        if progress:
            pbar.set_postfix(loss=f"{loss:.4f}", energy=f"{ener:.4f}")
    return eval_model, hist


# --------------------------------------------------------------------------------------
# Experiment B: flow matching with a JKO E-step
# --------------------------------------------------------------------------------------
def fm_belief(model: VelocityNet, x0: torch.Tensor, belief: str, ode_steps: int) -> torch.Tensor:
    """Model-aware belief about where ``x0`` lands, used to build the coupling."""
    if belief == "linear":                                  # x0 + v(0, x0): one network call
        t0 = torch.zeros(x0.shape[0], device=x0.device)
        return x0 + model(t0, x0)
    if belief == "integrated":                              # psi(x0, 1): full (cheap) ODE map
        return integrate(model, x0, n_steps=ode_steps, method="euler")
    return x0                                               # unused for independent/static_ot


def train_fm(target_fn: TargetFn, belief: str = "integrated", assign: str = "greedy",
             steps: Optional[int] = None, batch: Optional[int] = None, eps: float = 0.05,
             eval_every: Optional[int] = None, seed: int = 42, lr: float = 1e-3,
             ode_steps: Optional[int] = None, cfg: Cfg = DEFAULT_CFG, device=DEVICE):
    """Flow matching whose interpolant is regressed on a model-aware coupling.

    ``belief in {'none','linear','integrated'}``;
    ``assign in {'independent','static_ot','greedy','sinkhorn', ...}``.
    """
    steps = steps or cfg.fm_steps
    batch = batch or cfg.fm_batch
    eval_every = eval_every or max(1, steps // 30)
    ode_steps = ode_steps or cfg.fm_estep_ode_steps
    set_seed(seed)
    model = VelocityNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"step": [], "ed": []}
    for step in tqdm(range(1, steps + 1)):
        x0 = torch.randn(batch, 2, device=device)
        x1 = target_fn(batch).to(device)
        # E-step: build the coupling (which real x1 pairs with each x0)
        with torch.no_grad():
            if assign == "independent":
                x1_paired = x1                                          # vanilla CFM
            elif assign == "static_ot":
                _, p = project(x0, x1, mode="greedy")                   # OT-CFM: match on INPUT geometry
                x1_paired = x1[p]
            else:
                xhat = fm_belief(model, x0, belief, ode_steps)          # gradient-aware belief
                tgt, p = project(xhat, x1, mode=assign, eps=eps, sinkhorn_iters=cfg.sinkhorn_iters)
                x1_paired = tgt if p is None else x1[p]                 # soft target or hard real
        # M-step: standard CFM regression on the matched straight line
        t = torch.rand(batch, device=device)
        xt = (1 - t)[:, None] * x0 + t[:, None] * x1_paired
        opt.zero_grad()
        loss = F.mse_loss(model(t, xt), x1_paired - x0)
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == 1:
            with torch.no_grad():
                gen = integrate(model, torch.randn(cfg.d2_eval_n, 2, device=device), n_steps=50)
                real = target_fn(cfg.d2_eval_n).to(device)
                ener = energy_distance(gen, real)
                hist["step"].append(step)
                hist["ed"].append(ener)
    return model, hist


# --------------------------------------------------------------------------------------
# Experiment C: two ported projection ideas (self-transport debiasing, EMA assignment)
# --------------------------------------------------------------------------------------
def train_self_coupling_variants(target_fn: TargetFn, variant: str = "sinkhorn", eps: float = 0.05,
                                 beta: float = 0.9, steps: Optional[int] = None,
                                 batch: Optional[int] = None, in_dim: int = 2,
                                 eval_every: Optional[int] = None, seed: int = 42, lr: float = 1e-3,
                                 cfg: Cfg = DEFAULT_CFG, device=DEVICE):
    """``variant in {'sinkhorn', 'debiased', 'ema_greedy'}``.

    - ``debiased``: subtract W-Flow self-transport blur from the soft target.
    - ``ema_greedy``: hard greedy match blended with its running average.
    """
    steps = steps or cfg.d2_steps
    batch = batch or cfg.d2_batch
    eval_every = eval_every or max(1, steps // 30)
    set_seed(seed)
    model = DirectMap(in_dim=in_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"step": [], "ed": []}
    ema_tgt = None
    for step in range(1, steps + 1):
        z = torch.randn(batch, in_dim, device=device)
        x1 = target_fn(batch).to(device)
        with torch.no_grad():
            xhat = model(z)
            if variant == "sinkhorn":
                target = sinkhorn_barycentric(xhat, x1, eps, cfg.sinkhorn_iters)
            elif variant == "debiased":
                x2 = model(torch.randn(batch, in_dim, device=device))
                Txp = sinkhorn_barycentric(xhat, x1, eps, cfg.sinkhorn_iters)
                Txq = sinkhorn_barycentric(xhat, x2, eps, cfg.sinkhorn_iters)
                target = Txp - (Txq - xhat)                             # de-blur soft assignment
            elif variant == "ema_greedy":
                tgt_now, _ = project(xhat, x1, mode="greedy")
                if ema_tgt is None or ema_tgt.shape != tgt_now.shape:
                    ema_tgt = tgt_now.clone()
                else:
                    ema_tgt = beta * ema_tgt + (1 - beta) * tgt_now
                target = ema_tgt
            else:
                raise ValueError(variant)
        opt.zero_grad()
        loss = F.mse_loss(model(z), target)
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == 1:
            with torch.no_grad():
                gen = model(torch.randn(cfg.d2_eval_n, in_dim, device=device))
                real = target_fn(cfg.d2_eval_n).to(device)
                hist["step"].append(step)
                hist["ed"].append(energy_distance(gen, real))
    return model, hist


# --------------------------------------------------------------------------------------
# Experiment D: multi-round rectification, with/without marginal correction (Algorithm 2)
# --------------------------------------------------------------------------------------
def train_reflow_corrected(target_fn: TargetFn, rounds: int = 4, steps_per_round: Optional[int] = None,
                           correction: bool = True, correction_mode: str = "hungarian",
                           batch: Optional[int] = None, ode_steps_estep: int = 20, ode_steps_eval: int = 50,
                           eval_every: Optional[int] = None, eval_n: Optional[int] = None,
                           seed: int = 42, lr: float = 1e-3, cfg: Cfg = DEFAULT_CFG, device=DEVICE,
                           progress: bool = True):
    """Multi-round rectification of a flow map (Table 1's "Rectified Flow matching" row;
    Section 6.2; Algorithm 2).

    Round 0 fits a vanilla flow-matching velocity field against real data (independent
    pairing). Each subsequent round straightens the map: draw fresh ``z``, integrate the
    PREVIOUS round's ODE to get its own prediction ``x1_pred = ODE(z)``, then regress a
    fresh velocity field onto the straight interpolant between ``z`` and the round's
    pairing target.

    ``correction=False`` reproduces plain ReFlow: the pairing target is ``x1_pred``
    itself, so the new map is only ever asked to reproduce the PREVIOUS map's own output
    distribution -- nothing re-anchors it to the real marginal ``p1``, so any approximation
    error in one round is carried into the next (Table 1: coupling correction
    ``pi <- (Id, T_theta)#p0``, no marginal-penalization term).

    ``correction=True`` implements Algorithm 2's Minimize step: before fitting each
    round, ``x1_pred`` is re-projected onto ``Pi(p0, p1)`` via mini-batch optimal
    transport against a FRESH real batch (Eq. 34-35), so the pairing target for the
    regression is the OT-matched REAL sample, not the model's own (possibly biased)
    prediction. This re-anchors every round to the true target marginal.

    Returns ``(model, history)`` with per-eval ``step`` (round-local), ``round``, ``ed``
    (energy distance) and ``w2`` (exact W2 to target -- the marginal residual used for
    the Table 1 red/orange/green comparison). The returned model can be re-integrated
    post-hoc at different ``n_steps`` for the NFE-vs-quality curves of Section 7.3.
    """
    steps_per_round = steps_per_round or cfg.fm_steps
    batch = batch or cfg.fm_batch
    eval_every = eval_every or max(1, steps_per_round // 10)
    eval_n = eval_n or cfg.d2_eval_n
    set_seed(seed)
    model = VelocityNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {"round": [], "step": [], "ed": [], "w2": []}

    def _fit_round(pairing_fn, r):
        for step in range(1, steps_per_round + 1):
            x0, x1 = pairing_fn(batch)
            t = torch.rand(batch, device=device)
            xt = (1 - t)[:, None] * x0 + t[:, None] * x1
            opt.zero_grad()
            loss = F.mse_loss(model(t, xt), x1 - x0)
            loss.backward()
            opt.step()
            if step % eval_every == 0 or step == steps_per_round:
                with torch.no_grad():
                    gen = integrate(model, torch.randn(eval_n, 2, device=device), n_steps=ode_steps_eval)
                    real = target_fn(eval_n).to(device)
                    ed = energy_distance(gen, real)
                    n_w2 = min(1024, eval_n)
                    w2 = w2_exact(gen[:n_w2], real[:n_w2])
                hist["round"].append(r); hist["step"].append(step)
                hist["ed"].append(ed); hist["w2"].append(w2)

    def _pairing_round0(b):
        x0 = torch.randn(b, 2, device=device)
        x1 = target_fn(b).to(device)
        return x0, x1

    rounds_iter = tqdm(range(rounds), disable=not progress, desc="rectify rounds")
    for r in rounds_iter:
        if r == 0:
            _fit_round(_pairing_round0, r)
            continue
        prev_model = VelocityNet().to(device)
        prev_model.load_state_dict({k: v.clone() for k, v in model.state_dict().items()})
        prev_model.eval()

        def _pairing_round(b, _prev=prev_model):
            x0 = torch.randn(b, 2, device=device)
            with torch.no_grad():
                x1_pred = integrate(_prev, x0, n_steps=ode_steps_estep)
            if not correction:
                return x0, x1_pred
            x1_real = target_fn(b).to(device)
            with torch.no_grad():
                tgt, _ = project(x1_pred, x1_real, mode=correction_mode)
            return x0, tgt

        _fit_round(_pairing_round, r)
        if progress:
            rounds_iter.set_postfix(w2=f"{hist['w2'][-1]:.4f}")
    return model, hist
