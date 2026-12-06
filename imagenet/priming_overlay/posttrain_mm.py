"""MMC post-training of Priming (ImageNet 256x256, one-step pixel generators).

Drop-in replacement for Priming's posttrain.py, which this script drives: same model, initialization (released
Priming-B-160 / Priming-L-160 pretrained weights), optimizer, schedule, frozen feature stack (97 ConvNeXt and
ResNet-MAE maps with Priming's calibrated weights and bandwidths), batch layout (16 classes x 64 generated images),
evaluation and checkpoints. Only the matcher and the train step are swapped in (see main()). All options live under a
top-level `mm:` section of the YAML config; every option defaults to the behaviour of the runs made before it existed.

  Slots: period (round) r takes the next positions of a stream of passes over the 1,281,167 class-sorted training rows
  (each pass a fresh permutation). Position p of period r carries a noise atom keyed by (bank_seed, r, p), regenerated
  on the fly from a counter-based hash.
  E-step (start of every period): per class, the period's positions are split at random into chunks of <= chunk_size;
  in each chunk an exact assignment (Hungarian) between the generator's current outputs at the chunk's atoms and the
  chunk's targets, cost c(x, y) = sum_f w_f |phi_f(x) - phi_f(y)|^2 / (2 sigma_f^2), i.e. Priming's post-training
  feature cost. Chunks are spread over ranks; assignments run on CPU threads, overlapped with the GPU work.

[ot_pair] mm.loss = 'ot_pair' (default; MMState; paper: "attraction alone is mode-seeking", lambda = mm_weight):
  M-step: 16 classes per step among those with >= 128 unused pairs; per class 128 matched pairs: the first 64 atoms
  generate x (with gradient), the other 64 generate the self-term population x', and y = the 128 matched targets
  (x's own targets first). Loss = coefficient x (OT(x, y) - OT(x, x') + mm_weight x pair(x)), OT = Priming's
  featurewise Sinkhorn divergence terms, pair(x) = the feature cost between each x and its own matched target. A
  period ends after N steps or when fewer than 16 classes still have a full group.

[pairing] mm.loss = 'pairing' (PairingState; the debiased MMC step of the paper) replaces the OT terms by the MM pairs.
  Each atom takes k = mm.partners partners on both sides (exact OT between m atoms and k m partners, uniform masses):
      loss = coefficient x mean_i (1/k) sum_j [c(x_i, y_ij) - c(x_i, sg x'_ij)],
  y_ij: the atom's k matched targets, x'_ij: its k matched repulsion atoms (fresh atoms keyed by position + REP),
  both plans solved per class chunk at the same size, so y and x' are exchangeable when p_theta = p_data and the
  expected gradient vanishes there (attraction-only pairing does not: it contracts the generator).
  A step takes 16 classes x 64 atoms (64 x k targets and repulsion atoms per class). Periods last
  mm.early_refresh updates during the first mm.early_steps updates, then mm.refresh_every.

[featurewise] mm.step_plan = 'featurewise' (with mm.loss = pairing; the per-feature MMC of the paper): the E-step's
  joint plan (on sum_f c_f) only selects each step group's partner sets (the 64 x k targets and 64 x k repulsion atoms
  of a class); inside the group, at every step and with the current outputs, one exact plan per feature f under c_f
  alone (k partners per atom), as the Sinkhorn loss solves one plan per feature:
      loss = coefficient x mean_i sum_f (1/k) sum_j [c_f(x_i, y_sigma_f(i,j)) - c_f(x_i, sg x'_tau_f(i,j))].
  Both sides are built identically from exchangeable sets, so the expected gradient still vanishes at p_theta = p_data.

[regions] mm.regions = r > 1 (with mm.step_plan = featurewise; paper: "4x4 regions"): the per-step plans are solved per
  spatial region instead of per feature map. Every map with a spatial layout (positions row-major x channels: the full
  MAE / ConvNeXt maps and the MAE {mean,std}_{2,4} pooled maps) is cut into r x r regions (position (i, j) of an s x s
  map in region (i r // s, j r // s)); global vectors (means, stds) stay whole. At r = 4 the B-160 stack gives 838 plans
  per class and side instead of 97. Each region g of map f gets its own exact plan under c_f restricted to its columns
  (k partners per atom, both sides), and the loss sums the region costs:
      loss = coefficient x mean_i sum_f sum_g (1/k) sum_j [c_fg(x_i, y_sigma_fg(i,j)) - c_fg(x_i, sg x prime_tau_fg(i,j))].
  r = 1 is the featurewise scheme (default, unchanged).

[generator_chunk] mm.generator_chunk = n > 0 (with mm.loss = pairing; used by every L-160 run): two-phase update for
  memory (OST_L on 80 GB). The step's outputs x are first generated without graph, the loss and its image gradient dL/dx
  are computed on a detached leaf, then x is regenerated n atoms at a time with graph and dL/dx is backpropagated chunk
  by chunk. The parameter gradient is the same (up to BF16 rounding of the regenerated outputs); the generator graph
  never coexists with the encoders' features and replay, at the cost of one extra no-graph generator pass. 0 = one pass.

[pair_cost] mm.pair_cost = 'centered' (used by the m = 8 runs; default 'direct'): memory-only form of the same loss,
  mean_j |q - p_j|^2 = |q - pbar|^2 + mean_j |p_j - pbar|^2 with the spread computed without gradient, so autograd
  keeps q - pbar instead of k copies of q - p_j (same value and gradient; check_paircost.py).

[estep_sketch] mm.estep_sketch = d > 0 (with mm.loss = pairing and mm.estep_sketch_cache = path; default 0, unchanged;
  used only by the run that produced the appendix samples, l160_mmc_m8_shaped_lean): the E-step plans use
  CountSketch-compressed features. FeatureSketch maps the scaled 6.5M-dim feature vector to d buckets (balanced: a fixed
  random permutation cut into d equal groups, random signs, seed mm.estep_sketch_seed), so |S u|^2 is an unbiased
  estimate of the feature cost |u|^2 (relative std ~ sqrt(2 / d)). Post-training real images are fetched without flip
  or crop and the encoders are frozen, so every training image's sketch is computed once, by all ranks at the first
  E-step (~0.34 EFLOP), into the cache (rows x d float16, ~84 GB at d = 32768; a sidecar .json binds rows, feature
  width, d, seed, encoder manifest and feature scales), and the E-step reads its targets' sketches instead of fetching
  and encoding them. Atoms and repulsion atoms are generated, encoded and sketched with the same map, each once (so
  this includes estep_atoms_once), and both plans see the same approximation: the target and repulsion partner sets
  stay exchangeable. Costs are FP32 (no TF32) in sketch space, so the logged E-step costs are sketch estimates. The
  M-step (its featurewise plans and loss) is unchanged and uses full features.

[estep_check_chunks] mm.estep_check_chunks = n > 0 (with estep_sketch in the same run): at the first E-step of the
  process, the first n chunks of every rank are also costed with the original two-pass path, once in FP32 (the
  reference) and once with the ambient TF32 setting (as every earlier run), and with the atoms-once path in FP32.
  Logged: the atoms-once costs' largest difference from the reference (relative to its mean cost), and for each path
  the share of the exact plan's cost reduction (random pairing -> FP32 optimum) its plans keep when evaluated under the
  reference costs, attraction and repulsion; with estep_sketch also for the sketched plans, and the relative difference
  between cached and freshly computed target sketches. Raises if the atoms-once plans keep less than 0.999 of that
  reduction on either side, the sketched plans keep less than mm.estep_min_recovery (default 0.9) on either side, or
  the cached sketches differ by more than 2e-2. The atoms-once costs' largest difference is only logged (a warning
  above 1e-2): single entries of the 6.5M-dim FP32 distance expansion |a|^2 + |b|^2 - 2 a.b move with the two paths'
  accumulation order while the plans do not.

[estep_plan] mm.estep_plan = 'random' (with mm.loss = pairing and mm.step_plan = featurewise; default 'exact', unchanged;
  used by the L-160 m = 8 shaped-source run of the results table): no round matching. The round's positions, atoms and
  chunks are drawn exactly as before, but each chunk's k m target positions and its k m repulsion positions are dealt to
  its m atoms by two random permutations (the same draw on every rank, keyed by the round), with no generator, encoder
  or Hungarian pass. A step still takes B atoms per class with their k targets and k repulsion atoms, so each update's
  pool is a fresh random draw of the class (B atoms, B k targets, B k repulsion atoms, every position used once per
  round), and the per-step featurewise plans are solved inside it at the current outputs, as before. Incompatible with
  the E-step cost options (estep_atoms_once, estep_sketch, estep_check_chunks), which have nothing to cost. The logged
  coupling/cost_* metrics are absent (no costs are computed).

Options kept from the research code but NOT used by any run reported in the paper (defaults leave them off):
  [emd] mm.step_solver = 'emd' / [estep_solver] mm.estep_solver = 'emd': solve the per-step (resp. round-start) plans
    with POT's network simplex (ot.emd) on the rectangular m x k m problem (masses k per atom, 1 per partner) instead of
    scipy's linear_sum_assignment on the k-replicated matrix; same optimum (totally unimodular constraints), faster.
  [estep_atoms_once] mm.estep_atoms_once = true: the E-step generates and encodes each chunk's atoms once and streams
    the targets and then the repulsion atoms against them (same costs up to matmul rounding, less compute).
  [unique_targets] mm.unique_targets = true: every later occurrence of an image within a round is replaced by an image
    of the same class absent from the round (drawn at random, identically on every rank). mm.stream_offset (testing).
  [samples_per_class] mm.samples_per_class = n > 0: n generated samples per class and update instead of 64.
  [scratch] a top-level `scratch:` section (keys steps, lr, warmup_steps, min_lr, eval_every) runs post-training from a
    step-0 initialization with a warmup + cosine learning-rate schedule.

Resume starts a fresh period at the resumed step (E-step redone with the restored weights).

    torchrun --standalone --nproc_per_node=8 posttrain_mm.py \
        --config configs/posttrain/b160_mmc_m4.yaml --output outputs/posttrain/b160_mmc_m4
"""
import contextlib
import hashlib
import json
import logging
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from scipy.optimize import linear_sum_assignment

import posttrain as P
from losses.matching import Matching, _SampleGradient, input_vjp

LOG = logging.getLogger(__name__)
MM = dict(refresh_every=250, chunk_size=512, mm_weight=1. / 3., bank_seed=1234, feature_batch=128,
          fetch_workers=16, start_step=0, loss='ot_pair', partners=1, early_refresh=0, early_steps=0,
          step_plan='joint', plan_workers=16, generator_chunk=0, pair_cost='direct', unique_targets=False,
          stream_offset=0, regions=1, step_solver='lsa', estep_solver='lsa', estep_atoms_once=False,
          estep_sketch=0, estep_sketch_cache='', estep_sketch_seed=4321, estep_check_chunks=0,
          estep_min_recovery=.9, samples_per_class=0, estep_plan='exact')
SCRATCH_KEYS = ('steps', 'lr', 'warmup_steps', 'min_lr', 'eval_every')
REP = 1 << 21                                   # noise-key offset of the repulsion atoms ([pairing])
_STATE = None


class MatchingMM(Matching):
    """Matching plus the MM pairing term; y[:, :B] are the matched targets of x."""

    def __init__(self, *args, mm_weight=1. / 3., step_plan='joint', plan_workers=16, pair_cost='direct', regions=1,
                 step_solver='lsa', **kwargs):
        super().__init__(*args, **kwargs)
        self.mm_weight = float(mm_weight)
        if pair_cost not in ('direct', 'centered'):
            raise ValueError(f'unknown mm.pair_cost {pair_cost!r}')
        self.pair_cost = pair_cost
        if step_plan not in ('joint', 'featurewise'):
            raise ValueError(f'unknown mm.step_plan {step_plan!r}')
        self.step_plan = step_plan
        self.regions = int(regions)
        if self.regions < 1 or (self.regions > 1 and step_plan != 'featurewise'):
            raise ValueError('mm.regions > 1 requires mm.step_plan = featurewise')
        self._layout = None
        self.plan_solver = ThreadPoolExecutor(max_workers=int(plan_workers)) if step_plan == 'featurewise' else None
        if step_solver not in ('lsa', 'emd') or (step_solver == 'emd' and step_plan != 'featurewise'):
            raise ValueError(f'mm.step_solver {step_solver!r}: lsa, or emd with mm.step_plan = featurewise')
        self.step_solve = _solve_k_emd if step_solver == 'emd' else _solve_k

    def region_columns(self, features):
        """[regions] {name: [LongTensor of each region's columns]}, built once from the feature widths (region_layout).
        On first use, checks the (positions row-major) x channels layout against every full map's '_mean' map."""
        if self._layout is None:
            dims = {n: v[0].numel() for n, v in features.items()}
            cols = region_layout(dims, self.regions)
            for name in cols:
                if name + '_mean' in dims and dims[name] != dims[name + '_mean']:
                    C = dims[name + '_mean']
                    v = features[name].detach().float()
                    mean = features[name + '_mean'].detach().float().reshape(len(v), C)
                    pc = (v.reshape(len(v), -1, C).mean(1) - mean).abs().max().item()
                    cp = (v.reshape(len(v), C, -1).mean(2) - mean).abs().max().item()
                    if not pc < cp:
                        raise ValueError(f'[regions] {name}: columns are not positions x channels ({pc:.3g} vs {cp:.3g})')
            dev = next(iter(features.values())).device
            self._layout = {n: [torch.as_tensor(c, device=dev) for c in cols[n]] for n in self.cross.weights}
            LOG.info('[regions] r = %d: %d plans per class and side over %d feature maps (layout checked)',
                     self.regions, sum(len(v) for v in self._layout.values()), len(self._layout))
        return self._layout

    def pair_loss(self, features, targets, classes, rows, columns):
        total = 0.
        for name, weight in self.cross.weights.items():
            q = features[name].float().reshape(classes, rows, -1)
            p = targets[name].detach().float().reshape(classes, columns, -1)[:, :rows]
            total = total + weight * ((q - p).square().sum(-1) / (2. * self.cross.bandwidths[name] ** 2)).mean(-1)
        return self.cross.context.differentiable_sum(total.sum() / self.cross.global_classes_per_step)

    def pairing_cost(self, features, other, classes, rows, k, index=None):
        """mean over atoms i and partners j of c(x_i, o_ij) = sum_f w_f |phi_f(x_i) - phi_f(o_ij)|^2 / (2 sigma_f^2).
        index: None (o_ij = other[c, i, j]) or [featurewise] {name: (classes, rows, k)} per-feature partner columns
        among the class's rows x k partners ([regions] {name: (regions, classes, rows, k)}, see region_cost)."""
        if index is not None and getattr(self, 'regions', 1) > 1:
            return self.region_cost(features, other, classes, rows, k, index, self.region_columns(features))
        total = 0.
        for name, weight in self.cross.weights.items():
            q = features[name].float().reshape(classes, rows, 1, -1)
            p = other[name].detach().float()
            if index is None:
                p = p.reshape(classes, rows, k, -1)
            else:
                p = p.reshape(classes, rows * k, -1)[torch.arange(classes, device=p.device)[:, None, None], index[name]]
            if getattr(self, 'pair_cost', 'direct') == 'centered':
                # mean_j |q - p_j|^2 = |q - pbar|^2 + mean_j |p_j - pbar|^2 (pbar = mean_j p_j, p detached): same value
                # and gradient, but autograd keeps (q - pbar) [classes, rows, D] instead of (q - p) [classes, rows, k, D].
                with torch.no_grad():
                    pbar = p.mean(2, keepdim=True)
                    spread = (p - pbar).square().sum(-1).mean(-1)
                del p
                d2 = (q - pbar).square().sum(-1).squeeze(-1) + spread
                total = total + weight * (d2 / (2. * self.cross.bandwidths[name] ** 2)).mean(-1)
            else:
                total = total + weight * ((q - p).square().sum(-1) / (2. * self.cross.bandwidths[name] ** 2)).mean((-1, -2))
        return self.cross.context.differentiable_sum(total.sum() / self.cross.global_classes_per_step)

    @torch.no_grad()
    def featurewise_plans(self, features, other, classes, rows, k):
        """[featurewise] Per feature f and class, submits an exact plan (k partners per atom, uniform masses) between
        the step's atoms and the class's rows x k partners under c_f alone (FP32 costs). Returns the step-time cost
        of the joint E-step partners and a function waiting for the plans: {name: (classes, rows, k) columns}.
        [regions] mm.regions > 1: one plan per spatial region of every map instead (region_plans)."""
        if getattr(self, 'regions', 1) > 1:
            return self.region_plans(features, other, classes, rows, k, self.region_columns(features))
        names = list(self.cross.weights)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            costs = []
            for name in names:
                q = features[name].detach().float().reshape(classes, rows, -1)
                p = other[name].detach().float().reshape(classes, rows * k, -1)
                d = (q.square().sum(-1)[:, :, None] + p.square().sum(-1)[:, None, :]
                     - 2. * q @ p.transpose(1, 2)).clamp_min(0)
                costs.append(d * (self.cross.weights[name] / (2. * self.cross.bandwidths[name] ** 2)))
                del q, p, d
            costs = torch.stack(costs)                                         # (F, classes, rows, rows k)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        own = (torch.arange(rows, device=costs.device)[:, None] * k + torch.arange(k, device=costs.device)).flatten()
        joint = costs[..., torch.arange(rows, device=costs.device).repeat_interleave(k), own]   # (F, classes, rows k)
        joint = self.cross.context.detached_sum(joint.sum(0).mean(-1).sum() / self.cross.global_classes_per_step)
        host = costs.double().cpu().numpy()
        solve = getattr(self, 'step_solve', _solve_k)
        jobs = [[self.plan_solver.submit(solve, host[f, c], k) for c in range(classes)] for f in range(len(names))]

        def collect():
            return {name: torch.from_numpy(np.stack([job.result()[0] for job in row])).to(costs.device)
                    for name, row in zip(names, jobs)}
        return joint, collect

    @torch.no_grad()
    def region_plans(self, features, other, classes, rows, k, layout):
        """[regions] featurewise_plans with one exact plan per spatial region g of every feature map f and class, under
        c_f restricted to the region's columns (FP32 costs). Returns the step-time cost of the joint E-step partners and a
        function waiting for the plans: {name: (regions of the map, classes, rows, k) columns}."""
        names = list(self.cross.weights)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            costs = []
            for name in names:
                q = features[name].detach().float().reshape(classes, rows, -1)
                p = other[name].detach().float().reshape(classes, rows * k, -1)
                scale = self.cross.weights[name] / (2. * self.cross.bandwidths[name] ** 2)
                for cols in layout[name]:
                    qg, pg = q.index_select(-1, cols), p.index_select(-1, cols)
                    d = (qg.square().sum(-1)[:, :, None] + pg.square().sum(-1)[:, None, :]
                         - 2. * qg @ pg.transpose(1, 2)).clamp_min(0)
                    costs.append(d * scale)
                    del qg, pg, d
                del q, p
            costs = torch.stack(costs)                                         # (regions, classes, rows, rows k)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        own = (torch.arange(rows, device=costs.device)[:, None] * k + torch.arange(k, device=costs.device)).flatten()
        joint = costs[..., torch.arange(rows, device=costs.device).repeat_interleave(k), own]
        joint = self.cross.context.detached_sum(joint.sum(0).mean(-1).sum() / self.cross.global_classes_per_step)
        host = costs.double().cpu().numpy()
        solve = getattr(self, 'step_solve', _solve_k)
        jobs = [[self.plan_solver.submit(solve, host[g, c], k) for c in range(classes)] for g in range(len(host))]
        sizes = [len(layout[name]) for name in names]
        device = costs.device

        def collect():
            plans = torch.from_numpy(np.stack([np.stack([job.result()[0] for job in row]) for row in jobs])).to(device)
            return dict(zip(names, torch.split(plans, sizes)))
        return joint, collect

    def region_cost(self, features, other, classes, rows, k, index, layout):
        """[regions] pairing_cost with per-region partners: mean over atoms i and partners j of
        sum_f w_f sum_g |phi_fg(x_i) - phi_fg(o_{g,ij})|^2 / (2 sigma_f^2), g the regions of map f (columns layout[f][g])
        with their own plans index[f][g] (classes, rows, k). Computed as |q - pbar|^2 + spread, pbar holding in each
        region the mean of the region's k partners (detached): the same value and gradient as the direct sum."""
        total = 0.
        ar = None
        for name, weight in self.cross.weights.items():
            q = features[name].float().reshape(classes, rows, -1)
            with torch.no_grad():
                p = other[name].detach().float().reshape(classes, rows * k, -1)
                if ar is None:
                    ar = torch.arange(classes, device=p.device)[:, None, None]
                pbar = torch.empty(q.shape, dtype=q.dtype, device=q.device)
                spread = torch.zeros(classes, rows, dtype=q.dtype, device=q.device)
                for cols, idx in zip(layout[name], index[name]):
                    pg = p.index_select(-1, cols)[ar, idx]                     # (classes, rows, k, region columns)
                    mg = pg.mean(2)
                    spread += (pg - mg[:, :, None]).square().sum(-1).mean(-1)
                    pbar.index_copy_(-1, cols, mg)
                    del pg, mg
                del p
            d2 = (q - pbar).square().sum(-1) + spread
            total = total + weight * (d2 / (2. * self.cross.bandwidths[name] ** 2)).mean(-1)
        return self.cross.context.differentiable_sum(total.sum() / self.cross.global_classes_per_step)

    def forward_pairing(self, x, x_prime, y):
        """[pairing] coefficient x mean_i (1/k) sum_j [c(x_i, y_ij) - c(x_i, sg x'_ij)];
        x [C,B,...], y and x_prime [C,B,k,...] (each atom's k matched targets / repulsion atoms)."""
        C, B = self.cross.local_classes_per_step, self.cross.samples_per_class
        k = y.shape[2]
        if x.shape[:2] != (C, B) or y.shape[:3] != (C, B, k) or x_prime.shape != y.shape:
            raise ValueError('Expected x [C,B,...], x_prime and y [C,B,k,...]')
        track = torch.is_grad_enabled() and x.requires_grad
        with torch.no_grad():
            targets = self.encoder(y.detach().flatten(0, 2))
            negative = self.encoder(x_prime.detach().flatten(0, 2))
            features = self.encoder(x.detach().flatten(0, 1))
        features = {name: value.detach().requires_grad_(track) for name, value in features.items()}
        extra, att_index, rep_index = {}, None, None
        if self.step_plan == 'featurewise':
            att_joint, att_plans = self.featurewise_plans(features, targets, C, B, k)
            rep_joint, rep_plans = self.featurewise_plans(features, negative, C, B, k)
            att_index, rep_index = att_plans(), rep_plans()
            extra = {'pairing/attract_joint': att_joint, 'pairing/repel_joint': rep_joint}
        attract = self.pairing_cost(features, targets, C, B, k, att_index)
        repel = self.pairing_cost(features, negative, C, B, k, rep_index)
        loss = self.coefficient * (attract - repel)
        metrics = dict(loss_ot=(attract - repel).detach(), loss_attract=attract.detach(), loss_repel=repel.detach(),
                       loss_total=loss.detach(), **extra)
        if not track:
            return loss, metrics
        cotangents = torch.autograd.grad(loss, tuple(features.values()))
        gradient = input_vjp(self.encoder, x.detach().flatten(0, 1), dict(zip(features, cotangents)))
        return _SampleGradient.apply(x, loss.detach(), gradient.reshape_as(x)), metrics

    def forward(self, x, x_prime, y):
        C, B = self.cross.local_classes_per_step, self.cross.samples_per_class
        N = self.cross.real_references_per_class
        if x.shape[:2] != (C, B) or x.shape != x_prime.shape or y.shape[:2] != (C, N):
            raise ValueError('Expected x, x_prime [C,B,...] and y [C,N,...]')
        track = torch.is_grad_enabled() and x.requires_grad
        with torch.no_grad():
            targets = self.encoder(y.detach().flatten(0, 1))
            negative = self.encoder(x_prime.detach().flatten(0, 1))
            features = self.encoder(x.detach().flatten(0, 1))
        features = {name: value.detach().requires_grad_(track) for name, value in features.items()}
        classes = torch.arange(C, device=x.device)
        labels, target_labels = classes.repeat_interleave(B), classes.repeat_interleave(N)
        cross = self.cross.score_features(features, targets, generated_labels=labels, target_labels=target_labels)
        self_result = self.self_reference.score_features(features, negative, generated_labels=labels,
                                                         target_labels=labels)
        pair = self.pair_loss(features, targets, C, B, N)
        discrepancy = cross.loss - self_result.loss
        loss = self.coefficient * (discrepancy + self.mm_weight * pair)
        metrics = dict(cross.metrics)
        metrics.update(loss_ot=discrepancy.detach(), loss_cross=cross.loss.detach(),
                       loss_self=self_result.loss.detach(), loss_pair=pair.detach(), loss_total=loss.detach())
        if not track:
            return loss, metrics
        cotangents = torch.autograd.grad(loss, tuple(features.values()))
        gradient = input_vjp(self.encoder, x.detach().flatten(0, 1), dict(zip(features, cotangents)))
        return _SampleGradient.apply(x, loss.detach(), gradient.reshape_as(x)), metrics


def make_matcher_mm(cache, *, stack='convnext_full_mae', device='cuda', microbatch=8, hf_home=None,
                    torch_home=None, mae_bf16_channels_last=False, compile_encoders=False, **objective):
    from models.encoders.load import FrozenEncoders
    encoder = FrozenEncoders(cache, stack=stack, device=device, microbatch=microbatch, hf_home=hf_home,
                             torch_home=torch_home, mae_bf16_channels_last=mae_bf16_channels_last,
                             compile_encoders=compile_encoders)
    return MatchingMM(encoder, bandwidths=encoder.bandwidths, weights=encoder.weights,
                      checkpoint_metadata=encoder.checkpoint_metadata(), mm_weight=MM['mm_weight'],
                      step_plan=MM['step_plan'], plan_workers=MM['plan_workers'], pair_cost=MM['pair_cost'],
                      regions=MM['regions'], step_solver=MM['step_solver'], **objective)


def unique_round_targets(targets, labels, class_bounds, rng):
    """[unique_targets] Replace every later occurrence of a row within the round by a row of the same class absent from
    the round (random, without replacement). labels: class of every class-sorted row (sorted); class_bounds[c],
    class_bounds[c + 1]: the rows of class c. Returns the new targets and the number of replaced positions."""
    targets = targets.copy()
    cls = labels[targets]
    order = np.argsort(cls, kind='stable')                     # positions grouped by class, in stream order
    ends = np.searchsorted(cls[order], np.arange(len(class_bounds)))
    replaced = 0
    for c in range(len(class_bounds) - 1):
        pos = order[ends[c]:ends[c + 1]]
        if len(pos) < 2:
            continue
        rows = targets[pos]
        _, first = np.unique(rows, return_index=True)
        later = np.setdiff1d(np.arange(len(pos)), first)
        if not len(later):
            continue
        free = np.setdiff1d(np.arange(class_bounds[c], class_bounds[c + 1]), rows)
        if len(free) < len(later):
            raise RuntimeError(f'mm.unique_targets: class {c} has {len(pos)} positions in the round but only '
                               f'{class_bounds[c + 1] - class_bounds[c]} images; use shorter rounds')
        targets[pos[later]] = rng.choice(free, len(later), replace=False)
        replaced += len(later)
    return targets, replaced


def region_layout(dims, r):
    """[regions] Columns of the r x r spatial regions of every feature map. dims: {name: columns D}. A map of D = P C
    columns is P = s^2 positions (row-major) x C channels, column p C + ch, C being the width of the layer's global
    mean (name + '_mean' for a full map, base + '_mean' for base_{mean,std}_{size}); other maps (global means / stds)
    are one region. Position (i, j) lies in region (i r // s, j r // s) (a map with s < r has fewer, single-position
    regions). Returns {name: [column index array of each region]}, regions in key order, together a partition."""
    out = {}
    for name, D in dims.items():
        pooled = re.fullmatch(r'(.*)_(?:mean|std)_\d+', name)
        if name + '_mean' in dims:
            C = dims[name + '_mean']
        elif pooled and pooled.group(1) + '_mean' in dims:
            C = dims[pooled.group(1) + '_mean']
        else:
            C = D
        P = D // C
        s = math.isqrt(P)
        if P * C != D or s * s != P:
            raise ValueError(f'{name}: {D} columns are not s^2 x {C}')
        pos = np.arange(P)
        key = (pos // s) * r // s * r + (pos % s) * r // s
        out[name] = [(pos[key == g][:, None] * C + np.arange(C)[None, :]).ravel() for g in np.unique(key)]
        if not np.array_equal(np.sort(np.concatenate(out[name])), np.arange(D)):
            raise AssertionError(f'{name}: regions do not partition the columns')
    return out


def _solve(cost):
    rows, cols = linear_sum_assignment(cost)
    return rows, cols, float(np.trace(cost)), float(cost[rows, cols].sum())


def _solve_k(cost, k):
    """Exact OT between m atoms (rows) and k m partners (columns), uniform masses: rows replicated k times.
    Returns each atom's k partner columns (m, k) and the summed pair cost before (atom i <-> columns k i ..
    k i + k - 1, a random pairing) and after."""
    m = cost.shape[0]
    rows, cols = linear_sum_assignment(np.repeat(cost, k, axis=0))   # rows come back sorted: atom = row // k
    partners = cols.reshape(m, k)
    before = float(cost[np.repeat(np.arange(m), k), np.arange(m * k)].sum())
    return partners, before, float(cost[np.arange(m)[:, None], partners].sum())


def _solve_k_emd(cost, k):
    """[emd] _solve_k with POT's network simplex on the rectangular m x k m problem (masses k per atom, 1 per partner;
    integral optimal vertex: k partners per atom, each partner once). Same outputs as _solve_k."""
    import ot
    cost = np.ascontiguousarray(cost, np.float64)
    m, n = cost.shape
    plan = ot.emd(np.full(m, float(k)), np.ones(n), cost, numItermax=10_000_000)
    rows, cols = np.nonzero(plan > .5)
    if len(cols) != n or (np.bincount(rows, minlength=m) != k).any():
        raise RuntimeError(f'ot.emd returned a non-integral plan ({len(cols)} of {n} partners)')
    partners = cols.reshape(m, k)                                     # np.nonzero is row-major: atom i's k columns
    before = float(cost[np.repeat(np.arange(m), k), np.arange(n)].sum())
    return partners, before, float(cost[np.arange(m)[:, None], partners].sum())


@contextlib.contextmanager
def _no_tf32():
    """FP32 matmuls inside (TF32 off), the previous setting restored after."""
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _sq_costs(a, b):
    """[estep_sketch] (len a, len b) squared distances |a_i - b_j|^2, FP32 without TF32, as a float64 numpy array."""
    with _no_tf32():
        d = (a.square().sum(1)[:, None] + b.square().sum(1)[None, :] - 2. * a @ b.T).clamp_min(0)
    return d.double().cpu().numpy()


class FeatureSketch:
    """[estep_sketch] CountSketch with balanced buckets: the D columns (zero-padded to L d) are permuted by a fixed random
    permutation, multiplied by fixed random signs and summed in d consecutive groups of L. Linear, so
    |S x - S y|^2 = |S (x - y)|^2, and E |S u|^2 = |u|^2 over the random map. Identical for a given (D, d, seed)."""

    def __init__(self, D, d, seed, device='cuda', rows=32):
        self.D, self.d, self.rows = int(D), int(d), int(rows)
        if not 0 < self.d <= self.D:
            raise ValueError(f'mm.estep_sketch: need 0 < d <= {self.D}')
        self.L = -(-self.D // self.d)
        generator = torch.Generator().manual_seed(int(seed))
        n = self.L * self.d
        self.perm = torch.randperm(n, generator=generator).to(device)
        self.sign = (torch.randint(0, 2, (n,), generator=generator) * 2 - 1).to(device, torch.float32)

    def __call__(self, flat):
        if flat.shape[1] != self.D:
            raise ValueError(f'FeatureSketch: {flat.shape[1]} feature columns, built for {self.D}')
        out = []
        for part in flat.split(self.rows):                    # bounded temporaries: rows x L d fp32
            x = torch.nn.functional.pad(part.float(), (0, self.L * self.d - self.D))[:, self.perm]
            out.append(x.mul_(self.sign).view(len(part), self.d, self.L).sum(-1))
        return torch.cat(out)


class MMState:
    """Period slots, E-step coupling, and per-class pair queues (identical on every rank)."""

    def __init__(self, reference, stream, matcher):
        self.rank, self.world = stream.rank, stream.world_size
        self.G, self.B = stream.global_classes_per_step, stream.samples_per_class
        self.R = stream.real_references_per_class
        if self.R != 2 * self.B:
            raise ValueError('MM pairs one target per atom: real references must equal 2 x samples per class')
        self.reference = reference
        self.labels = reference.labels.numpy()             # class of every class-sorted row
        self.P = len(self.labels)
        self.N, self.chunk = int(MM['refresh_every']), int(MM['chunk_size'])
        self.S = self.N * self.G * self.R
        self.seed, self.fb = int(MM['bank_seed']), int(MM['feature_batch'])
        if self.S >= 1 << 22:
            raise ValueError('period positions must fit in 22 bits of the noise key')
        names = tuple(matcher.cross.bandwidths)
        self.names = names
        self.scale = {n: math.sqrt(matcher.cross.weights[n] / (2. * matcher.cross.bandwidths[n] ** 2)) for n in names}
        self.solver = ThreadPoolExecutor(max_workers=8)
        self.fetcher = ThreadPoolExecutor(max_workers=int(MM['fetch_workers']))
        self.next_period = int(MM['start_step'])
        self.r, self.metrics = None, {}

    # -- slots, atoms, targets -------------------------------------------------------------------------------
    def period_targets(self, r):
        start, out, pos = r * self.S, [], r * self.S
        while pos < start + self.S:
            k, offset = divmod(pos, self.P)
            take = min(self.P - offset, start + self.S - pos)
            out.append(np.random.default_rng([self.seed, 7, k]).permutation(self.P)[offset:offset + take])
            pos += take
        return np.concatenate(out)

    def noise(self, r, positions, shape):
        generator = torch.Generator(device='cuda')
        out = torch.empty(len(positions), *shape, device='cuda')
        for i, p in enumerate(positions):
            generator.manual_seed((self.seed << 44) + (r << 22) + int(p))
            out[i].normal_(generator=generator)
        return out

    def fetch(self, rows, classes):
        ids = self.reference.order[rows]
        if not np.array_equal(self.reference.original_labels[ids], classes):
            raise ValueError('MM target labels do not align')
        return torch.stack(list(self.fetcher.map(self.reference._image, ids))).cuda(non_blocking=True)

    # -- E-step ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def flat_features(self, matcher, images):
        f = matcher.encoder(images)
        return torch.cat([f[n].float().flatten(1) * self.scale[n] for n in self.names], 1)

    @torch.no_grad()
    def chunk_cost(self, model, matcher, sampling, r, c, pos, targets):
        """cost[i, j] = c(target of position pos[j], output at the atom of pos[i]).
        Only the targets' features are held whole (n x 6.5M fp32, ~13 GB at n = 512); outputs go block by block."""
        n, fb, shape = len(pos), self.fb, (model.in_channels, model.input_size, model.input_size)
        labels = torch.full((fb,), c, device='cuda', dtype=torch.long)
        blocks = [pos[i:i + fb] for i in range(0, n, fb)]
        pad = [np.concatenate([part, np.repeat(part[-1:], fb - len(part))]) for part in blocks]  # fixed shapes
        real, i0 = None, 0
        for part, padded in zip(blocks, pad):
            f = self.flat_features(matcher, self.fetch(targets[padded], np.full(fb, c)))[:len(part)]
            if real is None:
                real = torch.empty(n, f.shape[1], device='cuda')
            real[i0:i0 + len(part)] = f
            i0 += len(part)
            del f
        real_sq = torch.cat([real[i:i + fb].square().sum(1) for i in range(0, n, fb)])
        cost, i0 = torch.empty(n, n, dtype=torch.float64), 0
        for part, padded in zip(blocks, pad):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                images = model.sample_images_with_grad(self.noise(r, padded, shape), labels,
                                                       sampling_args=dict(sampling)) * .5 + .5
            g = self.flat_features(matcher, images.float())[:len(part)]
            rows = (g.square().sum(1)[:, None] + real_sq[None, :] - 2. * g @ real.T).clamp_min(0)
            cost[i0:i0 + len(part)] = rows.double().cpu()
            i0 += len(part)
            del g, rows
        return cost.numpy()

    def e_step(self, model, matcher, sampling):
        r, self.next_period = self.next_period, self.next_period + 1
        t0 = time.time()
        targets = self.period_targets(r)
        cls = self.labels[targets]
        rng = np.random.default_rng([self.seed, 11, r])
        chunks = []
        for c in np.unique(cls):
            pos = rng.permutation(np.flatnonzero(cls == c))
            chunks += [(int(c), part) for part in np.array_split(pos, math.ceil(len(pos) / self.chunk))]
        was_training = model.training
        model.eval()
        torch.cuda.empty_cache()                                  # hand the training step's cached blocks back
        match = np.full(self.S, -1, np.int64)                    # target position -> atom position
        stats, jobs = np.zeros(3), []
        for c, pos in chunks[self.rank::self.world]:
            jobs.append((pos, self.solver.submit(_solve, self.chunk_cost(model, matcher, sampling, r, c, pos, targets))))
        for pos, job in jobs:
            rows, cols, before, after = job.result()
            match[pos[cols]] = pos[rows]
            stats += (before, after, len(pos))
        model.train(was_training)
        match_t = torch.from_numpy(match).cuda()
        stats_t = torch.from_numpy(stats).cuda()
        if self.world > 1:
            dist.all_reduce(match_t, op=dist.ReduceOp.MAX)
            dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
        self.match = match_t.cpu().numpy()
        if (self.match < 0).any():
            raise RuntimeError('E-step left unmatched positions')
        stats = stats_t.cpu().numpy()
        # pair queues and class draws: same RNG on every rank
        qrng = np.random.default_rng([self.seed, 13, r])
        self.queues = {int(c): qrng.permutation(np.flatnonzero(cls == c)) for c in np.unique(cls)}
        self.heads = {c: 0 for c in self.queues}
        self.draw = np.random.default_rng([self.seed, 17, r])
        self.r, self.targets, self.steps_in_period = r, targets, 0
        self.metrics = {'coupling/cost_before': stats[0] / stats[2], 'coupling/cost_after': stats[1] / stats[2],
                        'coupling/time': time.time() - t0, 'coupling/period': float(r)}
        LOG.info('MM period %s: %d slots, %d chunks, cost %.4g -> %.4g, %.0fs', r, self.S, len(chunks),
                 stats[0] / stats[2], stats[1] / stats[2], time.time() - t0)

    # -- M-step groups ---------------------------------------------------------------------------------------
    def next_groups(self, model, matcher, sampling):
        def available():
            return [c for c in sorted(self.queues) if len(self.queues[c]) - self.heads[c] >= self.R]
        if self.r is None or self.steps_in_period >= self.N or len(available()) < self.G:
            self.e_step(model, matcher, sampling)
        chosen = self.draw.choice(np.array(available()), self.G, replace=False)
        picked = {}
        for c in chosen.tolist():
            head = self.heads[c]
            picked[c] = self.queues[c][head:head + self.R]
            self.heads[c] = head + self.R
        self.steps_in_period += 1
        local = chosen[self.rank::self.world]
        tpos = np.stack([picked[c] for c in local.tolist()])          # (C, 2B) target positions
        return local, self.match[tpos], self.targets[tpos]           # classes, atom positions, target rows


class PairingState(MMState):
    """[pairing] Period r takes the next S_r = N_r x G x k B positions of the target stream. Per class, the period's
    positions are permuted, cut to a multiple of k and split into chunks of k m positions (m <= chunk_size atoms);
    atom j of a chunk is keyed by position pos[k j], every position p also keys a repulsion atom (p + REP). Per chunk
    two exact plans, each atom taking k partners: atoms -> the chunk's k m targets and atoms -> its k m repulsion
    atoms. A step takes B atoms per class with their k targets and k repulsion atoms."""

    def __init__(self, reference, stream, matcher):
        self.rank, self.world = stream.rank, stream.world_size
        self.G, self.B = stream.global_classes_per_step, stream.samples_per_class
        self.k = int(MM['partners'])
        self.reference = reference
        self.labels = reference.labels.numpy()
        self.P = len(self.labels)
        self.N, self.chunk = int(MM['refresh_every']), int(MM['chunk_size'])
        self.N_early, self.early_until = int(MM['early_refresh']) or self.N, int(MM['early_steps'])
        if max(self.N, self.N_early) * self.G * self.k * self.B >= REP:
            raise ValueError('period positions must fit in 21 bits of the noise key')
        self.seed, self.fb = int(MM['bank_seed']), int(MM['feature_batch'])
        self.names = tuple(matcher.cross.bandwidths)
        self.scale = {n: math.sqrt(matcher.cross.weights[n] / (2. * matcher.cross.bandwidths[n] ** 2)) for n in self.names}
        self.solver = ThreadPoolExecutor(max_workers=8)
        self.fetcher = ThreadPoolExecutor(max_workers=int(MM['fetch_workers']))
        self.update = int(MM['start_step'])                                 # completed updates
        self.next_period = int(MM['start_step'])                            # unique period ids (fresh after resume)
        self.offset = int(MM['start_step']) * self.G * self.k * self.B      # position in the target stream
        self.offset += int(MM['stream_offset'])                             # testing only (default 0)
        self.unique = bool(MM['unique_targets'])
        if self.unique:
            if (np.diff(self.labels) < 0).any():
                raise ValueError('mm.unique_targets expects class-sorted rows')
            self.class_bounds = np.searchsorted(self.labels, np.arange(self.labels.max() + 2))
        self.r, self.metrics = None, {}
        self.device = 'cuda'
        self.atoms_once = bool(MM['estep_atoms_once'])                     # [estep_atoms_once]
        self.sketch_dim = int(MM['estep_sketch'])                           # [estep_sketch]
        self.sketch_path = Path(str(MM['estep_sketch_cache'])).expanduser() if self.sketch_dim else None
        self.sketcher, self.cache = None, None
        self.check_chunks = int(MM['estep_check_chunks'])                   # [estep_check_chunks], first E-step only
        self.random_round = MM['estep_plan'] == 'random'                    # [estep_plan]

    def stream_targets(self, start, size):
        out, pos = [], start
        while pos < start + size:
            k, offset = divmod(pos, self.P)
            take = min(self.P - offset, start + size - pos)
            out.append(np.random.default_rng([self.seed, 7, k]).permutation(self.P)[offset:offset + take])
            pos += take
        return np.concatenate(out)

    # -- [estep_atoms_once] / [estep_sketch] / [estep_check_chunks] -----------------------------------------------
    def _barrier(self):
        if self.world > 1:
            dist.barrier()

    def _blocks(self, keys):
        """fixed-shape blocks of feature_batch keys: (part, part padded by repeating its last key)"""
        parts = [keys[i:i + self.fb] for i in range(0, len(keys), self.fb)]
        return [(part, np.concatenate([part, np.repeat(part[-1:], self.fb - len(part))])) for part in parts]

    def _real_rows(self, matcher, c, targets):
        """padded positions -> flat scaled features of their targets' real images"""
        def make(padded):
            return self.flat_features(matcher, self.fetch(targets[padded], np.full(len(padded), c)))
        return make

    def _output_rows(self, model, matcher, sampling, r, c, offset):
        """padded positions -> flat scaled features of the generator's outputs at the atoms keyed by position + offset"""
        shape = (model.in_channels, model.input_size, model.input_size)

        def make(padded):
            labels = torch.full((len(padded),), c, device=self.device, dtype=torch.long)
            with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16):
                images = model.sample_images_with_grad(self.noise(r, padded + offset, shape), labels,
                                                       sampling_args=dict(sampling)) * .5 + .5
            return self.flat_features(matcher, images.float())
        return make

    def _whole(self, keys, make):
        out, i0 = None, 0
        for part, padded in self._blocks(keys):
            f = make(padded)[:len(part)]
            if out is None:
                out = torch.empty(len(keys), f.shape[1], device=f.device)
            out[i0:i0 + len(part)] = f
            i0 += len(part)
            del f
        return out

    def _columns(self, held, keys, make):
        """(len held, len keys) costs |held_i - f_j|^2 with f streamed block by block (ambient matmul precision)"""
        held_sq = torch.cat([held[i:i + self.fb].square().sum(1) for i in range(0, len(held), self.fb)])
        cost, j0 = torch.empty(len(held), len(keys), dtype=torch.float64), 0
        for part, padded in self._blocks(keys):
            f = make(padded)[:len(part)]
            block = (held_sq[:, None] + f.square().sum(1)[None, :] - 2. * held @ f.T).clamp_min(0)
            cost[:, j0:j0 + len(part)] = block.double().cpu()
            j0 += len(part)
            del f, block
        return cost.numpy()

    @torch.no_grad()
    def chunk_costs_once(self, model, matcher, sampling, r, c, atoms, tpos, targets):
        """[estep_atoms_once] chunk_costs with the atoms' outputs generated and encoded once and held (m x 6.5M fp32),
        the targets and then the repulsion atoms streamed against them. Same (m, k m) matrices att and rep."""
        held = self._whole(atoms, self._output_rows(model, matcher, sampling, r, c, 0))
        att = self._columns(held, tpos, self._real_rows(matcher, c, targets))
        rep = self._columns(held, tpos, self._output_rows(model, matcher, sampling, r, c, REP))
        return att, rep

    @torch.no_grad()
    def chunk_costs_sketch(self, model, matcher, sampling, r, c, atoms, tpos, targets):
        """[estep_sketch] chunk_costs in sketch space (FP32): atoms and repulsion atoms generated, encoded and sketched
        once each, the targets' sketches read from the cache."""
        def sketched(make):
            return lambda padded: self.sketcher(make(padded))
        held = self._whole(atoms, sketched(self._output_rows(model, matcher, sampling, r, c, 0)))
        rep = self._whole(tpos, sketched(self._output_rows(model, matcher, sampling, r, c, REP)))
        return _sq_costs(held, self.cached(targets[tpos])), _sq_costs(held, rep)

    def cached(self, rows):
        """[estep_sketch] cached sketches of class-sorted rows, FP32 on the device"""
        return torch.from_numpy(np.asarray(self.cache[np.asarray(rows)], dtype=np.float32)).to(self.device)

    def sketch_meta(self, matcher, D):
        scales = json.dumps([[n, repr(float(self.scale[n]))] for n in self.names])
        return dict(version=1, rows=int(self.P), D=int(D), d=int(self.sketch_dim), seed=int(MM['estep_sketch_seed']),
                    encoder=str(getattr(matcher.encoder, 'manifest_digest', '')),
                    scales=hashlib.sha256(scales.encode()).hexdigest())

    @torch.no_grad()
    def prepare_sketch(self, matcher):
        """[estep_sketch] Build the sketch map, then load the target sketch cache or build it (all ranks) if absent;
        its sidecar metadata must match the run's (rows, feature width, d, seed, encoder manifest, feature scales)."""
        path = self.sketch_path
        part, padded = self._blocks(np.arange(self.fb))[0]
        D = self._real_rows(matcher, 0, np.arange(self.P))(padded).shape[1]        # feature width, one probe batch
        self.sketcher = FeatureSketch(D, self.sketch_dim, MM['estep_sketch_seed'], device=self.device)
        meta = self.sketch_meta(matcher, D)
        exists = torch.tensor([int(path.exists())], device=self.device)
        if self.world > 1:
            dist.broadcast(exists, 0)
        if not int(exists.item()):
            self.build_sketch(matcher, path, meta)
        meta_path = path.with_suffix('.json')
        found = json.loads(meta_path.read_text()) if meta_path.exists() else None
        if found is None or {key: found.get(key) for key in meta} != meta:
            raise ValueError(f'mm.estep_sketch_cache {path}: metadata {found} does not match the run {meta}')
        self.cache = np.load(path, mmap_mode='r')
        if self.cache.shape != (self.P, self.sketch_dim) or self.cache.dtype != np.float16:
            raise ValueError(f'mm.estep_sketch_cache {path}: {self.cache.shape} {self.cache.dtype}, expected '
                             f'({self.P}, {self.sketch_dim}) float16')
        LOG.info('[estep_sketch] d = %d (of %d feature columns), target sketches %s', self.sketch_dim, D, path)

    @torch.no_grad()
    def build_sketch(self, matcher, path, meta):
        """[estep_sketch] Every class-sorted row's sketch into path (float16 rows x d), rows split over ranks; written to
        a .partial file, renamed and described by rank 0 once every rank is done."""
        t0 = time.time()
        tmp = path.with_name(path.stem + '.partial.npy')
        if self.rank == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=(self.P, self.sketch_dim)).flush()
        self._barrier()
        out = np.lib.format.open_memmap(tmp, mode='r+')
        blocks = self._blocks(np.array_split(np.arange(self.P), self.world)[self.rank])

        def load(padded):                                   # CPU only: the prefetch thread must not touch CUDA
            ids = self.reference.order[padded]
            if not np.array_equal(self.reference.original_labels[ids], self.labels[padded]):
                raise ValueError('MM target labels do not align')
            return torch.stack(list(self.fetcher.map(self.reference._image, ids)))

        prefetch = ThreadPoolExecutor(max_workers=1)
        pending = prefetch.submit(load, blocks[0][1])
        for i, (part, padded) in enumerate(blocks):
            images = pending.result().to(self.device)
            if i + 1 < len(blocks):
                pending = prefetch.submit(load, blocks[i + 1][1])
            s = self.sketcher(self.flat_features(matcher, images))[:len(part)]
            if not bool(torch.isfinite(s).all()) or float(s.abs().max()) > 6e4:
                raise RuntimeError('[estep_sketch] target sketch outside the float16 range')
            out[part] = s.half().cpu().numpy()
            if self.rank == 0 and (i + 1) % max(1, len(blocks) // 10) == 0:
                LOG.info('[estep_sketch] cache: %d / %d blocks on rank 0 (%.0fs)', i + 1, len(blocks), time.time() - t0)
        prefetch.shutdown()
        out.flush()
        del out
        self._barrier()
        if self.rank == 0:
            os.replace(tmp, path)
            stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            path.with_suffix('.json').write_text(json.dumps(dict(meta, built=stamp, seconds=round(time.time() - t0)),
                                                            indent=1))
        self._barrier()
        LOG.info('[estep_sketch] built %s (%d x %d float16) in %.0fs', path, self.P, self.sketch_dim, time.time() - t0)

    @torch.no_grad()
    def check_chunk(self, model, matcher, sampling, r, c, atoms, tpos, targets, a, b, solve):
        """[estep_check_chunks] One chunk: (sums, maxes) with sums = per side (attraction, repulsion) [random pairing
        cost, FP32-optimal cost, FP32 cost of the TF32 plan, of the atoms-once plan, of the run's plan (a, b; the
        sketched one with estep_sketch, else 0)], then 1; maxes = [atoms-once largest difference / mean reference cost,
        cached vs fresh target sketch relative difference]."""
        k, m = self.k, len(atoms)
        with _no_tf32():
            ref = self.chunk_costs(model, matcher, sampling, r, c, atoms, tpos, targets)
            once = self.chunk_costs_once(model, matcher, sampling, r, c, atoms, tpos, targets)
        tf32 = self.chunk_costs(model, matcher, sampling, r, c, atoms, tpos, targets)     # ambient setting
        run = (a, b) if self.sketch_dim else None
        sums = []
        for side in (0, 1):
            _, before, after = solve(ref[side], k)
            row = [before, after]
            for variant in (tf32, once, run):
                if variant is None:
                    row.append(0.)
                    continue
                partners = solve(variant[side], k)[0]
                row.append(float(ref[side][np.arange(m)[:, None], partners].sum()))
            sums += row
        scale = max(float(ref[0].mean()), float(ref[1].mean()), 1e-12)
        diff = max(float(np.abs(once[0] - ref[0]).max()), float(np.abs(once[1] - ref[1]).max())) / scale
        cache_err = 0.
        if self.sketch_dim:
            part, padded = self._blocks(tpos)[0]
            fresh = self.sketcher(self._real_rows(matcher, c, targets)(padded))[:len(part)]
            cache_err = float((fresh - self.cached(targets[part])).norm() / fresh.norm().clamp_min(1e-12))
        return np.array(sums + [1.]), np.array([diff, cache_err])

    def report_check(self, sums, maxes):
        """[estep_check_chunks] reduce over ranks, log, raise on failure (identically on every rank)"""
        s, mx = torch.from_numpy(sums).to(self.device), torch.from_numpy(maxes).to(self.device)
        if self.world > 1:
            dist.all_reduce(s, op=dist.ReduceOp.SUM)
            dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        s, mx = s.cpu().numpy(), mx.cpu().numpy()

        def keep(side, j):
            before, after = s[5 * side], s[5 * side + 1]
            return float((before - s[5 * side + j]) / max(before - after, 1e-12))
        rec = {name: (keep(0, j), keep(1, j)) for name, j in (('tf32', 2), ('once', 3), ('sketch', 4))}
        LOG.info('[estep_check] %d chunks: atoms-once costs max diff %.2e of the mean cost; share of the FP32 plan '
                 'cost reduction kept (attraction / repulsion): TF32 plans %.4f / %.4f, atoms-once %.4f / %.4f%s',
                 int(s[10]), mx[0], *rec['tf32'], *rec['once'],
                 ', sketched %.4f / %.4f (d = %d), cached vs fresh target sketches %.2e' % (
                     *rec['sketch'], self.sketch_dim, mx[1]) if self.sketch_dim else '')
        metrics = {'coupling/check_once_diff': float(mx[0]), 'coupling/check_tf32_att': rec['tf32'][0],
                   'coupling/check_tf32_rep': rec['tf32'][1], 'coupling/check_once_att': rec['once'][0],
                   'coupling/check_once_rep': rec['once'][1]}
        if mx[0] > 1e-2:
            LOG.warning('[estep_check] atoms-once costs differ from the reference by up to %.3g of the mean cost '
                        '(gated on the plans instead: keep %.4f / %.4f)', mx[0], *rec['once'])
        if min(rec['once']) < .999:
            raise RuntimeError(f'[estep_check] atoms-once plans keep {rec["once"][0]:.4f} / {rec["once"][1]:.4f} '
                               f'(< 0.999) of the FP32 plan cost reduction')
        if self.sketch_dim:
            metrics.update({'coupling/check_sketch_att': rec['sketch'][0], 'coupling/check_sketch_rep': rec['sketch'][1],
                            'coupling/check_cache': float(mx[1])})
            low = float(MM['estep_min_recovery'])
            if min(rec['sketch']) < low or mx[1] > 2e-2:
                raise RuntimeError(f'[estep_check] sketched plans keep {rec["sketch"][0]:.4f} / {rec["sketch"][1]:.4f} '
                                   f'(< {low}) or cached sketches differ by {mx[1]:.3g} (> 2e-2)')
        return metrics

    @torch.no_grad()
    def chunk_costs(self, model, matcher, sampling, r, c, atoms, tpos, targets):
        """(m, k m) costs att[i, j] = c(output at atom i, target of tpos[j]) and rep[i, j] = c(output at atom i,
        output at the repulsion atom of tpos[j]). One side is held whole (k m x 6.5M fp32, ~27 GB at k m = 1024);
        the atoms' outputs go block by block (regenerated for the second matrix rather than held)."""
        fb, shape = self.fb, (model.in_channels, model.input_size, model.input_size)
        labels = torch.full((fb,), c, device='cuda', dtype=torch.long)

        def blocks(keys):  # fixed-shape blocks: (part, part padded to fb)
            parts = [keys[i:i + fb] for i in range(0, len(keys), fb)]
            return [(part, np.concatenate([part, np.repeat(part[-1:], fb - len(part))])) for part in parts]

        def real_features(padded):
            return self.flat_features(matcher, self.fetch(targets[padded], np.full(fb, c)))

        def output_features(offset):
            def features(padded):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    images = model.sample_images_with_grad(self.noise(r, padded + offset, shape), labels,
                                                           sampling_args=dict(sampling)) * .5 + .5
                return self.flat_features(matcher, images.float())
            return features

        def whole(keys, make):
            out, i0 = None, 0
            for part, padded in blocks(keys):
                f = make(padded)[:len(part)]
                if out is None:
                    out = torch.empty(len(keys), f.shape[1], device='cuda')
                out[i0:i0 + len(part)] = f
                i0 += len(part)
                del f
            return out

        def rows_against(side, make):
            side_sq = torch.cat([side[i:i + fb].square().sum(1) for i in range(0, len(side), fb)])
            cost, i0 = torch.empty(len(atoms), len(side), dtype=torch.float64), 0
            for part, padded in blocks(atoms):
                g = make(padded)[:len(part)]
                rows = (g.square().sum(1)[:, None] + side_sq[None, :] - 2. * g @ side.T).clamp_min(0)
                cost[i0:i0 + len(part)] = rows.double().cpu()
                i0 += len(part)
                del g, rows
            return cost.numpy()

        side = whole(tpos, real_features)
        att = rows_against(side, output_features(0))
        del side
        side = whole(tpos, output_features(REP))
        rep = rows_against(side, output_features(0))
        del side
        return att, rep

    def e_step(self, model, matcher, sampling):
        r, self.next_period = self.next_period, self.next_period + 1
        self.cur_N = self.N_early if self.update < self.early_until else self.N
        S, k = self.cur_N * self.G * self.k * self.B, self.k
        t0 = time.time()
        targets = self.stream_targets(self.offset, S)
        self.offset += S
        replaced = 0
        if self.unique:
            targets, replaced = unique_round_targets(targets, self.labels, self.class_bounds,
                                                     np.random.default_rng([self.seed, 19, r]))
        cls = self.labels[targets]
        rng = np.random.default_rng([self.seed, 11, r])
        chunks = []
        for c in np.unique(cls):
            pos = rng.permutation(np.flatnonzero(cls == c))
            m_all = len(pos) // k
            for part in np.array_split(np.arange(m_all), max(1, math.ceil(m_all / self.chunk))):
                if len(part):
                    chunks.append((int(c), pos[part[0] * k:(part[-1] + 1) * k]))
        att = np.full((S, k), -1, np.int64)                       # atom position -> its k target positions
        rep = np.full((S, k), -1, np.int64)                       # atom position -> its k repulsion positions
        check = 0
        if self.random_round:                   # [estep_plan] random: partners dealt at random, no model or encoder pass
            deal = np.random.default_rng([self.seed, 23, r])     # the same draw on every rank
            for c, tpos in chunks:
                atoms = tpos[::k]
                att[atoms] = deal.permutation(tpos).reshape(len(atoms), k)
                rep[atoms] = deal.permutation(tpos).reshape(len(atoms), k)
            self.att, self.rep = att, rep
        else:
            was_training = model.training
            model.eval()
            torch.cuda.empty_cache()                                  # hand the training step's cached blocks back
            stats, jobs = np.zeros(5), []
            solve = _solve_k_emd if MM['estep_solver'] == 'emd' else _solve_k      # [estep_solver] default lsa
            if self.sketch_dim and self.cache is None:
                self.prepare_sketch(matcher)                                        # [estep_sketch] first E-step
            costs = (self.chunk_costs_sketch if self.sketch_dim else
                     self.chunk_costs_once if self.atoms_once else self.chunk_costs)
            check, self.check_chunks = self.check_chunks, 0                         # [estep_check_chunks] first E-step
            check_sums, check_max = np.zeros(11), np.zeros(2)
            for i, (c, tpos) in enumerate(chunks[self.rank::self.world]):
                atoms = tpos[::k]
                a, b = costs(model, matcher, sampling, r, c, atoms, tpos, targets)
                if i < check:
                    sums, maxes = self.check_chunk(model, matcher, sampling, r, c, atoms, tpos, targets, a, b, solve)
                    check_sums, check_max = check_sums + sums, np.maximum(check_max, maxes)
                jobs.append((atoms, tpos, self.solver.submit(solve, a, k), self.solver.submit(solve, b, k)))
            for atoms, tpos, job_a, job_b in jobs:
                partners, before, after = job_a.result()
                att[atoms] = tpos[partners]
                stats += (before, after, len(tpos), 0., 0.)
                partners, before, after = job_b.result()
                rep[atoms] = tpos[partners]
                stats[3:] += (before, after)
            model.train(was_training)
            att_t, rep_t, stats_t = (torch.from_numpy(a).cuda() for a in (att, rep, stats))
            if self.world > 1:
                dist.all_reduce(att_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(rep_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
            self.att, self.rep, stats = att_t.cpu().numpy(), rep_t.cpu().numpy(), stats_t.cpu().numpy()
        check_metrics = self.report_check(check_sums, check_max) if check else {}
        atoms_of = {}
        for c, tpos in chunks:
            atoms_of.setdefault(c, []).append(tpos[::k])
        every = np.concatenate([np.concatenate(v) for v in atoms_of.values()])
        if (self.att[every] < 0).any() or (self.rep[every] < 0).any():
            raise RuntimeError('E-step left unmatched atoms')
        # atom queues and class draws: same RNG on every rank
        qrng = np.random.default_rng([self.seed, 13, r])
        self.queues = {c: qrng.permutation(np.concatenate(v)) for c, v in sorted(atoms_of.items())}
        self.heads = {c: 0 for c in self.queues}
        self.draw = np.random.default_rng([self.seed, 17, r])
        self.r, self.targets, self.steps_in_period = r, targets, 0
        if len(self.available()) < self.G:
            raise RuntimeError(f'period of {self.cur_N} updates leaves fewer than {self.G} classes with {self.B} atoms')
        if self.random_round:                                                   # [estep_plan] random: no costs
            self.metrics = {'coupling/time': time.time() - t0, 'coupling/period': float(r)}
            LOG.info('MM pairing period %s (%d updates, k=%d): %d positions, %d chunks, random partners '
                     '(estep_plan random, no round matching), %.1fs', r, self.cur_N, k, S, len(chunks), time.time() - t0)
        else:
            self.metrics = {'coupling/cost_before': stats[0] / stats[2], 'coupling/cost_after': stats[1] / stats[2],
                            'coupling/rep_cost_before': stats[3] / stats[2], 'coupling/rep_cost_after': stats[4] / stats[2],
                            'coupling/time': time.time() - t0, 'coupling/period': float(r), **check_metrics}
            LOG.info('MM pairing period %s (%d updates, k=%d): %d positions, %d chunks, cost %.4g -> %.4g, '
                     'repulsion %.4g -> %.4g, %.0fs', r, self.cur_N, k, S, len(chunks), stats[0] / stats[2],
                     stats[1] / stats[2], stats[3] / stats[2], stats[4] / stats[2], time.time() - t0)
        if self.unique:
            self.metrics['coupling/replaced'] = replaced / S
        if self.unique:
            LOG.info('MM pairing period %s: %d repeated targets replaced (%.1f%% of positions)', r, replaced,
                     100. * replaced / S)

    def available(self):
        return [c for c in sorted(self.queues) if len(self.queues[c]) - self.heads[c] >= self.B]

    def next_groups(self, model, matcher, sampling):
        if self.r is None or self.steps_in_period >= self.cur_N or len(self.available()) < self.G:
            self.e_step(model, matcher, sampling)
        chosen = self.draw.choice(np.array(self.available()), self.G, replace=False)
        picked = {}
        for c in chosen.tolist():
            head = self.heads[c]
            picked[c] = self.queues[c][head:head + self.B]
            self.heads[c] = head + self.B
        self.steps_in_period += 1
        self.update += 1
        local = chosen[self.rank::self.world]
        atoms = np.stack([picked[c] for c in local.tolist()])                   # (C, B) atom positions
        return local, atoms, self.targets[self.att[atoms]], self.rep[atoms]   # + (C, B, k) target rows, rep positions


def mm_train_step(model, matcher, reference, stream, sampling, *, noise_scale=1., amp=True):
    """posttrain.train_step with MM-matched atoms/targets (noise scale 1, as the official step)."""
    global _STATE
    from utils.collectives import sync_gradients
    if _STATE is None:
        _STATE = (PairingState if MM['loss'] == 'pairing' else MMState)(reference, stream, matcher)
    state = _STATE
    if isinstance(state, PairingState):
        return pairing_train_step(state, model, matcher, sampling, noise_scale=noise_scale, amp=amp)
    classes, atoms, rows = state.next_groups(model, matcher, sampling)
    C, B = len(classes), state.B
    shape = (model.in_channels, model.input_size, model.input_size)
    labels = torch.as_tensor(np.repeat(classes, B), device='cuda', dtype=torch.long)
    noise = state.noise(state.r, atoms[:, :B].ravel(), shape) * noise_scale
    noise_prime = state.noise(state.r, atoms[:, B:].ravel(), shape) * noise_scale
    real = state.fetch(rows.ravel(), np.repeat(classes, 2 * B))

    def generate(value):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            images = model.sample_images_with_grad(value, labels, sampling_args=dict(sampling)) * .5 + .5
        return images.reshape(C, B, *images.shape[1:])

    with torch.no_grad():
        x_prime = generate(noise_prime)
    x = generate(noise)
    y = real.reshape(C, 2 * B, *real.shape[1:])
    loss, metrics = matcher(x=x, x_prime=x_prime, y=y)
    loss.backward()
    sync_gradients(model.parameters(), reduction='sum')
    metrics.update({k: torch.tensor(float(v)) for k, v in state.metrics.items()})
    return loss.detach(), metrics


def pairing_train_step(state, model, matcher, sampling, *, noise_scale=1., amp=True):
    """[pairing] x from the step's atoms (with gradient), x' from their matched repulsion atoms and y their matched
    targets (k each, no gradient)."""
    from utils.collectives import sync_gradients
    classes, atoms, rows, reps = state.next_groups(model, matcher, sampling)
    C, B, k = len(classes), state.B, state.k
    shape = (model.in_channels, model.input_size, model.input_size)

    def generate(value, labels):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            return model.sample_images_with_grad(value, labels, sampling_args=dict(sampling)) * .5 + .5

    def labels_of(per):
        return torch.as_tensor(np.repeat(classes, per), device='cuda', dtype=torch.long)

    chunk = int(MM['generator_chunk'])
    with torch.no_grad():
        x_prime = generate(state.noise(state.r, reps.ravel() + REP, shape) * noise_scale, labels_of(B * k))
    noise, labels = state.noise(state.r, atoms.ravel(), shape) * noise_scale, labels_of(B)
    if chunk > 0:
        with torch.no_grad():
            x = generate(noise, labels)
        x = x.detach().requires_grad_(True)          # leaf: loss.backward() stops at dL/dx
    else:
        x = generate(noise, labels)
    real = state.fetch(rows.ravel(), np.repeat(classes, B * k))
    loss, metrics = matcher.forward_pairing(x=x.reshape(C, B, *x.shape[1:]),
                                            x_prime=x_prime.reshape(C, B, k, *x_prime.shape[1:]),
                                            y=real.reshape(C, B, k, *real.shape[1:]))
    loss.backward()
    if chunk > 0:
        image_grad = x.grad
        if image_grad is None:
            raise RuntimeError('mm.generator_chunk: the pairing loss produced no image gradient')
        del x, x_prime, real
        for start in range(0, len(noise), chunk):   # regenerate with graph, chunk by chunk
            part = slice(start, start + chunk)
            generate(noise[part], labels[part]).backward(image_grad[part])
    sync_gradients(model.parameters(), reduction='sum')
    metrics.update({key: torch.tensor(float(v)) for key, v in state.metrics.items()})
    return loss.detach(), metrics


def scratch_lr(step, scratch):
    """[scratch] Learning rate at zero-based update `step` (posttrain.optimizer_step convention: 0 at update 0): linear
    warmup to scratch['lr'] at update warmup_steps, then cosine decay reaching scratch['min_lr'] at update steps."""
    peak, low = float(scratch['lr']), float(scratch['min_lr'])
    warm, total = int(scratch['warmup_steps']), int(scratch['steps'])
    if step <= warm:
        return peak * step / warm
    t = min(1., (step - warm) / (total - warm))
    return low + .5 * (peak - low) * (1. + math.cos(math.pi * t))


def install_scratch(scratch):
    """[scratch] Patch posttrain's config loading (horizon, evaluation cadence) and learning rate; see the docstring."""
    if not isinstance(scratch, dict) or set(scratch) != set(SCRATCH_KEYS):
        raise ValueError(f'scratch: expected exactly the keys {SCRATCH_KEYS}')
    if any(type(scratch[key]) is not int for key in ('steps', 'warmup_steps', 'eval_every')):
        raise ValueError('scratch.steps, warmup_steps and eval_every must be integers')
    steps, warm, every = (scratch[key] for key in ('steps', 'warmup_steps', 'eval_every'))
    peak, low = float(scratch['lr']), float(scratch['min_lr'])
    if not (0 < warm < steps and steps % 1250 == 0 and every % 1250 == 0 and steps % every == 0):
        raise ValueError('scratch: need 0 < warmup_steps < steps, steps and eval_every multiples of the 1,250-update '
                         'save interval, and steps a multiple of eval_every')
    if not 0. < low <= peak:
        raise ValueError('scratch: need 0 < min_lr <= lr')
    original_load, original_step = P.load_config, P.optimizer_step

    def load_config(path):
        config = original_load(path)          # production checks on everything the YAML states
        if config.get('scratch') != scratch:
            raise ValueError('scratch section differs between the YAML reads')
        config['train']['steps'] = steps
        config['evaluation']['every'] = every
        return config

    def optimizer_step(model, optimizer, ema, step, *, learning_rate=1e-5, warmup_steps=125, grad_clip=1.):
        return original_step(model, optimizer, ema, step, learning_rate=scratch_lr(step, scratch), warmup_steps=0,
                             grad_clip=grad_clip)

    P.load_config, P.optimizer_step = load_config, optimizer_step
    LOG.info('[scratch] %d updates, AdamW warmup %d -> %.3g, cosine -> %.3g, evaluation every %d',
             steps, warm, peak, low, every)


def install_samples_per_class(n):
    """[samples_per_class] Patch posttrain's config loading: n generated samples per class after the production checks."""
    if type(n) is not int or not 0 < n <= 64:
        raise ValueError('mm.samples_per_class must be an integer in [1, 64] (0 = Priming\'s 64)')
    if MM['loss'] != 'pairing':
        raise ValueError('mm.samples_per_class requires mm.loss = pairing')
    original_load = P.load_config

    def load_config(path):
        config = original_load(path)          # production checks on the YAML as written (64 samples per class)
        if config.get('mm', {}).get('samples_per_class') != n:
            raise ValueError('mm.samples_per_class differs between the YAML reads')
        config['matching']['samples_per_class'] = n
        return config

    P.load_config = load_config
    LOG.info('[samples_per_class] %d generated samples per class and update (16 x %d = %d per update)', n, n, 16 * n)


def validate_estep(mm):
    """[estep_atoms_once] [estep_sketch] [estep_check_chunks] option checks"""
    if type(mm['estep_atoms_once']) is not bool:
        raise ValueError('mm.estep_atoms_once must be true or false')
    for key in ('estep_sketch', 'estep_sketch_seed', 'estep_check_chunks'):
        if type(mm[key]) is not int or mm[key] < 0:
            raise ValueError(f'mm.{key} must be a non-negative integer')
    if (mm['estep_atoms_once'] or mm['estep_sketch'] or mm['estep_check_chunks']) and mm['loss'] != 'pairing':
        raise ValueError('mm.estep_atoms_once, mm.estep_sketch and mm.estep_check_chunks require mm.loss = pairing')
    if mm['estep_sketch'] and not str(mm['estep_sketch_cache']).endswith('.npy'):
        raise ValueError('mm.estep_sketch needs mm.estep_sketch_cache = a .npy path')
    if not 0. < float(mm['estep_min_recovery']) <= 1.:
        raise ValueError('mm.estep_min_recovery must lie in (0, 1]')
    if mm['estep_plan'] not in ('exact', 'random'):                             # [estep_plan]
        raise ValueError(f"mm.estep_plan {mm['estep_plan']!r}: exact or random")
    if mm['estep_plan'] == 'random':
        if mm['loss'] != 'pairing' or mm['step_plan'] != 'featurewise':
            raise ValueError('mm.estep_plan = random requires mm.loss = pairing and mm.step_plan = featurewise '
                             '(a joint step plan would train on random pairs)')
        if mm['estep_atoms_once'] or mm['estep_sketch'] or mm['estep_check_chunks']:
            raise ValueError('mm.estep_plan = random computes no E-step costs: drop estep_atoms_once, estep_sketch '
                             'and estep_check_chunks')


def main(argv=None):
    from utils.config import load_yaml
    from utils.paths import resolve
    argv = list(sys.argv[1:] if argv is None else argv)
    config_path = argv[argv.index('--config') + 1]
    raw = load_yaml(resolve(config_path, canonical=True))
    MM.update(raw.get('mm', {}))
    if MM['estep_solver'] not in ('lsa', 'emd') or (MM['estep_solver'] == 'emd' and MM['loss'] != 'pairing'):
        raise ValueError(f"mm.estep_solver {MM['estep_solver']!r}: lsa, or emd with mm.loss = pairing")
    if 'scratch' in raw:
        install_scratch(raw['scratch'])
    if MM['step_plan'] != 'joint' and MM['loss'] != 'pairing':
        raise ValueError('mm.step_plan = featurewise requires mm.loss = pairing')
    if int(MM['regions']) != 1 and MM['step_plan'] != 'featurewise':
        raise ValueError('mm.regions > 1 requires mm.step_plan = featurewise')
    if int(MM['generator_chunk']) > 0 and MM['loss'] != 'pairing':
        raise ValueError('mm.generator_chunk requires mm.loss = pairing')
    if (MM['unique_targets'] or int(MM['stream_offset'])) and MM['loss'] != 'pairing':
        raise ValueError('mm.unique_targets and mm.stream_offset require mm.loss = pairing')
    validate_estep(MM)
    if MM['samples_per_class']:
        install_samples_per_class(MM['samples_per_class'])
    original_run_training = P.run_training

    def run_training(*args, completed=0, **kwargs):
        MM['start_step'] = completed                     # fresh period ids after a resume
        return original_run_training(*args, completed=completed, **kwargs)

    P.make_matcher, P.train_step, P.run_training = make_matcher_mm, mm_train_step, run_training
    return P.main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
