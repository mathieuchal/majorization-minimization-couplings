"""Job-list generator: translates arm names (the run groups of the paper's runs) into mmc_fql/main.py command lines.

Appends one line per (seed, env, arm) to --out. Every line is run from mmc_fql/ by scripts/queue_worker.sh.
Per-env flags are FQL's published ones; MMC (agents/mmql.py) reuses FQL's alpha unchanged.
Run layout: <root>/<name>/<env>/fql/<arm>/sd<seed>_<timestamp>/{flags.json, train.csv, eval.csv[, eval_ema.csv]}
(main.py appends fql/<arm>/sd<seed>_<timestamp>). <env> is a dataset name (its default task) or <dataset>-task<k>.

The default root is the literal string ${RUNS}: the job lines keep it, and the queue worker's bash expands it, so the
committed job lists (configs/jobs/*.txt) are machine independent.

Arm tokens used by the paper's configs (configs/*.sh):
  fql                          official FQL (agents/fql.py)
  ag_b1                        MMC policy step (agents/mmql.py, ag=1) with beta = 1 (kappa = q_coef = 1 by default)
  _qm1                         clipped double-Q TD target (min over the two target critics)
  _ps1                         pessimistic candidate scores (target critics, min over the two)
  _sp3 / _sp4                  proposal = one-step MMC behaviour model T_b, trained jointly (sp3: only used with
                               --bc_pretrain=1, i.e. the pre-training of T_b) / pre-trained and frozen (sp4)
  _pl<lam>                     state price lambda of T_b's debiased step (m = 4 partners, 16 nearest other-episode states)
  _ct1                         re-centred proposal (conditional-mean regressor)
  _ema<r>                      moving-average copy of the actor (evaluated next to the online actor)
  _cos1                        cosine learning-rate decay (constant otherwise)
  _pr1                         probe-set diagnostics in train.csv (no effect on training)
  _aln1                        layer norm in the actor (used on puzzle)
  _g<gamma>                    discount
  _h<H>                        H-step open-loop action chunks (setting C)
  _sps1                        AG's sparse reward (setting C; changes scene and puzzle only)
  pool_l<lam>[_ax<a>]          persistent MMC (persistent conditional assignments, agents/mmql.py pool=1); _ax scales
                               FQL's alpha
  no proposal token (no _sp)   FQL's 10-step BC flow as the proposal (ablation)
Other tokens are research variants that no paper result uses; they are kept so that the translator is unchanged.
"""
import argparse
import re

p = argparse.ArgumentParser()
p.add_argument('--name', required=True, help='run sub-directory (one per config, e.g. mmc_S)')
p.add_argument('--seeds', default='0')
p.add_argument('--steps', type=int, default=1000000)
p.add_argument('--arms', required=True)
p.add_argument('--envs', required=True)
p.add_argument('--out', required=True, help='job list to append to')
p.add_argument('--root', default='${RUNS}', help='results root, as written into the job lines')
p.add_argument('--pool_refine', type=int, default=10000)
p.add_argument('--extra', default='', help='flags appended to every job line (e.g. the bc_pretrain ones)')
args = p.parse_args()

ENVS = {
    'cube-single': ('cube-single-play-singletask-v0', '--agent.alpha=300'),
    'cube-double': ('cube-double-play-singletask-v0', '--agent.alpha=300'),
    'scene': ('scene-play-singletask-v0', '--agent.alpha=300'),
    'puzzle-3x3': ('puzzle-3x3-play-singletask-v0', '--agent.alpha=1000'),
    'puzzle-4x4': ('puzzle-4x4-play-singletask-v0', '--agent.alpha=1000'),
    'antmaze-large': ('antmaze-large-navigate-singletask-v0', '--agent.q_agg=min --agent.alpha=10'),
    'antmaze-giant': ('antmaze-giant-navigate-singletask-v0', '--agent.discount=0.995 --agent.q_agg=min --agent.alpha=10'),
    'humanoidmaze-medium': ('humanoidmaze-medium-navigate-singletask-v0', '--agent.discount=0.995 --agent.alpha=30'),
    'antsoccer': ('antsoccer-arena-navigate-singletask-v0', '--agent.discount=0.995 --agent.alpha=10'),
}


GENERIC = [(r'_bs(\d+)', '--agent.batch_size={}'), (r'_lr([0-9.]+)', '--agent.lr={}'),
           (r'_aln(1)', '--agent.actor_layer_norm=True'),
           # Optimisation schedule: EMA actor (evaluated next to the online one), cosine lr decay to 0,
           # target-critic rate, fixed-set probes, dense actor checkpoints every 10k over 300k-700k.
           (r'_ema([0-9.]+)', '--agent.actor_ema={}'), (r'_cos(1)', '--agent.lr_sched=cos'),
           (r'_tau([0-9.]+)', '--agent.tau={}'), (r'_pr(1)', '--probe=1'),
           (r'_dk(1)', '--ckpt_dense_interval=10000 --ckpt_dense_start=300000 --ckpt_dense_end=700000'),
           # Agent discount (puzzle task 4: at 0.99 the return-optimal policy stops at 8 of 9 lights).
           (r'_g(0\.[0-9]+)', '--agent.discount={}'),
           # Setting C: H-step open-loop action chunks; AG's sparse reward (scene / puzzle only change).
           (r'_h(\d+)', '--agent.horizon_length={}'), (r'_sps(1)', '--sparse=1')]


def arm_flags(arm):
    # Optimizer / architecture suffixes valid on every arm: _bs<batch>, _lr<lr>, _aln1 (actor layer norm).
    extra = ''
    for pat, flag in GENERIC:
        m = re.search(pat, arm)
        if m:
            extra += ' ' + flag.format(m.group(1))
            arm = re.sub(pat, '', arm)
    return _arm_flags(arm) + extra


def _arm_flags(arm):
    if re.sub(r'_ax[0-9.]+$', '', arm) in ('fql', 'c1'):  # fql_ax<m> / c1_ax<m>: alpha scaled in the env flags.
        arm = re.sub(r'_ax[0-9.]+$', '', arm)
    if arm == 'fql':
        return '--agent=agents/fql.py'
    if arm == 'c1':  # exact conditional projection = TD3+BC with a noise input
        return '--agent=agents/mmql.py --agent.assign=identity'
    if arm.startswith('mm_l'):  # relaxed conditional projection, hard branch, DPG Q term
        return f'--agent=agents/mmql.py --agent.assign=hungarian --agent.lam={arm[4:]}'
    if arm.startswith('poolg_l') or arm.startswith('pool_l'):
        # pool[g]_l<lam>[_awr<beta>][_ax<alpha mult>][_k<K>][_r<R>][_t1 teacher][_rp1 local blocks][_cat1][_sw1][_zc<mu>][_adv<eta>][_q<coef>]; poolg_ = dataset-level NN scale for lam.
        lam, *opts = arm.split('_l', 1)[1].split('_')
        f = f'--agent=agents/mmql.py --agent.assign=hungarian --agent.lam={lam} --agent.pool=1'
        refine = args.pool_refine
        if arm.startswith('poolg_'):
            f += ' --agent.pool_nn=global'
        for o in opts:
            k, v = re.match(r'([a-z]+)([0-9.]+)$', o).groups()
            if k == 'awr':
                f += f' --agent.awr_beta={v}'
            elif k == 'k':
                f += f' --agent.pool_k={v}'
            elif k == 'r':
                refine = int(v)
            elif k == 't':  # MM teacher (agent teacher=1)
                f += f' --agent.teacher={v}'
            elif k == 'cat':  # no borrowing across discrete (lock) states
                f += ' --agent.cost_cat=1'
            elif k == 'sw':  # action-relevant weighted state metric
                f += ' --agent.cost_sw=1'
            elif k == 'zc':  # noise-action cost term weight
                f += f' --agent.cost_z={v}'
            elif k == 'adv':  # per-state-standardized advantage tilt in the block cost
                f += f' --agent.adv_cost={v}'
            elif k == 'q':  # weight of the DPG term (q0: no Q gradient, purely supervised actor)
                f += f' --agent.q_coef={v}'
            elif k == 'rp':  # random-projection-tree (local) blocks
                f += ' --agent.pool_part=rptree'
            elif k == 'nn':  # m-fold bank: own + (K - 1) of the k nearest other-episode transitions per state
                f += f' --agent.pool_knn={v}'
            elif k == 'hy':  # hybrid: bank + v x debiased term (m 4, 16-NN partners, clipped)
                f += f' --agent.rep_hyb={v} --agent.rep_m=4 --agent.rep_knn=16 --agent.rep_clip=1'
            elif k not in ('ax', 'bs', 'lr', 'aln'):  # ax: applied to the env flags below; bs/lr/aln: GENERIC.
                raise ValueError(arm)
        return f + f' --agent.pool_refine={refine}'
    if arm.startswith('rep_l'):
        # rep_l<lam>_m<m>[_b<block>][_w<w>][_nn<k>]: debiased Majorize step (fresh capacity-m plans, attraction to data
        # actions minus repulsion from policy samples at the same states); w0 = attraction only.
        lam, *opts = arm.split('_l', 1)[1].split('_')
        f = f'--agent=agents/mmql.py --agent.assign=hungarian --agent.lam={lam}'
        for o in opts:
            k, v = re.match(r'([a-z]+)([0-9.]+)$', o).groups()
            if k == 'm':
                f += f' --agent.rep_m={v}'
            elif k == 'b':
                f += f' --agent.rep_block={v}'
            elif k == 'w':
                f += f' --agent.rep_w={v}'
            elif k == 'nn':  # extra partners among the k nearest other-episode states
                f += f' --agent.rep_knn={v}'
            elif k == 'cl':  # clipped repulsion samples + action-box penalty
                f += f' --agent.rep_clip={v}'
            elif k == 'mt':  # mt0: no matching, local-average anchor over the atom's own candidates
                f += f' --agent.rep_match={v}'
            elif k not in ('ax', 'bs', 'lr', 'aln'):
                raise ValueError(arm)
        return f
    if arm.startswith('ag_b'):
        # ag_b<beta>[_q<coef>][_k<K>][_m<m>][_iql1][_qm1][_ps1]: tilted debiased step (Variant B): SIR targets from data + K BC-flow samples
        # weighted by softmax(per-state standardized advantage / beta), on-state attraction - repulsion (+ box).
        beta, *opts = arm[4:].split('_')
        f = f'--agent=agents/mmql.py --agent.ag=1 --agent.ag_beta={beta} --agent.rep_clip=1'
        for o in opts:
            k, v = re.match(r'([a-z]+)([0-9.]+)$', o).groups()
            if k == 'q':
                f += f' --agent.q_coef={v}'
            elif k == 'k':
                f += f' --agent.ag_k={v}'
            elif k == 'm':
                f += f' --agent.ag_m={v}'
            elif k == 'iql':  # in-sample IQL critic (expectile 0.9), as in Advantage Guidance
                f += ' --agent.critic_type=iql'
            elif k == 'qm':  # clipped double-Q TD target (min over the 2 target critics)
                f += ' --agent.q_agg=min'
            elif k == 'ps':  # pessimistic candidate scoring (target critic, min over the ensemble)
                f += f' --agent.ag_pess={v}'
            elif k == 'sp':  # proposal: the policy (1), its EMA (2), joint one-step MMC model (3), pre-trained frozen (4)
                f += ' --agent.ag_prop=' + {'1': 'self', '2': 'ema', '3': 'mmc', '4': 'pre'}[v]
                if v == '3':  # debiased-step partners (m 4, 16 nearest other-episode states); pm / pnn override
                    f += ' --agent.rep_m=4 --agent.rep_knn=16'
                if v == '4':  # that model pre-trained once per dataset (bc_pre/<env>.pkl, --bc_pretrain), frozen
                    f += ' --agent.ag_prop_ckpt={BCPRE}'
            elif k == 'pl':  # mmc proposal: state-relaxation price lambda of its debiased step
                f += f' --agent.assign=hungarian --agent.lam={v}'
            elif k == 'pm':  # mmc proposal: partners per atom m
                f += f' --agent.rep_m={v}'
            elif k == 'pnn':  # mmc proposal: extra partners among the k nearest other-episode states
                f += f' --agent.rep_knn={v}'
            elif k == 'an':  # fixed target share of the data action
                f += f' --agent.ag_anchor={v}'
            elif k == 'pn':  # proposal temperature: candidates = proposal(s, c z)
                f += f' --agent.ag_prop_noise={v}'
            elif k == 'bv':  # behaviour-model variant, ckpt bc_pre/<env>_bv<v>.pkl (path set below)
                pass
            elif k == 'ct':  # re-centre the frozen proposal on a jointly trained conditional-mean regressor
                f += f' --agent.ag_center={v}'
            elif k not in ('ax', 'bs', 'lr', 'aln'):
                raise ValueError(arm)
        return f
    if arm.startswith('sk_l'):  # soft branch
        return f'--agent=agents/mmql.py --agent.assign=sinkhorn --agent.lam={arm[4:]}'
    raise ValueError(arm)


lines = []
for seed in args.seeds.split(','):
    for env in args.envs.split(','):
        m_task = re.match(r'(.+)-task(\d)$', env)  # <env>-task<k>: OGBench task k instead of the default task.
        if m_task:
            env_id, env_flags = ENVS[m_task.group(1)]
            env_id = env_id.replace('-singletask-v0', f'-singletask-task{m_task.group(2)}-v0')
        else:
            env_id, env_flags = ENVS[env]
        for arm in args.arms.split(','):
            m = re.search(r'_ax([0-9.]+)', arm)
            flags = env_flags
            if m:  # Scale the env's published alpha.
                a = float(re.search(r'--agent.alpha=([0-9.]+)', env_flags).group(1)) * float(m.group(1))
                flags = re.sub(r'--agent.alpha=[0-9.]+', f'--agent.alpha={a:g}', env_flags)
            # One pre-trained behaviour model per dataset: OGBench's <env>-task<k> share <env>'s dataset (rewards only differ).
            bv = re.search(r'_bv(\d+)', arm)  # pre-trained behaviour-model variant
            hc = re.search(r'_h(\d+)', arm)  # setting C: chunked actions need a behaviour model of chunks, bc_pre/<env>_h<H>.pkl
            af = arm_flags(arm).replace('{BCPRE}', f'{args.root}/bc_pre/{m_task.group(1) if m_task else env}'
                                        + (f'_bv{bv.group(1)}' if bv else '') + (f'_h{hc.group(1)}' if hc else '') + '.pkl')
            lines.append(f'python main.py {af} --env_name={env_id} {flags} --seed={seed} '
                         f'--offline_steps={args.steps} --run_group={arm} --save_dir={args.root}/{args.name}/{env}'
                         + (f' {args.extra}' if args.extra else ''))
with open(args.out, 'a') as f:
    f.write('\n'.join(lines) + '\n')
print(len(lines), 'jobs ->', args.out)
