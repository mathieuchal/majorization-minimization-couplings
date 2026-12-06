import os
import platform

import json
import pickle
import random
import time
import types

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import Dataset, ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import CsvLogger, get_exp_name, get_flag_dict, get_wandb_video, setup_wandb

FLAGS = flags.FLAGS

flags.DEFINE_string('run_group', 'Debug', 'Run group.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'cube-double-play-singletask-v0', 'Environment (dataset) name.')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('offline_steps', 1000000, 'Number of offline steps.')
flags.DEFINE_integer('online_steps', 0, 'Number of online steps.')
flags.DEFINE_integer('buffer_size', 2000000, 'Replay buffer size.')
flags.DEFINE_integer('log_interval', 5000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 1000000, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of evaluation episodes.')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')

flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')
flags.DEFINE_integer('balanced_sampling', 0, 'Whether to use balanced sampling for online fine-tuning.')

# Training diagnostics (MMQL only; they do not affect training).
flags.DEFINE_integer('probe', 0, 'Log policy / critic / target drift on a fixed probe set at every log step.')
flags.DEFINE_integer('ckpt_dense_interval', 0, 'Save actor (+ EMA actor) params every this many steps (0 = off).')
flags.DEFINE_integer('ckpt_dense_start', 0, 'First step of the dense actor checkpoints.')
flags.DEFINE_integer('ckpt_dense_end', 0, 'Last step of the dense actor checkpoints.')
# Behaviour-model pre-training (MMQL, agent.ag_prop = mmc): pre-train only the one-step MMC behaviour model actor_bc (no critic, no policy)
# and pickle its params to <save_dir>/actor_bc_<step>.pkl, loaded later by agent.ag_prop = pre / agent.ag_prop_ckpt.
flags.DEFINE_integer('bc_pretrain', 0, 'Train only actor_bc by the debiased MMC step (use with --eval_interval=0).')
flags.DEFINE_integer('bc_save_interval', 100000, 'bc_pretrain: save actor_bc params every this many steps (and at the end).')
# Setting C (as in Advantage Guidance): AG's sparse reward (its --sparse=True); action chunks are agent.horizon_length (mmql).
flags.DEFINE_integer('sparse', 0, '1: dataset rewards -> -1 where non-zero, else 0 (as Advantage Guidance --sparse).')

config_flags.DEFINE_config_file('agent', 'agents/fql.py', lock_config=False)


def main(_):
    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    setup_wandb(project='fql', group=FLAGS.run_group, name=exp_name)

    FLAGS.save_dir = os.path.join(FLAGS.save_dir, wandb.run.project, FLAGS.run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    # Make environment and datasets.
    config = FLAGS.agent
    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(FLAGS.env_name, frame_stack=FLAGS.frame_stack)
    if FLAGS.sparse:
        # AG's sparsify_dataset (advantage-guidance utils/datasets.py): changes scene and puzzle only, where OGBench's
        # default reward counts the unsolved subtasks; cube and antmaze rewards are already -1 / 0 (identity there).
        def sparsify(d):
            r = np.asarray(d['rewards'])
            return d.copy(add_or_replace=dict(rewards=np.where(r != 0.0, -1.0, 0.0).astype(r.dtype)))

        train_dataset = sparsify(train_dataset)
        val_dataset = sparsify(val_dataset) if val_dataset is not None else None
    if FLAGS.video_episodes > 0:
        assert 'singletask' in FLAGS.env_name, 'Rendering is currently only supported for OGBench environments.'
    if FLAGS.online_steps > 0:
        assert 'visual' not in FLAGS.env_name, 'Online fine-tuning is currently not supported for visual environments.'

    # Initialize agent.
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up datasets.
    train_dataset = Dataset.create(**train_dataset)
    if FLAGS.balanced_sampling:
        # Create a separate replay buffer so that we can sample from both the training dataset and the replay buffer.
        example_transition = {k: v[0] for k, v in train_dataset.items()}
        replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
    else:
        # Use the training dataset as the replay buffer.
        train_dataset = ReplayBuffer.create_from_initial_dataset(
            dict(train_dataset), size=max(FLAGS.buffer_size, train_dataset.size + 1)
        )
        replay_buffer = train_dataset
    # Set p_aug and frame_stack.
    for dataset in [train_dataset, val_dataset, replay_buffer]:
        if dataset is not None:
            dataset.p_aug = FLAGS.p_aug
            dataset.frame_stack = FLAGS.frame_stack
            if config['agent_name'] == 'rebrac':
                dataset.return_next_actions = True

    # Setting C: H-step action chunks (mmql): every batch holds chunks flattened to the 1-step layout (utils/datasets.py).
    H = int(config.get('horizon_length', 1)) if config['agent_name'] == 'mmql' else 1
    if H > 1:
        assert not config['pool'] and not FLAGS.probe and not FLAGS.balanced_sampling and FLAGS.online_steps == 0 \
            and FLAGS.frame_stack is None and FLAGS.p_aug is None, 'horizon_length > 1: offline, fresh batches, no probe'

    # Create agent.
    example_batch = train_dataset.sample(1) if H == 1 else train_dataset.sample_chunks(1, H, config['discount'])

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch['observations'],
        example_batch['actions'],
        config,
    )

    # MM-coupling persistent conditional pool (MMQL only).
    pool, pool_info = None, {}
    if config['agent_name'] == 'mmql' and config['pool']:
        from utils.mm_pool import PersistentPool

        pool = PersistentPool(train_dataset, example_batch['actions'].shape[-1], K=config['pool_k'],
                              block=config['pool_block'], refine_every=config['pool_refine'], seed=FLAGS.seed)
        pool_info = {k: 0.0 for k in ['pool/frac_changed', 'pool/frac_borrowed', 'pool/cost_gain', 'pool/refine_time', 'pool/nn_global']}
        if config.get('cost_cat', 0) or config.get('cost_sw', 0) or config.get('cost_z', 0.0) > 0:
            pool_info.update({k: 0.0 for k in ['pool/n_cat_dims', 'pool/sw_max', 'pool/cross_cat']})
        if config.get('pool_knn', 0) > 0:  # m-fold bank: own + other-episode neighbour targets per state
            from utils.mm_knn import cache_path, knn_other_episodes

            pool.knn = knn_other_episodes(train_dataset, config['pool_knn'], cache_path(FLAGS.env_name, config['pool_knn']))
            assert pool.knn.shape[0] == pool.N
            pool_info['pool/frac_cross'] = 0.0

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Debiased MMQL step: B (m - 1) fresh transitions complete the batch's own ones into Bm partners, drawn at random
    # or (rep_knn = k > 0) among the k nearest states of other episodes of each atom (atom-major order).
    rep_m = config.get('rep_m', 0) if config['agent_name'] == 'mmql' else 0
    knn = None
    if rep_m > 1 and config.get('rep_knn', 0) > 0:
        from utils.mm_knn import cache_path, knn_other_episodes

        knn = knn_other_episodes(train_dataset, config['rep_knn'], cache_path(FLAGS.env_name, config['rep_knn']))
        knn_rng = np.random.default_rng(FLAGS.seed + 7)

    def sample_batch(dataset):
        if H > 1:  # uniform over the valid chunk starts (a chunk never crosses an episode end)
            starts, _ = dataset.chunk_index(H)
            idxs = starts[np.random.randint(len(starts), size=config['batch_size'])]
            return add_partners(dataset, idxs, dataset.sample_chunks(0, H, config['discount'], idxs=idxs))
        idxs = dataset.get_random_idxs(config['batch_size'])
        return add_partners(dataset, idxs, dataset.sample(config['batch_size'], idxs=idxs))

    def add_partners(dataset, idxs, batch):
        if rep_m > 1:
            if knn is not None and dataset is train_dataset:
                pick = knn_rng.random((len(idxs), knn.shape[1])).argsort(1)[:, : rep_m - 1]
                pidx = np.take_along_axis(knn[idxs], pick, 1).reshape(-1)
                # H > 1: a neighbour too close to its episode end starts its chunk at the last valid start instead.
                xp = dataset.sample(0, idxs=pidx) if H == 1 else dataset.sample_chunks(0, H, config['discount'], idxs=pidx)
            elif H > 1:
                xp = dataset.sample_chunks(config['batch_size'] * (rep_m - 1), H, config['discount'])
            else:
                xp = dataset.sample(config['batch_size'] * (rep_m - 1))
            batch = dict(batch, xp_observations=xp['observations'], xp_actions=xp['actions'])
        return batch

    # Fixed probe set (diagnostics only): 1024 validation states with their data actions, policy noises and BC-flow noises.
    probe_set, probe_prev, probe_anchor = None, None, None
    if FLAGS.probe and config['agent_name'] == 'mmql':
        src = val_dataset if val_dataset is not None else train_dataset
        prng = np.random.default_rng(12345)
        pidx = prng.choice(src.size, 1024, replace=False)
        da = example_batch['actions'].shape[-1]
        probe_set = (np.asarray(src['observations'][pidx]), np.asarray(src['actions'][pidx]),
                     prng.standard_normal((1024, da)).astype(np.float32),
                     prng.standard_normal((1024, config['ag_k'], da)).astype(np.float32))
    PROBE_KEYS = ['q_data', 'q_gap', 'on_vs_ema', 'w_data', 'adv_pi', 'd_top', 'act_change', 'ema_change', 'q_change',
                  'top_switch', 'w_tv', 'act_change_50k', 'ema_change_50k', 'top_switch_50k']

    def rms(x):
        return float(np.sqrt(np.mean(np.sum(x ** 2, -1))))

    def probe_metrics(i):
        nonlocal probe_prev, probe_anchor
        po = {k: np.asarray(v) for k, v in agent.probe(*probe_set).items()}
        pm = {k: float('nan') for k in PROBE_KEYS}  # fixed CSV header: every key from the first log on
        pm['q_data'] = float(po['q_data'].mean())
        pm['q_gap'] = float((po['q_pi'] - po['q_data']).mean())
        if 'a_ema' in po:
            pm['on_vs_ema'] = rms(po['a_on'] - po['a_ema'])
        if 'w' in po:
            pm.update(w_data=float(po['w'][:, 0].mean()), adv_pi=float(po['adv_pi'].mean()), d_top=float(po['d_top'].mean()))
        for ref, sfx in ((probe_prev, ''), (probe_anchor, '_50k')):
            if ref is None:
                continue
            pm['act_change' + sfx] = rms(po['a_on'] - ref['a_on'])
            if 'a_ema' in po:
                pm['ema_change' + sfx] = rms(po['a_ema'] - ref['a_ema'])
            if 'top' in po:
                pm['top_switch' + sfx] = float(np.mean(po['top'] != ref['top']))
            if sfx == '':
                pm['q_change'] = float(np.sqrt(np.mean((po['q_data'] - ref['q_data']) ** 2)))
                if 'w' in po:
                    pm['w_tv'] = float(0.5 * np.abs(po['w'] - ref['w']).sum(1).mean())
        probe_prev = po
        if i % 50000 == 0:
            probe_anchor = po
        return {f'probe/{k}': v for k, v in pm.items()}

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    use_ema = config['agent_name'] == 'mmql' and config.get('actor_ema', 0.0) > 0
    ema_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval_ema.csv')) if use_ema else None
    first_time = time.time()
    last_time = time.time()

    step = 0
    done = True
    expl_metrics = dict()
    online_rng = jax.random.PRNGKey(FLAGS.seed)
    for i in tqdm.tqdm(range(1, FLAGS.offline_steps + FLAGS.online_steps + 1), smoothing=0.1, dynamic_ncols=True):
        if i <= FLAGS.offline_steps:
            # Offline RL.
            if pool is not None:
                if i > 1 and (i - 1) % pool.refine_every == 0:
                    pool_info = pool.refine(agent)
                batch = pool.sample(config['batch_size'])
                if config.get('rep_hyb', 0.0) > 0:  # hybrid: debiased partners at the bank batch's states
                    batch = add_partners(train_dataset, pool.last_idxs, batch)
            else:
                batch = sample_batch(train_dataset)

            if FLAGS.bc_pretrain:
                agent, update_info = agent.bc_update(batch)
            elif config['agent_name'] == 'rebrac':
                agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0))
            else:
                agent, update_info = agent.update(batch)
        else:
            # Online fine-tuning.
            online_rng, key = jax.random.split(online_rng)

            if done:
                step = 0
                ob, _ = env.reset()

            action = agent.sample_actions(observations=ob, temperature=1, seed=key)
            action = np.array(action)

            next_ob, reward, terminated, truncated, info = env.step(action.copy())
            done = terminated or truncated

            if 'antmaze' in FLAGS.env_name and (
                'diverse' in FLAGS.env_name or 'play' in FLAGS.env_name or 'umaze' in FLAGS.env_name
            ):
                # Adjust reward for D4RL antmaze.
                reward = reward - 1.0

            replay_buffer.add_transition(
                dict(
                    observations=ob,
                    actions=action,
                    rewards=reward,
                    terminals=float(done),
                    masks=1.0 - terminated,
                    next_observations=next_ob,
                )
            )
            ob = next_ob

            if done:
                expl_metrics = {f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()}

            step += 1

            # Update agent.
            if FLAGS.balanced_sampling:
                # Half-and-half sampling from the training dataset and the replay buffer.
                dataset_batch = train_dataset.sample(config['batch_size'] // 2)
                replay_batch = replay_buffer.sample(config['batch_size'] // 2)
                batch = {k: np.concatenate([dataset_batch[k], replay_batch[k]], axis=0) for k in dataset_batch}
            else:
                batch = replay_buffer.sample(config['batch_size'])

            if config['agent_name'] == 'rebrac':
                agent, update_info = agent.update(batch, full_update=(i % config['actor_freq'] == 0))
            else:
                agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            if val_dataset is not None:
                val_batch = sample_batch(val_dataset)
                if FLAGS.bc_pretrain:
                    val_info = agent.bc_eval(val_batch, jax.random.PRNGKey(i))
                else:
                    _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f'validation/{k}': v for k, v in val_info.items()})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(expl_metrics)
            train_metrics.update(pool_info)
            if probe_set is not None:
                train_metrics.update(probe_metrics(i))
            last_time = time.time()
            wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if FLAGS.eval_interval != 0 and (i == 1 or i % FLAGS.eval_interval == 0):
            renders = []
            eval_metrics = {}
            eval_info, trajs, cur_renders = evaluate(
                agent=agent,
                env=eval_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            renders.extend(cur_renders)
            for k, v in eval_info.items():
                eval_metrics[f'evaluation/{k}'] = v

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video

            wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

            if use_ema and i > 1:  # same protocol, EMA copy of the actor (no training effect)
                ema_info, _, _ = evaluate(agent=types.SimpleNamespace(sample_actions=agent.sample_actions_ema),
                                          env=eval_env, config=config, num_eval_episodes=FLAGS.eval_episodes,
                                          num_video_episodes=0, video_frame_skip=FLAGS.video_frame_skip)
                ema_logger.log({f'evaluation/{k}': v for k, v in ema_info.items()}, step=i)

        # Dense actor checkpoints (diagnostics only): online + EMA actor params only.
        if FLAGS.ckpt_dense_interval and FLAGS.ckpt_dense_start <= i <= FLAGS.ckpt_dense_end \
                and i % FLAGS.ckpt_dense_interval == 0:
            p = agent.network.params
            dense = {'actor': jax.device_get(p['modules_actor_onestep_flow'])}
            if 'modules_ema_actor' in p:
                dense['ema'] = jax.device_get(p['modules_ema_actor'])
            os.makedirs(os.path.join(FLAGS.save_dir, 'dense'), exist_ok=True)
            with open(os.path.join(FLAGS.save_dir, 'dense', f'actor_{i}.pkl'), 'wb') as f:
                pickle.dump(dense, f)

        # Pre-trained behaviour model: written to a temp file then renamed, so readers never see a partial one.
        if FLAGS.bc_pretrain and (i % FLAGS.bc_save_interval == 0 or i == FLAGS.offline_steps):
            path = os.path.join(FLAGS.save_dir, f'actor_bc_{i}.pkl')
            with open(path + '.tmp', 'wb') as f:
                pickle.dump(jax.device_get(agent.network.params['modules_actor_bc']), f)
            os.replace(path + '.tmp', path)

        # Save agent.
        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)
