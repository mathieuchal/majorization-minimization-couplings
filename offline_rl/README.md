# Offline RL on OGBench (MMC policies)

Code for the offline reinforcement learning experiments of the paper (Sec. 6.3 "Offline reinforcement learning",
App. N; Fig. 8, Tables 17-19): one-step policies trained by MMC on four OGBench datasets (20 tasks), compared with
Flow Q-learning (FQL) and Advantage Guidance (AG).

* **Behavior model** `T_b(s, z)` (Sec. 6.3.2, eqs. 24-25): one-step conditional generator fitted to the data by the
  debiased MMC step with capacity-`m` plans and a state price `lambda`; pre-trained once per dataset and frozen.
* **Policy** `T_theta(s, z)` (Sec. 6.3.3, eqs. 26-27): fitted state by state, by the debiased step, to `m` targets
  resampled from the data action and `K` proposals of `T_b` tilted by the standardized advantage, plus FQL's
  policy-gradient term. An action is one network call.
* Two settings of the action / reward interface: **S** (single actions, OGBench's default reward) and **C** (AG's
  setting: 5-step open-loop action chunks, sparse reward). Each method is reported in its better setting per dataset.

Everything needed to rerun the paper's runs and to rebuild its tables and figure from their outputs is here; the
per-run scores of the paper's runs are in `results/`, so the tables and the figure can be rebuilt without training.

## Layout

```
offline_rl/
  mmc_fql/            fork of FQL (github.com/seohongpark/fql @ e8cd16e, MIT, LICENSE kept) with the MMC agent
    main.py             FQL's training script + behavior-model pre-training, action chunks, sparse reward, EMA eval
    agents/mmql.py      MMC agent (tilted debiased policy step, behavior model, re-centred proposal, persistent MMC)
    utils/mm_ops.py     exact plans: per-state permutation enumeration (m = 4), capacity-m network simplex (POT)
    utils/mm_knn.py     16 nearest states of other episodes (partners of the behavior model), cached per task
    utils/mm_pool.py    persistent conditional assignments (persistent MMC rows of Table 18)
    agents/fql.py ...   unchanged FQL files (FQL baseline = agents/fql.py)
  configs/            one script per reported setting / arm; configs/jobs/<config>.txt = the exact command lines
  scripts/            make_jobs.py (arm name -> flags), queue_worker.sh, launch.sh, link_behavior_models.sh, setup_ag.sh
  analysis/           run outputs -> results/*.json -> tables (printed) and Fig. 8
  results/            per-task, per-seed scores of the paper's runs and the printed table numbers (paper_numbers.txt)
  requirements.txt    key package pins; requirements-freeze.txt = full `pip freeze` of the paper's environment
```

## Install

MMC and FQL (one environment, the one of every MMC / FQL run of the paper: Python 3.10.12, CUDA 12, jax 0.6.2,
flax 0.10.7, ogbench 1.1.0, mujoco 3.16.0, POT 0.9.5):

```bash
cd offline_rl
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or requirements-freeze.txt for the exact environment
sudo apt install libegl1 libegl-mesa0    # MuJoCo rendering (MUJOCO_GL=egl, set by the queue worker)
```

Advantage Guidance (official code, its own environment from its `uv.lock`: Python 3.11, jax 0.10.1, ogbench 1.2.1;
needs `uv`, the paper's runs used uv 0.13.10):

```bash
bash scripts/setup_ag.sh                 # clones github.com/zhouzypaul/advantage-guidance @ f110819 into third_party/, uv sync
```

No patch is applied to AG: all AG runs used the unmodified checkout, configured by command-line flags only.

## Datasets

OGBench datasets (`cube-single-play`, `scene-play`, `puzzle-3x3-play`, `antmaze-large-navigate`, about 1M transitions
each) are downloaded to `~/.ogbench/data` on first use. Download them once before starting parallel workers
(concurrent first downloads race), and precompute the neighbor index used by the behavior-model pre-training:

```bash
cd mmc_fql
for d in cube-single-play scene-play puzzle-3x3-play antmaze-large-navigate; do
  python -m utils.mm_knn $d-singletask-v0 16      # downloads the dataset, writes knn_cache/<task>_k16.npy
done
cd ../third_party/advantage-guidance && for d in cube-single-play scene-play puzzle-3x3-play antmaze-large-navigate; do
  .venv/bin/python -c "import ogbench; ogbench.make_env_and_datasets('$d-singletask-v0')"; done
```

The neighbor cache directory can be moved with `MMC_KNN_CACHE` (default: `knn_cache/` in the working directory,
`mmc_fql/`). The five tasks of a dataset share its data and differ only in the reward; `<dataset>` alone denotes its
default task (cube and scene: task 2, puzzle: task 4, antmaze: task 1).

## Running

Each `configs/<config>.sh` writes `configs/jobs/<config>.txt` (already committed), one command per run. The lines
contain the literal `${RUNS}` (results root, default `offline_rl/runs`), expanded by the queue worker.

```bash
# 1. behavior models (seed 0, one per dataset and setting), then link them where the MMC runs load them
bash scripts/launch.sh bc_pretrain_S 1 0,1,2,3
bash scripts/launch.sh bc_pretrain_C 1 0,1,2,3
bash scripts/link_behavior_models.sh                       # -> runs/bc_pre/<dataset>.pkl, <dataset>_h5.pkl
# 2. MMC, FQL (run from mmc_fql/)
for c in mmc_S mmc_C mmc_S_cosine_no_recentring mmc_S_recentring_cosine mmc_S_bcflow_proposal \
         fql_matched_gamma fql_published persistent_mmc; do bash scripts/launch.sh $c 2 0,1,2,3; done
# 3. AG (run from the AG checkout)
for c in ag_S ag_C ag_chunks_default_reward ag_own_setting; do
  bash scripts/launch.sh $c 2 0,1,2,3 third_party/advantage-guidance; done
```

`launch.sh <config> <workers per GPU> <GPUs> [repo]` copies the job list to `runs/queues/` and starts pull-based
workers (`scripts/queue_worker.sh`); jobs log to `runs/queues/<config>.txt.d/`. Workers inherit the shell's
environment: activate the MMC virtualenv first (or set `VENV=<path>`); AG lines call the checkout's own `.venv`.
The behavior models must be linked (step 1) before the MMC runs of step 2 start. A single run can also be started by
hand, e.g. the first line of `mmc_S`:
`cd mmc_fql && export RUNS=$PWD/../runs && bash -c "$(sed -n 1p ../configs/jobs/mmc_S.txt)"`.

Outputs: `runs/<config>/<task>/fql/<arm>/sd<seed>_<time>/{flags.json, train.csv, eval.csv, eval_ema.csv}` (MMC, FQL;
`eval_ema.csv` = moving-average actor) and `runs/<config>/<dataset>/advantage-guidance/<group>/<run>/eval.csv` (AG,
one success column per guidance weight).

## Paper result -> config -> command

Protocol for every run: 1e6 gradient steps, batch 256, evaluation every 1e5 steps on 50 episodes; the score of a run
is its success rate averaged over the evaluations at 8e5, 9e5 and 1e6 steps. MMC: evaluation seeds 2-4 (tuning seeds
0-1 where stated), online actor (moving-average actor in brackets in the tables). FQL: seeds 0-2. AG: seeds 0-4.

| Paper result | Configs (runs) | Analysis |
|---|---|---|
| Behavior model `T_b` (S / C) used by every MMC run | `bc_pretrain_S`, `bc_pretrain_C` (seed 0, 5e5 steps) | (no score) |
| Fig. 8, Table 17, Table 19, headline numbers (MMC 87.9 in S, 68.2 in C, 90.2 reported; FQL 81.9; AG 44.1 in S, 76.8 in C, 79.1 reported, 81.5 at the best weight; default tasks 96.1 / 85.8 / 91.3; abstract 90.2) | `mmc_S`, `mmc_C`, `fql_matched_gamma`, `fql_published`, `ag_S`, `ag_C` | `collect_mmc_fql.py`, `collect_ag.py`, `rl_best_setting.py`, `fig_rl_bars.py` |
| Table 18 rows MMC reported / S / C, FQL matched gamma / published, AG reported / S / C | same as above | `rl_best_setting.py` |
| Table 18 row "tuning seeds" | `mmc_S` (seeds 0-1, default tasks) | `collect_ablations.py` |
| Table 18 row "cosine lr, no re-centring"; App. N "Re-centered proposal": 89.1 -> 96.4 (task 2), 59.3 -> 84.2 (task 3), 82.0 -> 91.0 (task 3, tuning seeds) | `mmc_S_cosine_no_recentring`, `mmc_S_recentring_cosine`, `mmc_S` | `collect_ablations.py` |
| Table 18 row "same, BC-flow proposal"; App. N "A one-step behavior model is enough" (94.4 -> 94.9, cube +5.6, scene +6.2) | `mmc_S_bcflow_proposal` (+ the cosine row) | `collect_ablations.py` |
| Table 18 rows "Persistent MMC, matched gamma" / "gamma 0.99" | `persistent_mmc` | `collect_ablations.py` |
| FQL at gamma 0.99 on puzzle task 4: 13.8 vs 76.9 (Sec. 6.3.4) | `fql_published`, `fql_matched_gamma` | `rl_best_setting.py` |
| App. N "Advantage guidance": 49.4 on puzzle task 4 in AG's own protocol (published 63.0) | `ag_own_setting` | `collect_ag.py` |
| App. N "Advantage guidance": chunks with the default reward stay <= 10.3% on puzzle tasks 2-5 / scene tasks 4-5 | `ag_chunks_default_reward` | `rl_best_setting.py` |
| App. N "Advantage guidance": AG in S on puzzle tasks 2-5 at every guidance weight | `ag_S` | `rl_best_setting.py` |
| Rows "AG, published" (Tables 18, 19) and FQL in C as reported by AG | none (values from the AG paper) | `results/ag_published_table5.json` |

What each config runs (all flags are in `configs/jobs/<config>.txt`; arm-name tokens are documented in
`scripts/make_jobs.py`):

| Config | Runs | Content |
|---|---|---|
| `bc_pretrain_S` / `bc_pretrain_C` | 4 / 4 | `T_b` per dataset: n = 64, m = 4 partners among the 16 nearest other-episode states, lambda 0.01 (antmaze 0.1), cosine lr, 5e5 steps; C: on 5-step chunks |
| `mmc_S` | 68 | 20 tasks x seeds 2-4 + default tasks x seeds 0-1. K = 7, beta = 1, m = 4, kappa = 1, clipped double-Q target, pessimistic scores, EMA actor 1e-4; cube: gamma 0.995, cosine lr; scene: gamma 0.995, constant lr, re-centred proposal; puzzle: gamma 0.995, cosine lr, actor layer norm; antmaze: gamma 0.99, constant lr |
| `mmc_C` | 60 | the `mmc_S` recipe of each dataset + 5-step chunks (+ sparse reward on scene / puzzle), `T_b` of `bc_pretrain_C`, seeds 2-4 |
| `mmc_S_cosine_no_recentring` | 11 | scene (tasks 2, 3) and antmaze (task 1) with cosine lr and no re-centring |
| `mmc_S_recentring_cosine` | 2 | scene task 3, re-centred proposal with cosine lr, seeds 0-1 |
| `mmc_S_bcflow_proposal` | 12 | default tasks, FQL's BC flow as the proposal (cosine lr, no re-centring), seeds 2-4 |
| `fql_published` | 60 | official FQL configuration (gamma 0.99), 20 tasks x seeds 0-2 |
| `fql_matched_gamma` | 45 | FQL at gamma 0.995 on cube / scene / puzzle, seeds 0-2 (antmaze: `fql_published`) |
| `persistent_mmc` | 29 | default tasks; gamma 0.99 seeds 0-4, gamma 0.995 seeds 2-4 |
| `ag_S` | 100 | AG, single actions, 1-step TD, default reward, our discount, 20 tasks x seeds 0-4 |
| `ag_C` | 100 | AG, 5-step chunks, sparse reward (identity on cube / antmaze), our discount, 20 tasks x seeds 0-4 |
| `ag_chunks_default_reward` | 20 | AG, 5-step chunks, default reward, scene / puzzle x seeds 0-1 |
| `ag_own_setting` | 2 | AG's published protocol (gamma 0.99, 5e5 steps, 30 episodes), puzzle task 4 x seeds 0-1 |

Paper symbol -> code (`agents/mmql.py` config, `main.py` flags): `alpha` -> `alpha` (FQL's per-dataset value);
`kappa` (policy-gradient weight, eq. 27) -> `q_coef` (the config key `kappa` belongs to an unused research branch);
`beta` -> `ag_beta`; `K` -> `ag_k`; `m` -> `ag_m` (policy) and `rep_m` (behavior model); `n` -> `rep_block`; 16 neighbors -> `rep_knn`; `lambda` -> `lam` (with `lam_scale='nn'`);
`delta` -> `ag_delta`; pessimistic scores -> `ag_pess`; clipped double-Q target -> `q_agg='min'`; frozen `T_b` ->
`ag_prop='pre'` + `ag_prop_ckpt`; re-centring (eq. 34) -> `ag_center`; EMA actor -> `actor_ema`; chunk length ->
`horizon_length`; sparse reward -> `--sparse`; pre-training -> `--bc_pretrain`. The squared distances of the plans and
the losses are per-dimension means (`utils/mm_ops.sqdist`, `jnp.mean`), as FQL's losses. In this convention eq. 24
reads `|clip(x_i) - u_j|^2 / d_a + lambda |e(s_i) - e(s_j)|^2 / d_nn` (d_a: action dimension, 5 x d_a with chunks),
and the values of `lambda` given in the paper (0.01, 0.1 on antmaze) are those of `lam`. `--probe=1` (arm token `_pr1`)
only logs diagnostics.

## Regenerating the tables and the figure

From the stored per-run scores (no training needed):

```bash
python analysis/rl_best_setting.py      # Tables 17 and 19, Table 18 (MMC / FQL / AG rows), AG numbers of the text
python analysis/fig_rl_bars.py          # Fig. 8 -> results/fig_rl_bars.pdf (+ .png)
```

From new runs (rewrites `results/*.json`):

```bash
python analysis/collect_mmc_fql.py      # -> results/mmc_fql_S.json, results/mmc_C.json
python analysis/collect_ag.py           # -> results/ag_{S,C,chunks_default_reward,own_setting}.json
python analysis/collect_ablations.py    # -> results/mmc_ablations.json (other rows of Table 18, re-centring numbers)
python analysis/rl_best_setting.py && python analysis/fig_rl_bars.py
```

All scripts take `--runs` (default `$RUNS` or `offline_rl/runs`) and `--out` / `--results` (default `results/`).
`results/paper_numbers.txt` is their printed output on the paper's runs. Run on those runs, this pipeline reproduces
the per-task scores behind the paper exactly and Fig. 8 pixel for pixel; new runs will differ within seed noise
(GPU nondeterminism).

Notes on the printed numbers: Table 18 gives the antmaze cell of "Persistent MMC, matched gamma" as the 5-seed
gamma-0.99 value (95.6), as `collect_ablations.py` does (seeds 2-4 alone: 95.1, also printed). A few printed values
differ from the paper's by 0.1 because the paper averaged rounded values (e.g. mean of the "cosine lr, no re-centring"
row: 94.3 here, 94.4 in the paper).

## Hardware and runtime

All runs used NVIDIA RTX A6000 GPUs (48 GB), on machines with 2 or 4 of them and 5-8 concurrent jobs per GPU
(`XLA_PYTHON_CLIENT_MEM_FRACTION=0.08`, 2 CPU threads per job). Wall-clock time per run under that load: MMC in S
3-4 h, MMC in C about 4.5 h, FQL about 3 h, persistent MMC about 2 h, AG 6-8 h (8 guidance weights evaluated at every
evaluation); behavior-model pre-training 3.5 h (S) and 4.5 h (C), dominated by the exact capacity-m plans solved on
the CPU (POT). Run alone, an MMC training step costs 4.3-4.9 ms (App. N). 517 runs in total.

## Upstream code and licenses

* FQL, github.com/seohongpark/fql, commit `e8cd16eb490332924dfa2492097219f181765933`, MIT (`mmc_fql/LICENSE`).
  Modified: `main.py`, `agents/__init__.py` (registers the MMC agent), `utils/datasets.py` (action chunks),
  `utils/evaluation.py` (open-loop chunk execution), `utils/log_utils.py` (wandb mode from `WANDB_MODE`). Added:
  `agents/mmql.py`, `utils/mm_ops.py`, `utils/mm_knn.py`, `utils/mm_pool.py`. Not copied: FQL's README, image asset,
  requirements and pyproject files.
* Advantage Guidance, github.com/zhouzypaul/advantage-guidance, commit `f110819f7942511339c28fbdc0f468c2f1f39074`,
  MIT; cloned by `scripts/setup_ag.sh`, not vendored, not patched.
* OGBench datasets and environments (ogbench 1.1.0 for MMC / FQL, 1.2.1 in AG's environment).

## Changes from the research code

* `mmc_fql/` is the final state of the research fork, which ran every MMC and FQL run of the paper (later changes
  only added options whose defaults leave earlier runs unchanged; the `flags.json` of every paper run was checked
  against this code). Edits: `utils/mm_knn.py` reads its cache directory from `MMC_KNN_CACHE` (default `knn_cache`,
  relative) instead of a fixed home-directory path; comments, docstrings and one assertion message no longer refer to
  internal experiment labels or notes (checked: the syntax trees are identical up to docstrings and assertion
  messages). `agents/mmql.py` keeps research options that no paper config uses (fresh-batch Hungarian / Sinkhorn
  minimize steps, AWR tilt, teachers, IQL critic, Q drift, teacher-free proposals, proposal temperature, pool
  variants): they are separate branches switched off by default, kept so that the code path of every paper run is
  unchanged. The persistent-MMC runs at gamma 0.99 were made with an earlier revision of the same fork; their
  configurations are reproduced by these flags.
* `scripts/make_jobs.py`: the research job generator with its arm-name translation unchanged; `--phase` renamed
  `--name`, the pilot defaults of `--arms/--envs/--out` removed, results root written as `${RUNS}`, comments updated.
  The 517 lines of `configs/jobs/` match the logged command lines of the paper's runs flag for flag (up to the results
  root and run-directory names).
* `configs/*.sh` replace the research per-phase job generators: runs of several research phases that back one
  reported setting are grouped in one config, and run directories are named after the configs.
* `scripts/queue_worker.sh`: same queue loop; the virtualenv is taken from `VENV` instead of a fixed home-directory
  path, the default repository is `mmc_fql/`, and `RUNS` is exported for the job lines. `launch.sh`,
  `link_behavior_models.sh` and `setup_ag.sh` replace the research launch chains (same steps: worker start,
  `actor_bc_500000.pkl` -> `bc_pre/<dataset>[_h5].pkl`, AG checkout at the pinned commit).
* `analysis/`: `collect_mmc_fql.py` merges the research per-table scripts (same scoring and run selection) with run
  roots as arguments, storing seed -> score maps; `collect_ag.py` is the research AG export (same scoring), one file
  per config; `rl_best_setting.py` and `fig_rl_bars.py` read the new file names, label the settings S / C, and
  write to `results/`; `collect_ablations.py` is new: it computes the remaining Table 18 rows and the re-centring
  numbers from the same CSVs with the same rule (the research computed them ad hoc).
* Not included: diagnostic and forensics scripts and the research phases that no reported number uses. The few
  diagnostic measurements quoted in App. N ("Re-centered proposal": gripper-to-cube distances at grasp, spread of
  `T_b` under a binding state price) come from such scripts and are not reproduced here.
