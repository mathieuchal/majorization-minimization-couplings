# Time-series generation (Diffusion-TS benchmark)

Code for the time-series experiments of *Generative Couplings via Majorization–Minimization* (MMC): Section 6.2
("Time-series generation with flow maps": `tab:ts`, `fig:ts-flow`) and Appendix M ("Time-series generation":
`tab:ts-few`, `tab:ts-ablation`, `tab:ts-corr`, `tab:ts-snap`, `tab:ts-long` and the numbers quoted in its text).

All models use the Diffusion-TS transformer, data pipeline and metric code
([Y-debug-sys/Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS), MIT license), which `setup.sh` clones at a
pinned commit. Our code trains flow maps (OT-CFM, I-CFM, ReFlow, MMC) and one-step maps (MMC with the debiased
Majorize step, distillation, mini-batch MM) on the benchmark's training windows and scores them with the official
discriminative, Context-FID and correlational metrics.

## Layout

```
time_series/
  setup.sh                  clone Diffusion-TS @ 566307e + apply upstream/ overlay (optionally create .venv)
  requirements.txt          pinned direct dependencies (requirements-lock.txt: the full research venv)
  upstream/                 overlay on Diffusion-TS: a 2-line torch>=2.6 patch, Config/energy_128.yaml, and the
                            Diffusion-TS MIT license (LICENSE-Diffusion-TS) that covers these two files
  src/
    ts_mm.py                training and sampling of every model (flows, one-step maps), Minimize-step diagnostics
    ts_eval.py              official Diffusion-TS metrics (disc, pred, Context-FID, corr), 5 iterations each
    quantize.py             snapping of the discrete Energy channels (lights, Appliances) to their observed levels
    ts_ssl.py               SimCLR-type 1-D encoder (feature space of "One-step MM (features)")
    prepare_data.py         writes the training windows read by the three scripts above
  configs/                  one script per reported arm, with the exact command lines (see the table below)
    tab_ts/  appendix/  long/  diffusion_ts/  diagnostics/
  scripts/
    common.sh               shared steps of the configs (train, ada95 draws, evaluation, snapping)
    make_jobs.py            job list of one paper item;  queue_worker.sh: pull-based GPU queue
    prepare_data.sh         all training-window files of the paper
  analysis/
    collect.py              runs/ -> results/ (metrics of every evaluated set, plan statistics, timings)
    tables.py               results/ -> every table and number of the paper (LaTeX rows)
    extract_fig_samples.py, make_fig_ts_flow_samples.py   fig:ts-flow
    roughness.py            second-difference statistic of the "Samples" paragraph
  results/                  the research runs' summaries (inputs of tables.py)
```

## Installation

Tested with Python 3.10.12, PyTorch 2.7.0 (CUDA 12.6 wheels), TensorFlow 2.19.0 + tf-keras 2.19.0 (CPU, for the
TimeGAN-style discriminative/predictive scores), torchdiffeq 0.2.4 and POT 0.9.7.post1, on NVIDIA RTX A6000 GPUs.

```bash
cd time_series
SETUP_VENV=1 bash setup.sh          # clones Diffusion-TS into third_party/ and installs requirements.txt into .venv
source .venv/bin/activate
```

`setup.sh` clones `https://github.com/Y-debug-sys/Diffusion-TS.git` at commit
`566307e6cf2d8095e58de4c6e3a6ae965b69b5b5` and applies the overlay of `upstream/`:
`diffusion_ts_solver_torch27.patch` (adds `weights_only=False` to the two `torch.load` calls of
`engine/solver.py`, needed to sample from the official checkpoints with torch >= 2.6) and `Config/energy_128.yaml`
(the Energy configuration with `seq_length`/`window` 128, used only for the Diffusion-TS reproduction at L = 128).
Set `DIFFUSION_TS_DIR` to use a clone elsewhere; all scripts read it (default `time_series/third_party/Diffusion-TS`).

## Data

1. Download `dataset.zip` from the Google Drive link of the Diffusion-TS README and unzip it into
   `third_party/Diffusion-TS/Data/` (it contains `datasets/{stock_data.csv, ETTh.csv, energy_data.csv, fMRI/}`).
   Sines and MuJoCo are simulated by the Diffusion-TS dataset classes (MuJoCo needs `dm_control`).
2. `bash scripts/prepare_data.sh` writes `third_party/Diffusion-TS/OUTPUT/<data>[_<L>]/samples/<stem>_<L>_train.npy`
   for the six datasets at L = 24 and ETTh/Energy at L = 64, 128, 256: all stride-1 windows, min-max scaled per
   channel, in [0, 1], exactly as the official code saves its training set. Models are trained on these windows
   (mapped to [-1, 1]) and every generated set (same size as the training set) is compared with them.

## Runs, names and sample sets

Every config writes to `runs/<group>/<data>[_L<L>]/<arm>_s<seed>/` (relative to `time_series/`, or `$RUNS`), with the
run-group and arm names of the research runs, which `analysis/` reads:

| group / arm | paper name |
|---|---|
| `p1/otcfm`, `p1/icfm`, `p1/reflow` | OT-CFM, I-CFM, ReFlow (OT-CFM teacher) |
| `pilot/b2048e5a` | **MMC (flow map)**: fresh noise, blocks of 2048, Euler-5 endpoints, async build |
| `repconf/mmrep_n256k4` | **MMC (one step)**: debiased Majorize step, n = 256, m = 4 |
| `p1/mmflow`, `p2k1/mmflow_k1dec`, `p2k8/mmflow_k8dec` | MM, frozen n_z = 1 / MM, n_z = 1 / MM, n_z = 8 (persistent noise bank) |
| `p1/distill`, `p1/mm_none`, `p1/mm_ssl`, `p1/drift_none` | Distillation, One-step MM (l2), One-step MM (features), One-step drift |
| `conf/fresh256a`, `pilot/b2048a`, `pilot/b256e5a` | MMC with blocks 256 / Euler-20, 2048 / Euler-20, 256 / Euler-5 |
| `p1/diffts`, `edev/energy_L128/diffts` | our one-seed run of the official Diffusion-TS (L = 24, Energy L = 128) |
| `long/<d>_L<L>/*`, `elong/*`, `edev/*` | long windows (25k-step default budget), Energy at 50k steps, Energy L = 128 development runs |

`q_<group>/` holds the same sets with the discrete Energy channels snapped (`src/quantize.py`). Sample sets inside a
run folder: `fake_nfe<k>.npy` = k Euler steps (written at the end of training); `fake_nfe-3.npy`, `fake_nfe-4.npy` =
two independent draws of the accurate sampler ("ada95": dopri5, rtol = atol = 1e-5, to t = 0.95, then the
x-prediction) with evaluation noise seeded by `seed + 1000003` / `seed + 2000003`; `fake_nfe-1.npy` = the research
code's first ada95 draw (see "Evaluation-noise overlap" below); `fake_1s_d3/d4.npy` = the two one-step MMC draws.
Each `<set>.npy.metrics.json` holds the metrics of that set.

## Paper result -> config -> command

Run every command from `time_series/`. A config runs one model end to end (training, sampling, evaluation, Energy
snapping) and skips the steps whose outputs exist. `python scripts/make_jobs.py <item> > jobs.txt` lists all the
(config, dataset, seed) jobs of an item with the paper's seeds; run them with a few workers per GPU, e.g.
`for w in 0 1 2 3; do bash scripts/queue_worker.sh jobs.txt 0 $w & done`.

| Paper result | Config(s) (arguments) | Seeds | Job list |
|---|---|---|---|
| `tab:ts` OT-CFM, ReFlow, MMC (flow map), MMC (one step); `tab:ts-corr` (+ I-CFM) | `configs/tab_ts/{otcfm,reflow,mmc_flow_map,mmc_one_step,icfm}.sh <data> <seed>` | 0-4 | `make_jobs.py tab_ts` |
| `tab:ts` TimeGAN, Diffusion-TS; `tab:ts-corr` published rows; `tab:ts-long` Diffusion-TS | published values of the Diffusion-TS paper (constants in `analysis/tables.py`) | | |
| `fig:ts-flow` | `configs/tab_ts/mmc_flow_map.sh <data> 0` (set -3), then `analysis/extract_fig_samples.py`, `analysis/make_fig_ts_flow_samples.py` (the extraction also reads `mmc_one_step.sh <data> 0`) | 0 | `make_jobs.py tab_ts` |
| `tab:ts-few` 4 steps / 1 step: OT-CFM, ReFlow | `configs/tab_ts/{otcfm,reflow}.sh` (sets nfe4, nfe1) | 0-2 | `make_jobs.py tab_ts` |
| `tab:ts-few`: Distillation, One-step MM (l2), One-step MM (features), One-step drift | `configs/appendix/{distillation,onestep_mm_l2,onestep_mm_features,onestep_drift}.sh <data> <seed>` | 0-2 | `make_jobs.py appendix` |
| `tab:ts-few`, `tab:ts-ablation`, `tab:ts-snap`: MM frozen n_z=1, n_z=1, n_z=8 | `configs/appendix/mm_bank_{frozen_nz1,decoupled_nz1,decoupled_nz8}.sh <data> <seed>` | 0-2 | `make_jobs.py appendix` |
| `tab:ts-snap`: I-CFM, OT-CFM, ReFlow | `configs/tab_ts/{icfm,otcfm,reflow}.sh energy <seed>` (snapped set -1) | 0-2 | `make_jobs.py tab_ts` |
| `tab:ts-snap` Diffusion-TS; Diffusion-TS re-run (.008/.103/.082/.022/.126/.183); Energy .126 -> .131 (L = 24) and .174 -> .299 (L = 128) | `configs/diffusion_ts/official.sh <name>` then `configs/diffusion_ts/evaluate.sh <name>` | 1 run | `make_jobs.py diffusion_ts` |
| app:ts "MMC with fresh noise": MMC vs the persistent pool (n_z = 8, decoupled; 5 seeds) | `configs/appendix/mm_bank_decoupled_nz8.sh <data> <seed>` (sets -3/-4) | 0-4 | `make_jobs.py appendix` |
| app:ts "Endpoint solver and block size": blocks 256 / Euler-20 (5 seeds), 2x2 pilot (2 seeds) | `configs/appendix/mmc_block256_euler20.sh`, `mmc_block2048_euler20.sh`, `mmc_block256_euler5.sh` `<data> <seed>` | 0-4 / 0-1 | `make_jobs.py block_size` |
| same paragraph: plan regret of Euler-k / dopri5 endpoints, matched cost per block size, LSAP time | `configs/diagnostics/endpoint_solvers.sh <data>` (on `mmc_block256_euler20.sh <data> 0`) | 0 | by hand |
| app:ts "Wall-clock" and the 1.0-1.5x of sec:exp-ts | `BENCH=bench_plan configs/diagnostics/wallclock.sh <gpu> otcfm a256 a256e5 a2048e5`; `BENCH=bench_plan_1129 ... otcfm a256 a2048 a2048e5` | 0 | by hand, idle GPU |
| app:ts "Sampling": fMRI OT-CFM .065 (Euler-100) / .338 (to t = .999) / .061 (to t = .95); sampler NFE | `configs/diagnostics/sampler_end_time.sh` (on `otcfm.sh fmri 0`); NFE from `ode_nfe*.json` | 0 | by hand |
| app:ts "One-step MMC": raw / snapped Energy, attraction-only and teacher-based one-step numbers | as `tab:ts` and `tab:ts-few` | | |
| app:ts "Samples": second-difference ratios (23, 26, 2.5, 0.9-1.5; flow 0.7-1.6) | `python analysis/roughness.py` on `mmc_one_step.sh` / `mmc_flow_map.sh` seed 0 | 0 | |
| `tab:ts-long` (I-CFM, OT-CFM, ReFlow, MM n_z = 8) and its 4-step Context-FID sentence | `configs/long/{icfm,otcfm,reflow,mm_bank_decoupled_nz8}.sh <etth\|energy> <64\|128\|256> <seed>` | 0-2 | `make_jobs.py long` |
| "Long windows" text: Energy at 50k steps | `configs/long/energy_50k_{otcfm,mm_bank_decoupled_nz8}.sh <L> <seed>` | 0-2 | `make_jobs.py energy_50k` |
| "Long windows" text: wider/deeper networks, longer training (.027 at L = 128), l1 / Fourier losses, dropout | `configs/long/energy_L128_dev.sh <variant>` | 0 | `make_jobs.py energy_dev` |

Teacher-based configs (ReFlow, distillation) wait for the same-seed OT-CFM model, so list `tab_ts` (and `long`) jobs
before or together with the jobs that need them.

## Regenerating the tables and the figure

```bash
python analysis/collect.py --runs runs --out results     # skip to use the shipped results/
python analysis/tables.py                                # all tables + text numbers (LaTeX rows)
python analysis/tables.py --ada-set -3                   # tab:ts-ablation / -snap / -long on independent eval noise
python analysis/extract_fig_samples.py --runs runs --out figures_out/ts_samples
python analysis/make_fig_ts_flow_samples.py --samples figures_out/ts_samples --out figures_out
python analysis/roughness.py --runs runs
```

`results/` contains the summaries of the research runs (`metrics.csv`: one row per evaluated sample set;
`plan_stats.csv`: last Minimize step of the bank runs, for the "re-assigned" rows of `tab:ts-ablation`;
`wallclock.csv`; `diag_ends.json`), so `tables.py` reproduces every number of the paper without retraining. Its
output matches the six tables of the paper digit for digit. Conventions: `tab:ts`/`tab:ts-corr` use 5 seeds, each
seed the mean of its two draws, std with ddof = 1, Energy snapped; the appendix tables use seeds 0-2 and std with
ddof = 0. The figure and the roughness statistic need the sample sets, which are not shipped.

## Evaluation-noise overlap (sets -1)

`tab:ts-ablation` (adaptive-solver column and the Energy column), `tab:ts-snap` and `tab:ts-long` were computed on the
first ada95 sets (`fake_nfe-1.npy`). The research code that drew them re-seeded the sampler with the training seed,
and the persistent noise bank (MM rows) and the teacher pairs (ReFlow) are the first random draws after that seed, so
part of the evaluation noise was training noise (21-59% of a set). The configs re-create these sets with
`--sample_seed_offset 0`; `tab:ts`/`tab:ts-corr` and the 5-seed comparisons use the independent draws -3/-4.
`python analysis/tables.py --ada-set -3` prints the three tables on independent noise; for example `tab:ts-snap`
MM frozen n_z = 1 .043 -> .088, MM n_z = 8 .039 -> .048, ReFlow .056 -> .065 (I-CFM and OT-CFM have no persistent
noise and barely move).

## Hardware and runtime

All paper runs were made on one machine with 4 NVIDIA RTX A6000 (48 GB) and 56 CPU cores, 2-6 jobs per GPU at a time,
`OMP_NUM_THREADS=4` per job (the Hungarian solves and the TensorFlow metrics run on the CPU; without the thread limit
the machine is oversubscribed). Wall-clock under that load: training at L = 24 takes 0.2-1.9 h per run (Energy
longest; MMC (one step) 0.4-1.6 h), an ada95 draw 0.2-4 min, the long windows 0.7-35 h per run (MM n_z = 8 at Energy
L = 256: about 29 h; 50k steps: up to 35 h). Each evaluated set additionally trains the GRU discriminator 5 times
(CPU) and TS2Vec 5 times (GPU). Counts: `tab_ts` 150 runs, `appendix` 138, `block_size` 54, `long` 72, `energy_50k`
18, `energy_dev` 12.

## Changes from the research code

- `src/ts_mm.py` is the version that trained the `tab:ts` runs (MMC flow map and one step); its only edits are the
  Diffusion-TS location (`$DIFFUSION_TS_DIR` instead of a home-directory path) and the matching docstring. Older
  runs (October-November) were made with earlier versions of the same script; the later edits only added options
  whose defaults keep the earlier behaviour (checked against the argument dumps of the runs), except the evaluation
  seeding of `--sample_only`, which gained `--sample_seed_offset` (offset 0 = the earlier behaviour, used for set -1).
  Options of the script that no paper config uses are kept: `--method mmbank`, `--feat hand`, `--bank_refresh`,
  `--freeze_after`, `--refine_ode/--refine_tol/--refine_tend`, `--sde_*`, `--holdout`, `--t_dist late`.
- `src/ts_eval.py`, `src/quantize.py`, `src/ts_ssl.py`: Diffusion-TS location as above (and the usage line of
  `ts_ssl.py`).
- `src/prepare_data.py`, `scripts/prepare_data.sh`: new. In the research runs the L = 24 window files were written as
  a side effect of the official Diffusion-TS runs and the long-window files by the same dataset class with the window
  overridden; the script calls that class directly.
- `configs/` and `scripts/common.sh` replace the research job-list generators: each config runs the command lines of
  the research jobs for one arm. Differences: the predictive score, computed on some research sets but not reported,
  is not computed; the set -1 is drawn for every seed (the paper reads it for seeds 0-2 only); the wall-clock script
  takes its output folder from `$BENCH`; the end-time probe writes into the OT-CFM run folder (tag 095) instead of a
  copy of the model.
- `scripts/make_jobs.py` is a new job-list generator restricted to the reported arms; `scripts/queue_worker.sh` is the
  research queue worker.
- `analysis/collect.py` and `analysis/tables.py` replace the research summary scripts (one per experiment, reading the
  run folders directly, and a LaTeX-table generator whose input dump script was not kept); they reproduce every number
  of the paper from the research runs.
- `analysis/roughness.py` re-implements the second-difference statistic of the "Samples" paragraph (the original
  computation was not kept); it reproduces the paper's values on the research sets of Sines, Stocks and MuJoCo.
- `analysis/extract_fig_samples.py` and `analysis/make_fig_ts_flow_samples.py`: paths as command-line arguments; the
  figure script keeps only the figure of the paper (`fig_ts_flow_samples.pdf`) and also writes a PNG.

## Notes on the paper text

- `tab:ts-long` says "25k training steps": the runs use each dataset's Diffusion-TS budget, i.e. 25k steps for Energy
  but 18k for ETTh (`ts_mm.py --steps 0`).
- The "One-step MMC" paragraph compares MMC (one step) with ReFlow at one step on 3 seeds for the discriminative score
  (as `tab:ts-few`) and on 5 seeds for Context-FID (ETTh .032, MuJoCo .020, fMRI .110; 3 seeds: .029, .019, .108).
- The fMRI end-time probe at t = 0.95 scores .0605 (printed .061 in the paper); the -1 set of the same model, sampler
  and noise scored .032 in a separate evaluation, and the -3 set .054.
- The learning-rate schedule decays to 2% of the peak (cosine), and the EMA uses the warm-up
  `min(0.999, (1 + step) / (10 + step))`; the paper states "cosine decay" and "EMA of rate 0.999".
