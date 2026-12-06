# Theory checks and illustrations

Code for the figures and numbers of the paper that illustrate or check the theory of MMC (Majorization–Minimization
Couplings), part of the `majorization-minimization-couplings` repository: the overview schema, the 2D illustrations
of Sections 2–4, the variance floor of fresh mini-batch plans, the stationarity gap with atomic noise on MNIST, the
2D admissibility suite, and the two Monte Carlo checks of the debiased Majorize step. The ImageNet, time-series and
offline-RL benchmarks are in the sibling folders.

Every figure of this part can be regenerated from the saved results in `results/` in about a minute on a CPU
(`bash make_figures.sh`), and was checked to be pixel-identical to the PDF in the paper. The experiments that produced
those results can be re-run with the scripts in each folder's `configs/`.

## Contents

| Folder | Paper items | Kind |
|---|---|---|
| `illustrations/` | fig:overview (left part, `images/fig1_overview.pdf`), fig:floor-eq (Sec. 2), fig:mm-batch (Sec. 3), fig:repulsion (Sec. 4) | self-contained drawing scripts (small 2D samples and assignments, fixed seeds) |
| `variance_floor/` | fig:floor (a) and (b) (Sec. 4), tab:floor and the numbers of app:floor | GPU experiment + figure + numbers |
| `stationarity_gap_mnist/` | fig:gap-pool, the slopes and the fresh-noise control of app:mnist-floor, "Measuring the gap" (Sec. 3) | GPU experiment + numbers (the figure is drawn by `variance_floor/make_fig_floor_scaling.py`) |
| `admissibility_2d/` | fig:admissibility (end of Sec. 5) and the numbers of app:admissibility | CPU/GPU experiment on 2D targets + figure + numbers |
| `debiased_step_checks/` | tab:partners (app:repulsion); tab:imagenet-toy and the paragraph "Gaussian check" (app:imagenet) | CPU Monte Carlo checks |
| `jko_couplings/` | — | subset of the authors' research package used by the scripts above (MIT, see `jko_couplings/LICENSE`) |
| `results/` | — | the result summaries read by the figure and number scripts (JSON, < 0.5 MB each) |
| `make_figures.sh` | all of the above | regenerates every figure and prints every number from `results/` |

`images/gradient_flow_figure.png` (fig:gradflow, app:flow) is a static drawing, not produced by a script. The ImageNet
samples in the right part of fig:overview belong to `../imagenet/`.

## Install

Python 3.11. For the figures, the numbers, the 2D suite and the CPU checks:

```bash
pip install -r requirements.txt
```

For the GPU experiments (variance floors, stationarity gap) and the data preparation, the environment of the paper's
runs is pinned in `requirements-gpu.txt` (CUDA 12.4). Exact reproduction of the figure fonts needs Times New Roman;
otherwise matplotlib falls back to another serif font.

All commands below are run from the folder named in the command; the scripts find `jko_couplings/` themselves, except
the 2D experiment scripts, for which the configs set `PYTHONPATH` to `theory/`.

## Data preparation

Only the variance-floor and stationarity-gap experiments use image data; everything goes to `theory/data/`
(git-ignored). `variance_floor/configs/prepare_data.sh` does all of it:

- MNIST: downloaded by torchvision on first use (`MNIST_ROOT`, default `theory/data/mnist`).
- CIFAR-10: torchvision (`FLOOR_CIFAR_ROOT`, default `theory/data`).
- SVHN (cropped digits, torchvision) and CelebA (official split of the Hugging Face dataset `flwrlabs/celeba`, center
  crop of 140 pixels resized to 32×32): `python prep_floor_datasets.py` writes `svhn_*.npz`, `celeba32_*.npz` to
  `FLOOR_DATA` (default `theory/data`).
- ImageNet 32×32: the 256×256 ImageNet-1k copy prepared for Priming (Arrow shards, see `../imagenet/README.md`),
  box-downsampled 8×: `IMAGENET_ARROW_DIR=<folder of the shards> python prep_imagenet32.py` writes `imagenet32_*.npz`.

## Paper result → config → command

| Paper result | Config | Command (from `theory/`) | Output |
|---|---|---|---|
| fig:overview (left) | — | `cd illustrations && python make_fig1_overview.py <out_dir>` | `fig1_overview.pdf` |
| fig:floor-eq | — | `cd illustrations && python make_fig_floor_eq.py <out>/fig_floor_eq.pdf` | prints the floor of panel (b), 0.354 Var(μ1) |
| fig:mm-batch | — | `cd illustrations && python make_fig_mm_batch.py --eq <out>/fig_mm_batch_eq.pdf` | |
| fig:repulsion | — | `cd illustrations && python make_fig_repulsion.py <out>/fig_repulsion.pdf` | (12 particles, seed 102) |
| fig:floor, tab:floor: trained generators (MNIST, SVHN, CelebA, ImageNet 32×32: n = 4…2048, seed 0; CIFAR-10: n = 4…1024, seed 0, + seeds 1–2 at n = 256, 512, 1024) | `variance_floor/configs/tab_floor_trained.sh` | `bash variance_floor/configs/tab_floor_trained.sh` | `variance_floor/results_floorscale/{ds}_n{n}_s{seed}.json` |
| fig:floor (b), tab:floor: data-to-data plans + their finite-pool checks | `variance_floor/configs/tab_floor_data_to_data.sh` | `bash variance_floor/configs/tab_floor_data_to_data.sh` | `{ds}_data[_pool{f}]_s0.json` |
| fig:floor (b), tab:floor: finite-pool re-estimates of the trained floors | `variance_floor/configs/tab_floor_pool_estimates.sh` | `bash variance_floor/configs/tab_floor_pool_estimates.sh` (after the trained runs) | `{ds}_n{n}_s{seed}_model_est_*_pool{f}.json` |
| fig:floor (a) `fig_floor_majorant_grid.pdf`, (b) `fig_floor_scaling_b.pdf` | — | `cd variance_floor && python make_fig_floor_scaling.py` | |
| tab:floor; app:floor (common-range ImageNet fit 26.7 ± 1.0, 46 % at n = 8192, trained vs data 1–4 %, fit gap, pool correction) | — | `cd variance_floor && python floor_numbers.py` | printed |
| fig:gap-pool: n_z = 4 (P = 2k…60k), 8 (30k, 60k), 16 (60k), seeds 0–1 | `stationarity_gap_mnist/configs/fig_gap_pool.sh` | `bash stationarity_gap_mnist/configs/fig_gap_pool.sh` | `stationarity_gap_mnist/results_mnist_adm/bank*_ep100_*.json` |
| app:mnist-floor fresh-noise control (n_z = 4, P = 60k, seeds 0–1) | `stationarity_gap_mnist/configs/fresh_noise_control.sh` | `bash stationarity_gap_mnist/configs/fresh_noise_control.sh` | `bank4_ep100_fresh_P60000_w128_s*.json` |
| fig:gap-pool | — | `cd variance_floor && python make_fig_floor_scaling.py` | `fig_gap_pool.pdf` |
| app:mnist-floor slopes (−4.2 … −1.2), fresh-noise numbers (6.8–7.1·10⁻³, 58 %, 1.8·10⁻⁵, 0.8 %, 1.4·10⁻²) | — | `cd stationarity_gap_mnist && python gap_numbers.py` | printed |
| fig:admissibility, flow maps (ReFlow, MMC flow map) | `admissibility_2d/configs/fig_admissibility_flow_maps.sh` | `bash admissibility_2d/configs/fig_admissibility_flow_maps.sh` | `admissibility_2d/results/marginal_admissibility_v2.json` |
| fig:admissibility, one-step MMC attraction only (+ EMA W-Flow numbers) | `admissibility_2d/configs/fig_admissibility_one_step_attraction.sh` | `bash admissibility_2d/configs/fig_admissibility_one_step_attraction.sh` | `marginal_admissibility_6k.json` |
| fig:admissibility, W-Flow (Sinkhorn field) and drifting (MMD field), raw weights | `admissibility_2d/configs/fig_admissibility_one_step_soft_raw.sh` | `bash admissibility_2d/configs/fig_admissibility_one_step_soft_raw.sh` | `marginal_admissibility_raw.json` |
| fig:admissibility, one-step MMC with the debiased step (m = 1) | `admissibility_2d/configs/fig_admissibility_one_step_debiased.sh` | `bash admissibility_2d/configs/fig_admissibility_one_step_debiased.sh` | `marginal_admissibility_repulsion.json` |
| fig:admissibility | — | `cd admissibility_2d && python make_fig_admissibility.py` (computes and caches the two-sample reference if missing) | `fig_admissibility.pdf` |
| app:admissibility final values | — | `cd admissibility_2d && python admissibility_numbers.py` | printed |
| tab:partners | `debiased_step_checks/configs/tab_partners.sh` | `cd debiased_step_checks && python check_partners.py` | printed |
| tab:imagenet-toy, attraction bias vs block size (+1.26 … +0.64) | `debiased_step_checks/configs/tab_imagenet_toy.sh` | `cd debiased_step_checks && python check_gaussian_scale_gradient.py` | printed |

Seeds are those of the paper: seed 0 for the variance floors (CIFAR-10: 0–2 at n ≥ 256), seeds 0–1 for the MNIST gap,
seeds 0–4 for the 2D suite, seed 0 (NumPy generator) for the two Monte Carlo checks. To plot freshly trained results,
point the figure and number scripts to the experiments' output folders with absolute paths, for example
`FLOOR_RESULTS=$PWD/variance_floor/results_floorscale GAP_RESULTS=$PWD/stationarity_gap_mnist/results_mnist_adm
ADM_RESULTS=$PWD/admissibility_2d/results bash make_figures.sh`.

## Regenerating the figures and tables

```bash
bash make_figures.sh [--checks] [out_dir]     # default out_dir: theory/figures_out
```

draws the 8 PDF figures of this part (fig1_overview, fig_floor_eq, fig_mm_batch_eq, fig_repulsion,
fig_floor_majorant_grid, fig_floor_scaling_b, fig_gap_pool, fig_admissibility; some with PNG previews), then prints the
numbers quoted in tab:floor, app:floor, app:mnist-floor and app:admissibility; `--checks` also re-runs the two CPU
checks. With the versions of `requirements.txt` and Times New Roman installed, every figure is pixel-identical to the
PDF in the paper. The two CPU checks are deterministic and reproduce tab:partners and tab:imagenet-toy exactly.

`results/` holds what the scripts read:

- `results/floor_scaling/`: one JSON per trained generator (`{ds}_n{n}_s{seed}.json`: final floor estimate, attraction
  every 50 steps), per data-to-data run (`{ds}_data[_pool{f}]_s0.json`) and per pool re-estimate
  (`*_model_est_*_pool{f}.json`).
- `results/stationarity_gap/`: one JSON per MNIST noise-bank run (`hist["gap"]`, `hist["changed"]`, energy distances).
- `results/admissibility/`: the merged 2D-suite histories (5 seeds each) and the two-sample W2 reference.

## Hardware and runtime

- Variance floors: one GPU per run (the paper used H100 80 GB GPUs, several runs per GPU). Per trained run, 10k steps
  plus the floor estimate: 5–20 min for n ≤ 64, 0.75–2.6 h at n = 1024, 3.5–8.5 h at n = 2048 (the exact
  assignments dominate). Data-to-data curves: 10–80 min per dataset. The ImageNet 32×32 training set is held on the GPU (16 GB).
- Stationarity gap: one GPU per run (H100); n_z = 4 runs take 0.05–2 h (P = 2k–60k), n_z = 8 3–5 h, n_z = 16 ~5 h; the
  fresh-noise control took ~8 h per seed on an RTX A6000.
- 2D suite: CPU, a few minutes per (target, method, seed) for the one-step arms; the flow-map script runs all its arms
  sequentially (about an hour or more). The raw-weight soft arms were run on an RTX A6000 (3–11 min each).
- Checks and figures: CPU, seconds to minutes.

## Changes from the research code

Algorithmic behavior is unchanged. The edits are:

- **Paths.** Hard-coded folders became environment variables with defaults inside `theory/`: `FLOOR_DATA`,
  `FLOOR_CIFAR_ROOT`, `MNIST_ROOT`, `IMAGENET_ARROW_DIR` (data, default `theory/data`), `FLOOR_RESULTS`, `GAP_RESULTS`,
  `ADM_RESULTS` (inputs of the figure and number scripts, default `theory/results/...`), `THEORY_FIG_DIR` (figure
  output, default `theory/figures_out`); `make_fig1_overview.py` takes its output folder as an argument (it wrote into
  the paper sources).
- **Shared modules.** `exp_floor_scaling.py` and `exp_celeba_admissibility.py` imported a larger MNIST experiment module
  only for `FastMNIST`, `DATA_ROOT` and `ARCHS["flat64x8"]`; these are copied unchanged into
  `variance_floor/mnist_common.py` (the module's own experiments are not in the paper). The 2D scripts
  `exp_marginal_admissibility_6k.py` and `_raw.py` imported four objects (`TARGET_NAMES`, `SEEDS`, `BATCH_A = 256`,
  `aggregate`) from an earlier version of the 2D experiment; they are copied unchanged into
  `admissibility_2d/admissibility_common.py`. `exp_celeba_admissibility.py` adds `../variance_floor` to its import
  path. The plotting helpers of `make_fig_floor_scaling.py` (colors, rcParams, `grid`, `plain_log`, `save`) came from
  another figure module and are copied into `variance_floor/plot_style.py`.
- **`jko_couplings/`.** Only the modules imported (transitively) by these scripts are kept (`config`, `operators`,
  `metrics`, `datasets/toy2d`, `models/toy2d`, `models/mnist`, `trainers/toy2d`), unchanged; the package and
  sub-package `__init__.py` files were reduced to these modules. `theory/.gitignore` re-includes
  `jko_couplings/datasets/`, which the repository-wide rule `datasets/` would otherwise ignore.
- **Figure scripts reduced to the paper's figures.** `make_fig_floor_scaling.py` drew eleven layouts; the eight that are
  not in the paper (and the CelebA/MNIST energy-distance panels they needed) were removed, keeping the three paper
  layouts and their functions verbatim. `make_fig_admissibility.py` is the `fig_admissibility_main` function of a
  larger figure module (other figures of earlier drafts removed), and now writes `fig_admissibility.pdf` (the name in
  the paper) instead of `fig_admissibility_2d.pdf`. Both were verified to give pixel-identical PDFs.
- **Number scripts written for this release.** `floor_numbers.py`, `gap_numbers.py` and `admissibility_numbers.py`
  print the numbers that were computed interactively from the same results (the slope fit of `gap_numbers.py` is copied
  from the diagnostic figure script that printed the slopes; `floor_numbers.py` calls the fitting functions of
  `make_fig_floor_scaling.py`).
- **Recovered script.** `debiased_step_checks/check_gaussian_scale_gradient.py` is the script that produced
  tab:imagenet-toy (originally a scratch file, `validate_pairing.py`), recovered verbatim; only a header mapping its
  output to the table was added. Re-running it reproduces every entry of the table and of the paragraph above it.
- **Results.** The JSON files are copied unchanged, except the `out` field of the MNIST gap runs, which recorded the
  absolute output folder of the training machine and is replaced by the default relative folder.
- **Comments.** Docstrings that pointed to machines, scratch files or earlier draft numbering were reworded, and
  headers stating the paper item of each script were added.
- **Code versions.** The shipped `exp_floor_scaling.py` is the version that ran the trained-generator grid and the
  SVHN/CelebA/ImageNet data runs; the MNIST and CIFAR-10 data-to-data runs used an earlier revision that handled
  exactly ten classes and gives the same plans and estimates. The shipped `exp_celeba_admissibility.py` is the last
  revision (the one of the fresh-noise control); the pool runs of fig:gap-pool predate the additive options
  `--bank-emd` (used only for n_z = 16) and `--bank-fresh`, which leave the other code paths unchanged.
- Runs that are not reported were left out of the configs (the n_z = 4, P = 1k pool run; the 3000-step one-step arms
  of `exp_marginal_admissibility_v2.py` are still trained by that script, as in the original, but not used).

Most experiment scripts keep research options and arms that no paper result uses (for example the CelebA, drifting,
flow-map, repulsion and DiT arms of `exp_celeba_admissibility.py`, or the m = 4 arm of
`exp_marginal_admissibility_repulsion.py`); the configs above list exactly the arms and options of the paper.
