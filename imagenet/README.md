# ImageNet 256×256: MMC post-training of Priming

Code for the class-conditional ImageNet 256×256 experiments of the paper (Section "Class-conditional ImageNet
256×256", `sec:exp-imagenet`; Appendix "ImageNet 256×256", `app:imagenet` and `app:imagenet-wflow`; Appendix "ImageNet
samples"; right panel of Fig. 1). One-step pixel-space generators are post-trained from the released
**Priming-B-160** and **Priming-L-160** pretrained checkpoints (Park et al.) with MMC: the debiased Majorize step with
exact, per-feature transport plans, in place of Priming's featurewise Sinkhorn post-training. Everything else
(model, initialization, optimizer, 25k updates, frozen feature stack, evaluator) is Priming's.

MMC is implemented as an **overlay** on the official Priming repository: our files are added to a clone pinned at the
commit we used, and no tracked Priming file is modified. `setup.sh` does the cloning and copying.

The Gaussian check of the debiased step (`tab:imagenet-toy`) is in the `theory/` part of this repository.

## Layout

```
imagenet/
  setup.sh                    clone Priming @ bf68e2a, copy the overlay + configs (+ env, assets, checkpoints)
  priming_overlay/            files copied to the root of the Priming clone
    posttrain_mm.py           MMC post-training (drop-in for Priming's posttrain.py; all options under `mm:`)
    posttrain_lowmem.py       Priming's Sinkhorn post-training with a two-phase generator backward (L-160 on 80 GB)
    shaping.py                shaped source: moment-matched Gaussian generator input
    shaped_entry.py           runs posttrain_mm.py / eval.py with the shaped source installed
    shaping_features.py       shaped-source statistics, step 1 (DCT bands of all training images, CPU)
    shaping_stats.py          shaped-source statistics, step 2 (class means, per-DCT-coefficient covariances, check)
    test_featurewise.py, test_regions.py, test_estep.py, test_noround.py, test_shaping.py, check_paircost.py
  configs/                    one YAML per reported run (copied to Priming/configs/posttrain/)
  scripts/
    train_eval.sh <run>       post-training (8 GPUs) + official 3-seed evaluation (4 GPUs)
    build_shaping_stats.sh    builds data/shaping/shaping_s08.npz
  analysis/
    collect_results.py        run directories -> results/{intraining,official}_eval.json
    make_table_imagenet.py    rows of tab:imagenet (+ the official numbers quoted in the text)
    make_fig_imagenet_l160.py fig:imagenet (fig_imagenet_l160.pdf)
    training_log_numbers.py   appendix numbers read from training logs (plan spreads, ablation costs, round matching)
    plans/                    tab:imagenet-plans (measure_featurewise.py, aggregate_featurewise.py, run_plans.sh)
    samples/                  Fig. 1 (right) and the appendix sample panels
  baselines/                  scoring of the released Drifting-B/L and W-Flow-B/L generators with Priming's evaluator
  results/                    the evaluation results behind the paper's numbers (small JSON / text files)
```

## Installation

Hardware used for every run: one node with 8× NVIDIA H100 80 GB (208 CPU cores, 1.7 TB RAM). The per-step exact
assignments run on CPU threads (scipy `linear_sum_assignment`), so many cores help.

```bash
cd imagenet
bash setup.sh --env --checkpoints --assets   # clone + overlay; conda env "priming"; B/L-160 pretrained weights; assets
conda activate priming
export PYTHONNOUSERSITE=1
```

* Upstream: [JaeyeonKim01/priming](https://github.com/JaeyeonKim01/priming) (Apache-2.0), commit
  `bf68e2a6a14000603eb270cc93830514fc6bdd14`. Its pinned environment (`environment.yml`: Python 3.11.15,
  `torch==2.6.0+cu124`, `numpy==2.4.4`; scipy 1.17.1 and timm 1.0.27 were installed in our env) is used unchanged.
  `POT==0.9.7.post1` was added to it; only an option that no reported run uses (`mm.step_solver: emd`) imports it.
* Assets (`scripts/download_assets.py --group posttraining|evaluation|conversion|dataset`, Priming's own script):
  the prepared ImageNet dataset (~259 GB, gated on the Hugging Face Hub: accept the terms and `hf auth login`), the
  frozen encoders and their calibration, the evaluation encoders and reference statistics.
* Checkpoints: `checkpoints/pretraining/priming_b_160.pth` and `priming_l_160.pth` from `jaykim1102/priming`.
* CPU checks (from the Priming clone): `python test_featurewise.py`, `test_regions.py`, `test_estep.py`,
  `test_noround.py`, `test_shaping.py`. `check_paircost.py` needs one GPU.

## Shaped source

Rows "shaped source" draw the generator input, in training and in every evaluation, from a Gaussian with the class
means and the within-class covariance of Priming's pretraining inputs `u = 0.2 x + 0.8 ε` (`shaping.py`): the class
mean is kept on the lowest 16×16 DCT band per channel, and the covariance is a 3×3 colour covariance per orthonormal DCT
coefficient, `(1-s)² C_kl + s² I` with `s = 0.8`. Build the statistics once (CPU pass over all 1.28M images, then
one GPU):

```bash
bash scripts/build_shaping_stats.sh        # -> Priming/data/shaping/shaping_s08.npz (+ generator check on B-160 and L-160)
```

The file used by the paper runs has sha256 `137b660236e66c02d97a6758be15f39d4875470985ad5f27826bf81c97fcb1a1`
(class means from all 1,281,167 images; covariances from 50 images per class, 50,000 in total). The same file serves
B-160 and L-160 (both pretrained at s = 0.8 with random flips). Its check: FID-5k of the raw pretrained generator
305.9 (white) → 47.3 (shaped) on B-160, 285.2 → 40.7 on L-160. A rebuild may differ from this file in the last bits
(GPU float64 reductions).

## Paper results → configs → commands

Every training command runs 25,000 updates on 8 GPUs and evaluates online and EMA weights every 1,250 updates; the
official evaluation scores the final EMA weights on seeds 1, 2, 3 (50k images each, 4 ranks, batch 32).
`bash scripts/train_eval.sh <run>` does both; `<run>` is the name in the first column. Research run names (as in our
logs) are in `results/run_names.json` and in each config header.

| Paper item | `<run>` | Config | Official FID / FDr⁵ | Train time |
|---|---|---|---|---|
| tab:imagenet, Priming-160-B (Sinkhorn rerun) | `b160_priming160_sinkhorn` | Priming's `configs/posttrain/b160_fast.yaml` (unchanged), `posttrain.py` | 1.365±.023 / 11.218±.024 | 14.9 h |
| tab:imagenet, B, MMC m=4 | `b160_mmc_m4` | `configs/b160_mmc_m4.yaml` | 1.257 / 11.238 | 38.6 h |
| tab:imagenet, B, MMC m=4, 4×4 regions | `b160_mmc_m4_regions` | `configs/b160_mmc_m4_regions.yaml` | 1.232 / 10.810 | 51.9 h |
| tab:imagenet, B, MMC m=4, shaped source | `b160_mmc_m4_shaped` | `configs/b160_mmc_m4_shaped.yaml` (+ shaped source) | 1.224 / 10.800 | 39.2 h |
| tab:imagenet, Priming-160-L (Sinkhorn rerun) | `l160_priming160_sinkhorn` | Priming's `configs/posttrain/l160_fast.yaml` (unchanged), `posttrain_lowmem.py` | 1.191±.009 / 7.586±.035 | 17.9 h |
| tab:imagenet, L, MMC m=2; fig:imagenet | `l160_mmc_m2` | `configs/l160_mmc_m2.yaml` | 1.101 / 7.333 | 29.3 h |
| tab:imagenet, L, MMC m=4; fig:imagenet; Fig. 1 (right) samples | `l160_mmc_m4` | `configs/l160_mmc_m4.yaml` | 1.064 / 6.922 | 45.8 h |
| tab:imagenet, L, MMC m=8; fig:imagenet | `l160_mmc_m8` | `configs/l160_mmc_m8.yaml` | 1.047 / 6.802 | 79.1 h |
| tab:imagenet, L, MMC m=8, shaped source; fig:imagenet; intro | `l160_mmc_m8_shaped` | `configs/l160_mmc_m8_shaped.yaml` (+ shaped source, no round matching) | 1.028 / 6.722 | 46.1 h |
| Appendix sample panels (fig:samples-a/b) | `l160_mmc_m8_shaped_lean` | `configs/l160_mmc_m8_shaped_lean.yaml` (+ shaped source) | 1.035 / 6.774 | 62.2 h |
| tab:imagenet-plans (frozen model) | `b160_mmc_m4_joint` | `configs/b160_mmc_m4_joint.yaml` | 1.363 / 11.624 | 33.5 h |
| "Attraction alone is mode-seeking", λ=1/3 | `b160_sinkhorn_pairing_lambda1-3` | `configs/b160_sinkhorn_pairing_lambda1-3.yaml` | – (stopped after the 3,750-update evaluation) | 3.8 h |
| "Attraction alone is mode-seeking", λ=0.03 | `b160_sinkhorn_pairing_lambda0.03` | `configs/b160_sinkhorn_pairing_lambda0.03.yaml` | 1.401±.019 / 11.210±.019 | 23.6 h |

Train times are the wall clock of our runs, including the in-training evaluations; the official evaluation adds a few
minutes per run. One training run per row (training seed 1, as in Priming's base config).

Other numbers:

| Paper item | How |
|---|---|
| tab:imagenet (all rows except the external baselines) | `python analysis/collect_results.py` then `python analysis/make_table_imagenet.py` (the shipped `results/*.json` reproduce the table exactly) |
| fig:imagenet (`fig_imagenet_l160.pdf`) | `python analysis/make_fig_imagenet_l160.py --out figures` (reads `results/intraining_eval.json`) |
| tab:imagenet-plans | `bash analysis/plans/run_plans.sh` (4 GPUs; 48 classes, online weights of `b160_mmc_m4_joint` at step 25000); expected output `results/plans_b160_mmc_m4_joint_25k_summary.txt` |
| Appendix numbers from training logs: Sinkhorn plan spreads e^H ≈ 5.4 / 2.9 / 19 and 3.0; λ=0.03 matched cost ≈ 0.30 vs Sinkhorn discrepancy 0.006; λ=1/3 precision/recall .79→.86 / .58→.47 at 3.75k; attraction 0.270 vs repulsion 0.259 (96%); round matching −27%, ~9 min per round, ~38 h | `python analysis/training_log_numbers.py` → `results/training_log_numbers.json` |
| In-training vs official offsets (`app:imagenet`, "Evaluation") | `make_table_imagenet.py` prints both for every run |
| Fig. 1 (right) and appendix sample panels | `bash analysis/samples/run_samples.sh` (CPU; seeds `1000·class + tile`) |
| Drifting-B/L and W-Flow-B/L rows | `baselines/` (see below) |
| Shaped-source statistics | `bash scripts/build_shaping_stats.sh` |

## Where each number of tab:imagenet comes from

* MMC and Priming-160 rows: FID and FDr⁵ are the official evaluator's mean over sampling seeds 1–3 (± std for the
  Priming-160 reruns). **IS, precision and recall are the in-training evaluation of the EMA weights at update 25,000**
  (one seed of 50k images, BF16 path, Priming's native ADM-Inception metrics), not the official evaluator.
* Drifting-B/L: IS is our scoring of the released `pixel_B_sota` / `pixel_L_sota` (mean of 3 seeds × 50k; 297.6 /
  304.4). FID, FDr⁵, precision and recall are the values reported by Park et al. (Priming, Tables 1 and 8). Our own
  scoring of the same samples gives FID 1.742 / 1.601, FDr⁵ 15.32 / 12.63, precision .807 / .813, recall .593 / .604
  (`results/baselines_scores.json`).
* W-Flow-B/L: FID and IS are the values reported by Han et al. (Table 3, B/2 and L/2). FDr⁵, precision and recall are
  our scoring of sampling seed 1 of the released `latent_sota_{B,L}_ot` generators (cfg 1.19 / 1.14).

## Baselines (Drifting, W-Flow)

```bash
cd baselines
bash setup_baselines.sh                     # clones + venvs + released weights (needs uv)
bash run_drifting.sh B 0; bash run_drifting.sh L 0
bash run_wflow.sh B 0 1.19; bash run_wflow.sh L 0 1.14
```

* Drifting: [lambertae/drifting](https://github.com/lambertae/drifting) (MIT), commit
  `45ff03309633a1dbce51c1a89a0291d255026bef`, released generators `hf://pixel_B_sota`, `hf://pixel_L_sota`
  (JAX 0.4.38, `jax[cuda12]`; CFG 1.0 as released). `gen_drifting.py` follows the release's `inference.py`.
* W-Flow: [hanjq17/W-Flow](https://github.com/hanjq17/W-Flow) (MIT), commit `1ccb34baf57f9f8f4e188460ea3d19b431403293`,
  released `latent_sota_B_ot` / `latent_sota_L_ot` (step 200000, EMA) from `jiaqihan99/W-Flow`, decoded with
  `stabilityai/sd-vae-ft-mse` (torch 2.5.1, diffusers 0.29.1). `wflow_env.patch` makes the VAE path an environment
  variable (`SDVAE_HF_PATH`); `gen_wflow.py` follows the release's `inference_ours.py`.
* Samples are stored as rounded uint8 arrays in the class order of Priming's `eval.paper_batches` (50 per class).
  `eval_samples.py` (copied into the Priming clone by `setup.sh`) runs Priming's official FID / FDr⁵ path on them,
  plus the native IS / precision / recall of Priming's in-training evaluation. Outputs: `baselines/scores/`.

## Not included

* **tab:imagenet-latent** (Drifting in SD-VAE latent space, plain vs. "+ MM, v1/v3", 30k steps; the "7.36 → 6.30"
  sentence of the Results paragraph). This pilot ran on a machine that no longer exists, with a JAX fork of
  lambertae/drifting (`train_mm_dist.py`); no copy of that code version survived, so it cannot be released.
* Smoke tests of the research launch chains, monitoring and backup scripts, and every pilot not reported in the paper.

## Notes for replication

* **L-scale memory.** Priming recommends H200s for L post-training. On 80 GB H100s, every L run uses a two-phase
  generator backward: `mm.generator_chunk: 32` for MMC, and `posttrain_lowmem.py` for the Sinkhorn rerun (same
  objective and random streams; parameter gradient equal up to BF16 rounding of the regenerated outputs).
* **Rounds.** MMC runs use rounds of 250 updates (125 during the first 1,000 updates), except `l160_mmc_m2`, whose
  rounds last 500 updates (chunk 640), so that every round consumes the same 1,024,000 target positions as m=4.
* **No round matching in `l160_mmc_m8_shaped`.** This run (`mm.estep_plan: random`) deals each round's targets and
  repulsion atoms to the atoms at random instead of matching them at the start of the round; every update still
  solves its exact per-feature plans at the current outputs. All other MMC runs match at the start of every round.
* **Appendix samples** come from `l160_mmc_m8_shaped_lean` (shaped source, round matching on CountSketch-compressed
  features; official FID 1.035 / FDr⁵ 6.774), not from the `l160_mmc_m8_shaped` row of the table.
* **Runtime pitfalls.** `eval.py` only accepts terminal (25,000-update) post-training checkpoints. Keep 4 ranks and
  batch 32 for the official evaluation (they fix the sample stream). The `l160_mmc_m8_shaped_lean` run writes an
  ~84 GB float16 cache of target sketches to `data/estep_sketch/` at its first round.

## Changes from the research code

Algorithmic behaviour is unchanged. The final `posttrain_mm.py` is the version that trained the last reported run
(`l160_mmc_m8_shaped`); earlier runs used earlier versions of the same file. Every later change added an option
whose default keeps the earlier behaviour, and a function-by-function comparison of each run's version with the
final one (syntax trees, ignoring docstrings and formatting) shows the same computation for every run's config.
Edits made for the release:

* `posttrain_mm.py`: module docstring rewritten (internal notes removed; options used by no reported run are listed
  as such). Code unchanged (identical syntax tree). The unused options (`step_solver`/`estep_solver: emd`,
  `estep_atoms_once`, `unique_targets`, `samples_per_class`, `scratch`) were kept.
* `shaping.py`: the `Shaping` class and `install_shaping` of the research file `posttrain_pilot.py`, without its
  short-horizon pilot runner. `shaped_entry.py` and `gen_class_candidates.py` import it instead of `posttrain_pilot`.
* `shaping_features.py`: the `features` step of the research script `pilot_coupled_noise.py` (its noise-assignment step
  belonged to an unreported pilot); `--k` defaults to 16 (the value used); output directory `data/shaping` instead of
  `data/pilot_coupled`.
* `shaping_stats.py` (research name `pilot_shaping_stats.py`): input directory and output file are CLI options
  (`--features`, `--stats`; research paths `data/pilot_coupled/`, `data/pilot_shaped/shaping_s08.npz`); creates the
  parent directory of `--out`.
* Tests: the Priming-clone path is `$PRIMING_ROOT` or the script's own directory instead of a home-directory path;
  `test_noround.py` points at the renamed configs; `test_shaping.py` is the shaping and entry-point part of the
  research test `test_pilot.py` (whose other checks covered unreported pretraining pilots).
* Configs: renamed after the paper rows (research names in each header), header comments rewritten, otherwise
  identical to the research YAMLs (checked against the config dump `run.json` of each run). In
  `l160_mmc_m8_shaped_lean.yaml`, `mm.estep_sketch_cache` points to `data/estep_sketch/...` instead of a
  home-directory path. Priming's own `b160_fast.yaml` / `l160_fast.yaml` are used for the Sinkhorn reruns.
* Launchers: `scripts/train_eval.sh` replaces the per-run research chains (same `torchrun` commands, without smoke
  tests, GPU-idle waits, backups and status logging); the λ=1/3 run is stopped automatically after its 3,750-update
  evaluation (the research run was stopped by hand; its log ends at update 3,890).
* `analysis/collect_results.py`: the research fetch script read the same files over ssh; it now reads local run
  directories and keys results by the paper run names.
* `analysis/make_fig_imagenet_l160.py`: reads `results/intraining_eval.json` and writes to `--out`; output is
  pixel-identical to the paper figure. `make_table_imagenet.py` and `training_log_numbers.py` are new (they print the
  numbers that were read from the same files during the project).
* `analysis/plans/measure_featurewise.py`: Priming path from `$PRIMING_ROOT`; default `--config` renamed.
* `analysis/samples/`: `gen_class_candidates.py` takes `--priming-root`; `make_fig1_grid.py` keeps only the chosen
  layout of the research script `make_icml_proposals.py` (the other layouts and the colour-ordering search were not
  used for the figure); `make_appendix_samples.py` keeps only the 12 classes in the paper. Both reproduce the paper's
  images byte for byte from the research tiles.
* Baselines: `eval_samples.py` is the research `eval_drifting.py` (renamed: it scores both baselines); generation
  scripts read their clone and weight locations from `DRIFTING_ROOT`, `HF_ROOT`, `WFLOW_ROOT`, `WFLOW_HF_ROOT`; the
  W-Flow patch reads `SDVAE_HF_PATH` instead of a hard-coded path; `run_drifting.sh` / `run_wflow.sh` are the research
  chains with relative paths. An IS-only re-scoring script and a W-Flow-B recovery chain were not included (same
  code path as `eval_samples.py`).
