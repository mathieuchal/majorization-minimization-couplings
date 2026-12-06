# Generative Couplings via Majorization–Minimization

![Overview of MMC and ImageNet samples](assets/fig1.png)

*Left:* one Majorize–Minimize step in the space of couplings. The current model $T_{\theta^k}$ defines a cost
$L(\theta^k,\cdot)$ that majorizes the concave learnability functional $F$ and is tight at the current coupling
$\pi^k$. Minimizing it over the admissible couplings $\Pi(\mu_0,\mu_1)$ transports the outputs of the model, which
leave mass between the modes (red), onto the data $\mu_1$; the next model $T_{\theta^{k+1}}$ is regressed on the
resulting coupling $\pi^{k+1}$ (green). *Right:* selected samples of a one-step (1 NFE) class-conditional
ImageNet 256×256 generator (L-scale), post-trained with MMC.

Code for the paper **Generative Couplings via Majorization–Minimization** (Mathieu Chalvidal, Eric Vanden-Eijnden,
2026; arXiv link to be added).

The paper casts generative modeling as a minimization over couplings between a source $\mu_0$ and the data
$\mu_1$, and solves it by Majorization–Minimization (MMC): a Majorize step regresses the generator on the current
coupling, and a Minimize step re-projects the coupling, which for a hard marginal constraint is an optimal-transport
assignment of the model outputs to the data. At finite batch size, MMC uses a debiased step (attraction to assigned
data minus repulsion from assigned model samples, both from exact plans with $m$ partners per output).

This repository contains the code, and only the code, behind the experiments of the paper, with one configuration per
reported run. Every folder also ships the small result files that its table and figure scripts read, so all tables and
figures can be rebuilt without retraining.

## Getting started

Clone the repository:

```bash
git clone https://github.com/mathieuchal/majorization-minimization-couplings.git
cd majorization-minimization-couplings
```

There is no global environment: each experiment builds on different upstream code and frameworks (PyTorch, JAX,
TensorFlow for some metrics) with its own pinned versions. Go to the folder of the experiment you want to reproduce and
follow its README, which covers the environment, the upstream code, the data and the commands:

| Experiment | Folder | Environment setup (details in the folder's README) |
|---|---|---|
| ImageNet 256×256 | [`imagenet/`](imagenet/README.md) | `bash setup.sh --env --checkpoints --assets`: clones Priming, adds our files, creates its conda env, downloads the pretrained checkpoints and assets |
| Time series | [`time_series/`](time_series/README.md) | `SETUP_VENV=1 bash setup.sh`: clones Diffusion-TS, applies our overlay, creates a virtualenv |
| Offline RL | [`offline_rl/`](offline_rl/README.md) | `pip install -r requirements.txt` in a Python 3.10 virtualenv for MMC and FQL; `bash scripts/setup_ag.sh` for the AG baseline |
| Theory checks and illustrations | [`theory/`](theory/README.md) | `pip install -r requirements.txt` (Python 3.11); `requirements-gpu.txt` for the GPU experiments |

Rebuilding the tables and figures from the shipped results needs no GPU and no upstream code (see *Paper → code*
below).

## Repository layout

| Folder | Paper content | Built on | Hardware of the paper's runs |
|---|---|---|---|
| [`imagenet/`](imagenet/) | Class-conditional ImageNet 256×256: post-training of the Priming-B/L-160 one-step generators (`tab:imagenet`, `fig:imagenet`, `tab:imagenet-plans`, attraction-only ablation, sample figures, scoring of the Drifting and W-Flow baselines) | overlay on [Priming](https://github.com/JaeyeonKim01/priming) @ `bf68e2a` (Apache-2.0) | 8× H100 80 GB |
| [`time_series/`](time_series/) | Time-series generation on the Diffusion-TS benchmark: flow maps and one-step maps (`tab:ts`, `fig:ts-flow`, `tab:ts-corr`, `tab:ts-few`, `tab:ts-ablation`, `tab:ts-snap`, `tab:ts-long`) | overlay on [Diffusion-TS](https://github.com/Y-debug-sys/Diffusion-TS) @ `566307e` (MIT) | 1 GPU per run (RTX A6000) |
| [`offline_rl/`](offline_rl/) | Offline RL on OGBench, 20 tasks: one-step behavior model and policy trained by MMC, FQL and AG baselines (`fig:rl-bars`, `tab:rl-settings`, `tab:rl-default`, `tab:rl-all`) | fork of [FQL](https://github.com/seohongpark/fql) @ `e8cd16e` (MIT); [AG](https://github.com/zhouzypaul/advantage-guidance) @ `f110819` for the baseline | 1 GPU per run (RTX A6000) |
| [`theory/`](theory/) | Checks of the theory and illustrations: overview schema (`fig:overview`, left), `fig:floor-eq`, `fig:mm-batch`, `fig:repulsion`, variance floors (`fig:floor`, `tab:floor`), stationarity gap on MNIST (`fig:gap-pool`), 2D admissibility suite (`fig:admissibility`), `tab:partners`, Gaussian check of the debiased step (`tab:imagenet-toy`) | standalone (PyTorch, POT, SciPy) | CPU, or 1 GPU per run |

Each folder is self-contained: its README gives the environment (pinned versions), the data preparation, a table
*paper result → config → command*, the runtime, the commands that rebuild the tables and figures, and the list of
changes from the research code. The labels above (`tab:…`, `fig:…`) are the LaTeX labels of the paper.

## Paper → code

| Paper | Where | Rebuild from the shipped results |
|---|---|---|
| ImageNet table (`tab:imagenet`) | `imagenet/configs/*.yaml`, `imagenet/scripts/train_eval.sh <run>` | `python imagenet/analysis/make_table_imagenet.py` |
| ImageNet L-160 training curves (`fig:imagenet`) | same runs | `python imagenet/analysis/make_fig_imagenet_l160.py` |
| Plans on the frozen model (`tab:imagenet-plans`) | `imagenet/analysis/plans/run_plans.sh` | `imagenet/results/plans_*_summary.txt` |
| ImageNet samples (`fig:overview` right, `fig:samples-a/b`) | `imagenet/analysis/samples/run_samples.sh` | needs the trained checkpoints |
| Drifting / W-Flow scores in `tab:imagenet` | `imagenet/baselines/` | `imagenet/results/baselines_scores.json` |
| Time-series tables (`tab:ts`, `tab:ts-corr`, appendix tables) | `time_series/configs/`, `time_series/scripts/make_jobs.py <item>` | `python time_series/analysis/tables.py` |
| Time-series samples (`fig:ts-flow`) | `time_series/configs/tab_ts/mmc_flow_map.sh` | `time_series/analysis/make_fig_ts_flow_samples.py` |
| Offline RL (`fig:rl-bars`, `tab:rl-*`) | `offline_rl/configs/*.sh`, `offline_rl/configs/jobs/*.txt` | `offline_rl/analysis/` (see its README) |
| Theory figures and tables | `theory/*/configs/*.sh` | `bash theory/make_figures.sh` |

## Conventions

* **Research code, unchanged in behavior.** The scripts are the ones that produced the paper's numbers. The only edits
  replace machine-specific paths by arguments or environment variables and fix imports after reorganisation; each
  folder lists them under *Changes from the research code*. Options that no reported run uses were kept when they are
  interleaved with the code paths that the runs used; the READMEs say which.
* **Upstream code is not copied.** The `setup.sh` scripts clone the upstream repositories at the pinned commits into
  `third_party/` (or next to our files) and add our files on top; any patch to an upstream file is shipped as a
  `.patch` or as the full file, with its license.
* **No data, checkpoints or samples** are included; each README says where to obtain them (ImageNet via Priming's
  asset script, the Diffusion-TS datasets, OGBench datasets, torchvision / Hugging Face datasets for the theory
  checks).
* **Seeds and evaluation protocols** are those of the paper; where the paper aggregates several runs, the configs
  enumerate them.

## Citation

```bibtex
@article{chalvidal2026mmc,
  author  = {Chalvidal, Mathieu and Vanden-Eijnden, Eric},
  title   = {Generative Couplings via Majorization--Minimization},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026},
}
```

## License

MIT (see [`LICENSE`](LICENSE)). Files that extend or modify upstream projects keep the license of those projects
(Priming: Apache-2.0; FQL, Diffusion-TS, Drifting, W-Flow: MIT); the README of each folder gives the upstream URL,
commit and license.
