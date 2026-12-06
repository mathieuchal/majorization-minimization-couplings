"""Write the job list of one paper item: one line per (config, data, seed[, L]), longest jobs first.

python scripts/make_jobs.py <item> [--seeds 0,1,2] > jobs_<item>.txt
then run k workers per GPU on it:  bash scripts/queue_worker.sh jobs_<item>.txt <gpu> <worker id>

Items (paper item -> configs; default seeds = those of the paper):
  tab_ts      tab:ts, tab:ts-corr, fig:ts-flow, tab:ts-snap (flow rows), tab:ts-few (OT-CFM, ReFlow rows): OT-CFM, I-CFM,
              ReFlow, MMC (flow map), MMC (one step); 6 datasets x seeds 0-4
  appendix    tab:ts-few / tab:ts-ablation / tab:ts-snap (persistent-bank MM rows, distillation, one-step MM rows):
              seeds 0-2; plus seeds 3-4 of MM n_z=8 (the 5-seed bank comparison of app:ts)
  block_size  app:ts "Endpoint solver and block size": blocks 256 / Euler-20 (seeds 0-4) and the 2x2 pilot cells
              2048 / Euler-20 and 256 / Euler-5 (seeds 0-1); the 2048 / Euler-5 cell is MMC (flow map) of tab_ts
  long        tab:ts-long: ETTh and Energy, L in 64/128/256, OT-CFM, I-CFM, ReFlow, MM n_z=8, seeds 0-2
  energy_50k  text of the "Long windows" paragraph: Energy L in 64/128/256 at 50k steps, OT-CFM and MM n_z=8, seeds 0-2
  energy_dev  text of the "Long windows" paragraph: Energy L = 128 OT-CFM development runs (seed 0)
  diffusion_ts  official Diffusion-TS (one seed), training + sampling then evaluation, L = 24 and Energy L = 128
Teacher-based jobs (ReFlow, distillation) wait for their OT-CFM teacher, which is listed before them. The SimCLR
encoders of "One-step MM (features)" are trained on first use (once per dataset, under a file lock).
Not covered here (run by hand on an otherwise idle GPU, see README): configs/diagnostics/wallclock.sh and
configs/diagnostics/endpoint_solvers.sh (needs block_size seed 0).
"""
import argparse

DATA = ["energy", "fmri", "etth", "mujoco", "stocks", "sines"]
STEPS = {"energy": 25000, "etth": 18000, "fmri": 15000, "mujoco": 14000, "sines": 12000, "stocks": 10000}
DIM = {"energy": 672, "etth": 168, "fmri": 1200, "mujoco": 336, "sines": 120, "stocks": 144}


def cost(d, rel=1.0, steps=None):
    """Rough relative run time (as in the research job generators): steps x (1 + window size / 400)."""
    return (steps or STEPS[d]) * (1 + DIM[d] / 400) * rel


def item_jobs(item, seeds):
    J = []  # (priority, cost, line); priority 0 = teachers first
    if item == "tab_ts":
        seeds = seeds or [0, 1, 2, 3, 4]
        for s in seeds:
            for d in DATA:
                J.append((0, cost(d), f"bash configs/tab_ts/otcfm.sh {d} {s}"))
                J.append((1, cost(d), f"bash configs/tab_ts/icfm.sh {d} {s}"))
                J.append((1, cost(d, 1.2), f"bash configs/tab_ts/mmc_flow_map.sh {d} {s}"))
                J.append((1, cost(d, 1.7), f"bash configs/tab_ts/mmc_one_step.sh {d} {s}"))
                J.append((2, cost(d), f"bash configs/tab_ts/reflow.sh {d} {s}"))
    elif item == "appendix":
        seeds = seeds or [0, 1, 2]
        for s in seeds:
            for d in DATA:
                for c, rel in (("mm_bank_frozen_nz1", 1.0), ("mm_bank_decoupled_nz1", 1.0), ("mm_bank_decoupled_nz8", 1.3),
                               ("onestep_mm_l2", 0.5), ("onestep_mm_features", 0.6), ("onestep_drift", 0.6)):
                    J.append((1, cost(d, rel), f"bash configs/appendix/{c}.sh {d} {s}"))
                J.append((2, cost(d, 0.6), f"bash configs/appendix/distillation.sh {d} {s}"))
        for s in ([3, 4] if seeds == [0, 1, 2] else []):
            for d in DATA:
                J.append((1, cost(d, 1.3), f"bash configs/appendix/mm_bank_decoupled_nz8.sh {d} {s}"))
    elif item == "block_size":
        for s in (seeds or [0, 1, 2, 3, 4]):
            for d in DATA:
                J.append((1, cost(d, 1.5), f"bash configs/appendix/mmc_block256_euler20.sh {d} {s}"))
        for s in (seeds or [0, 1]):
            for d in DATA:
                J.append((1, cost(d, 1.5), f"bash configs/appendix/mmc_block2048_euler20.sh {d} {s}"))
                J.append((1, cost(d, 1.1), f"bash configs/appendix/mmc_block256_euler5.sh {d} {s}"))
    elif item == "long":
        for s in (seeds or [0, 1, 2]):
            for d in ("energy", "etth"):
                for L in (256, 128, 64):
                    c = STEPS[d] * (1 + DIM[d] / 24 * L / 400)
                    J.append((0, c, f"bash configs/long/otcfm.sh {d} {L} {s}"))
                    J.append((1, 1.3 * c, f"bash configs/long/mm_bank_decoupled_nz8.sh {d} {L} {s}"))
                    J.append((1, c, f"bash configs/long/icfm.sh {d} {L} {s}"))
                    J.append((2, c, f"bash configs/long/reflow.sh {d} {L} {s}"))
    elif item == "energy_50k":
        for s in (seeds or [0, 1, 2]):
            for L in (256, 128, 64):
                c = 50000 * (1 + 28 * L / 400)
                J.append((1, 1.3 * c, f"bash configs/long/energy_50k_mm_bank_decoupled_nz8.sh {L} {s}"))
                J.append((1, c, f"bash configs/long/energy_50k_otcfm.sh {L} {s}"))
    elif item == "energy_dev":
        for v in ("d96_50k", "d96_100k", "d128_l2", "d128_l2_50k", "d192_50k", "d256_50k", "d128deep_50k", "l2ff", "l1ff",
                  "l1ff_d128", "d96_do10_50k", "d128_do10_50k"):
            J.append((1, 1.0, f"bash configs/long/energy_L128_dev.sh {v}"))
    elif item == "diffusion_ts":
        for n in ("energy_128", "energy", "fmri", "etth", "mujoco", "stocks", "sines"):
            J.append((1, 1.0, f"bash configs/diffusion_ts/official.sh {n} && bash configs/diffusion_ts/evaluate.sh {n}"))
    else:
        raise SystemExit(f"unknown item {item}")
    return [line for _, _, line in sorted(J, key=lambda j: (j[0], -j[1]))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("item")
    ap.add_argument("--seeds", default="", help="comma list; default = the paper's seeds for this item")
    a = ap.parse_args()
    for line in item_jobs(a.item, [int(s) for s in a.seeds.split(",")] if a.seeds else None):
        print(line)
