"""Collect the run outputs behind the paper into small summary files (results/), read by analysis/tables.py.

python analysis/collect.py [--runs runs] [--out results] [--all]
  metrics.csv     one row per evaluated sample set: root, data, L, arm, seed, set, disc, cfid, corr, pred, mean_nfe
                  (root = run group directory, q_<root> = Energy with its discrete channels snapped; set = nfe<k>
                  for fake_nfe<k>.npy: k > 0 Euler steps, -1/-3/-4 the ada95 draws, 0/095 dopri5 to t = .999/.95,
                  500/1000 official Diffusion-TS samples; 1s_d3/1s_d4 the two one-step MMC draws)
  plan_stats.csv  last Minimize step of every persistent-bank run: fraction of the plan re-assigned, plan cost
  wallclock.csv   configs/diagnostics/wallclock.sh runs: s/step over steps 500-1499, pool wait / build time, plan cost
  diag_ends.json  configs/diagnostics/endpoint_solvers.sh outputs, per dataset
Only the run groups and arms used in the paper are collected, unless --all.
"""
import argparse
import csv
import glob
import json
import os

PAPER = {  # run group -> arms read by analysis/tables.py
    "p1": {"icfm", "otcfm", "reflow", "distill", "mm_none", "mm_ssl", "drift_none", "mmflow", "diffts"},
    "p2k1": {"mmflow_k1dec"}, "p2k8": {"mmflow_k8dec"},
    "pilot": {"b2048e5a", "b2048a", "b256e5a"}, "conf": {"fresh256a"}, "repconf": {"mmrep_n256k4"},
    "long": {"icfm", "otcfm", "reflow", "mmflow_k8dec"}, "elong": {"otcfm", "mmflow_k8dec"},
    "edev": {"diffts"} | {f"otcfm_{v}" for v in ("d96_50k", "d96_100k", "d128_l2", "d128_l2_50k", "d192_50k", "d256_50k",
                                                 "d128deep_50k", "l2ff", "l1ff", "l1ff_d128", "d96_do10_50k",
                                                 "d128_do10_50k")},
}
PAPER.update({"q_" + k: v for k, v in list(PAPER.items())})
PAPER["q_p1"] = PAPER["p1"] | PAPER["p2k1"] | PAPER["p2k8"]  # snapped Energy of p1, p2k1 and p2k8 lives in q_p1
BENCH = ("bench_plan", "bench_plan_1129")


def split_data(s):
    """'etth' -> ('etth', 24), 'energy_L128' -> ('energy', 128)."""
    return (s.split("_L")[0], int(s.split("_L")[1])) if "_L" in s else (s, 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--all", action="store_true", help="collect every run group and arm found")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for f in sorted(glob.glob(os.path.join(a.runs, "*", "*", "*", "fake_*.npy.metrics.json"))):
        root, dd, run, name = f.split(os.sep)[-4:]
        arm, seed = run.rsplit("_s", 1)
        if not a.all and arm not in PAPER.get(root, ()):
            continue
        if not a.all and root.endswith("edev") and dd != "energy_L128":
            continue
        data, L = split_data(dd)
        tag = name[len("fake_"):-len(".npy.metrics.json")]
        r = json.load(open(f))
        nfe = ""
        k = tag[3:] if tag.startswith("nfe") else None
        raw_dir = os.path.join(a.runs, root[2:] if root.startswith("q_") else root, dd, run)
        if k is not None and os.path.exists(os.path.join(raw_dir, f"ode_nfe{k}.json")):
            nfe = json.load(open(os.path.join(raw_dir, f"ode_nfe{k}.json")))["mean_nfe"]
        rows.append(dict(root=root, data=data, L=L, arm=arm, seed=int(seed), set=tag,
                         **{m: (repr(float(r[m])) if m in r else "") for m in ("disc", "cfid", "corr", "pred")}, mean_nfe=nfe))
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "evaluated sets ->", os.path.join(a.out, "metrics.csv"))

    plans = []
    for root in ("p1", "p2k1", "p2k8"):
        for f in sorted(glob.glob(os.path.join(a.runs, root, "*", "*", "log.jsonl"))):
            dd, run = f.split(os.sep)[-3:-1]
            arm, seed = run.rsplit("_s", 1)
            if not arm.startswith("mmflow"):
                continue
            mn = [json.loads(line) for line in open(f) if '"minimize"' in line]
            if mn:
                data, L = split_data(dd)
                plans.append(dict(root=root, data=data, L=L, arm=arm, seed=int(seed), rounds=len(mn),
                                  final_changed=f"{mn[-1].get('changed', float('nan')):.4f}",
                                  final_cost=f"{mn[-1]['cost_new']:.6g}"))
    if plans:
        with open(os.path.join(a.out, "plan_stats.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(plans[0]))
            w.writeheader()
            w.writerows(plans)
        print(len(plans), "bank runs ->", os.path.join(a.out, "plan_stats.csv"))

    bench = []
    for b in BENCH:
        for f in sorted(glob.glob(os.path.join(a.runs, b, "*", "*", "log.jsonl"))):
            d, arm = f.split(os.sep)[-3:-1]
            L_ = [json.loads(line) for line in open(f)]
            tr = [x for x in L_ if x["kind"] == "train"]
            if not tr or tr[-1]["step"] != 1499:
                continue
            sps = (tr[-1]["time"] - tr[1]["time"]) / (tr[-1]["step"] - tr[1]["step"])  # steps 500-1499
            mn = [x for x in L_ if x["kind"] == "minimize"][1:]
            bench.append(dict(bench=b, data=d, arm=arm, s_per_step=f"{sps:.4f}",
                              pool_wait_max=f"{max(m['pool_time'] for m in mn):.2f}" if mn else "",
                              build_mean=f"{sum(m.get('build_time', 0) for m in mn) / len(mn):.2f}" if mn else "",
                              plan_cost=f"{mn[-1]['cost_new']:.4f}" if mn else ""))
    if bench:
        with open(os.path.join(a.out, "wallclock.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(bench[0]))
            w.writeheader()
            w.writerows(bench)
        print(len(bench), "benchmark runs ->", os.path.join(a.out, "wallclock.csv"))

    diag = {}
    for f in sorted(glob.glob(os.path.join(a.runs, "diag_ends", "*", "diag_ends.json"))):
        r = json.load(open(f))
        diag[r["data"]] = r
    if diag:
        json.dump(diag, open(os.path.join(a.out, "diag_ends.json"), "w"), indent=1)
        print(len(diag), "datasets ->", os.path.join(a.out, "diag_ends.json"))


if __name__ == "__main__":
    main()
