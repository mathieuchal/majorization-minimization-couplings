"""Print every time-series number of the paper from results/ (written by analysis/collect.py).

python analysis/tables.py [--results results] [--ada-set -1|-3] [--only tab_ts,tab_ts_corr,...]
Sections: tab_ts, tab_ts_corr, tab_ts_few, tab_ts_ablation, tab_ts_snap, tab_ts_long, text (numbers quoted in the
text of sec:exp-ts and app:ts). Values are printed in the paper's format (.006 for 0.006; mean+-std over seeds).

Conventions, as in the paper:
  * tab:ts and tab:ts-corr: 5 seeds (0-4); each seed = mean of its two independent sample draws (flows: ada95 sets
    -3/-4; MMC (one step): 1s_d3/1s_d4); std over seeds with ddof = 1; Energy snapped (q_<group>); bold = best of the
    models we trained after rounding to 3 decimals.
  * appendix tables (few-step, ablation, snap, long): 3 seeds (0-2; tab:ts-long: those available, '*' when fewer),
    std with ddof = 0; bold = lowest mean in the block.
  * tab:ts-ablation, tab:ts-snap and tab:ts-long read the first ada95 sets (-1). These reuse the training seed for
    the evaluation noise, which overlaps the persistent-bank / teacher-pair noise of the MM and ReFlow rows (README,
    "Evaluation-noise overlap"); --ada-set -3 prints the same tables on the re-drawn sets with independent noise.
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import ttest_ind

D6 = ["sines", "stocks", "etth", "mujoco", "energy", "fmri"]
H6 = ["Sines", "Stocks", "ETTh", "MuJoCo", "Energy", "fMRI"]
LONG = [(d, L) for d in ("etth", "energy") for L in (64, 128, 256)]
SNAP_ROOT = {"p1": "q_p1", "p2k1": "q_p1", "p2k8": "q_p1", "pilot": "q_pilot", "conf": "q_conf", "repconf": "q_repconf",
             "long": "q_long", "elong": "q_elong", "edev": "q_edev"}
# published values (Diffusion-TS paper: Table 1 and the long-window table), mean and 95% interval as printed there
PUB = {
    "disc": {"TimeGAN": [(.011, .008), (.102, .021), (.114, .055), (.238, .068), (.236, .012), (.484, .042)],
             "Diffusion-TS": [(.006, .007), (.067, .015), (.061, .009), (.008, .002), (.122, .003), (.167, .023)]},
    "cfid": {"TimeGAN": [(.101, .014), (.103, .013), (.300, .013), (.563, .052), (.767, .103), (1.292, .218)],
             "Diffusion-TS": [(.006, .000), (.147, .025), (.116, .010), (.013, .001), (.089, .024), (.105, .006)]},
    "corr": {"TimeGAN": [(.045, .010), (.063, .005), (.210, .006), (.886, .039), (4.010, .104), (23.502, .039)],
             "Diffusion-TS": [(.015, .004), (.004, .001), (.049, .008), (.193, .027), (.856, .147), (1.411, .042)]},
    "disc_long": [(.106, .048), (.144, .060), (.060, .030), (.078, .021), (.143, .075), (.290, .123)],
    "cfid_long": [(.631, .058), (.787, .062), (.423, .038), (.135, .017), (.087, .019), (.126, .024)],
}

M = {}  # (root, data, L, arm, seed, set) -> {metric: value}


def load(res):
    for r in csv.DictReader(open(os.path.join(res, "metrics.csv"))):
        M[(r["root"], r["data"], int(r["L"]), r["arm"], int(r["seed"]), r["set"])] = {
            k: float(r[k]) for k in ("disc", "cfid", "corr", "pred", "mean_nfe") if r[k] != ""}


def f3(v):
    s = f"{v:.3f}"
    return s[1:] if s.startswith("0.") else s


def per_seed(root, arm, d, sets, m, seeds, L=24, snap=False):
    """One value per seed: the mean over `sets` (all must exist), from the snapped group when snap."""
    r = SNAP_ROOT[root] if snap else root
    out = []
    for s in seeds:
        v = [M.get((r, d, L, arm, s, t), {}).get(m) for t in sets]
        if v and all(x is not None for x in v):
            out.append(float(np.mean(v)))
    return np.array(out)


def cell(v, ddof, bold=False, star_below=None):
    if len(v) == 0:
        return "--"
    mean = f3(v.mean())
    body = (f"\\mathbf{{{mean}}}" if bold else mean) + ("" if len(v) == 1 else f"{{\\pm}}{f3(v.std(ddof=ddof))}")
    return f"${body}$" + ("$^\\ast$" if star_below and len(v) < star_below else "")


def block(rows, ddof, rounded_ties=False, star_below=None):
    """rows: [(label, [array per column])] -> LaTeX rows; bold = best mean per column (after rounding if rounded_ties)."""
    ncol = len(rows[0][1])
    best = []
    for j in range(ncol):
        ms = [r[1][j].mean() for r in rows if len(r[1][j])]
        best.append(None if not ms else (min(round(x, 3) for x in ms) if rounded_ties else min(ms)))
    out = []
    for lab, cols in rows:
        cells = []
        for j, v in enumerate(cols):
            b = len(v) and best[j] is not None and (round(v.mean(), 3) == best[j] if rounded_ties else v.mean() == best[j])
            cells.append(cell(v, ddof, bool(b), star_below))
        out.append(f"{lab} & " + " & ".join(cells) + r" \\")
    return "\n".join(out)


def pub(lab, vals):
    return f"{lab} & " + " & ".join(f"${f3(m)}{{\\pm}}{f3(c)}$" for m, c in vals) + r" \\"


S5, S3 = range(5), range(3)
FLOW_ADA = ("nfe-3", "nfe-4")
MAIN = [("OT-CFM", "p1", "otcfm", FLOW_ADA), ("ReFlow$^\\dagger$", "p1", "reflow", FLOW_ADA),
        ("MMC (flow map)", "pilot", "b2048e5a", FLOW_ADA), ("MMC (one step)", "repconf", "mmrep_n256k4", ("1s_d3", "1s_d4"))]


def tab_ts(args):
    print("%%% tab:ts (5 seeds, two draws per seed, Energy snapped)")
    for m, name in (("disc", "Discriminative score"), ("cfid", "Context-FID")):
        print(f"%% {name}")
        for lab in ("TimeGAN", "Diffusion-TS"):
            print(pub(lab, PUB[m][lab]))
        rows = [(lab, [per_seed(r, a, d, sets, m, S5, snap=d == "energy") for d in D6]) for lab, r, a, sets in MAIN]
        print(block(rows, ddof=1, rounded_ties=True))


def tab_ts_corr(args):
    print("%%% tab:ts-corr (5 seeds, two draws per seed, Energy snapped)")
    for lab in ("TimeGAN", "Diffusion-TS"):
        print(pub(lab + " (published)", PUB["corr"][lab]))
    rows = [("I-CFM", "p1", "icfm", FLOW_ADA)] + MAIN
    rows = [(lab, [per_seed(r, a, d, sets, "corr", S5, snap=d == "energy") for d in D6]) for lab, r, a, sets in rows]
    print(block(rows, ddof=1, rounded_ties=True))


BANK = [("MM, frozen $n_z{=}1$", "p1", "mmflow"), ("MM, $n_z{=}1$", "p2k1", "mmflow_k1dec"),
        ("MM, $n_z{=}8$", "p2k8", "mmflow_k8dec")]


def tab_ts_few(args):
    print("%%% tab:ts-few (disc, 3 seeds, Energy raw)")
    four = [("OT-CFM", "p1", "otcfm"), ("ReFlow$^\\dagger$", "p1", "reflow")] + BANK
    one = [("OT-CFM", "p1", "otcfm"), ("Distillation$^\\dagger$", "p1", "distill"), ("ReFlow$^\\dagger$", "p1", "reflow"),
           ("One-step MM ($\\ell_2$)", "p1", "mm_none"), ("One-step MM (features)", "p1", "mm_ssl"),
           ("One-step drift", "p1", "drift_none")] + BANK
    for title, rows, k in (("4 Euler steps", four, "nfe4"), ("1 step", one, "nfe1")):
        print(f"%% {title}")
        print(block([(lab, [per_seed(r, a, d, (k,), "disc", S3) for d in D6]) for lab, r, a in rows], ddof=0))


def tab_ts_ablation(args):
    ada = f"nfe{args.ada_set}"
    print(f"%%% tab:ts-ablation (disc ada95 set {args.ada_set} / Euler-100, 3 seeds; last column Energy snapped)")
    labs = {"p1": "frozen, $n_z{=}1$", "p2k1": "decoupled, $n_z{=}1$", "p2k8": "decoupled, $n_z{=}8$"}
    for _, r, a in BANK:
        cells = [f"${f3(per_seed(r, a, d, (ada,), 'disc', S3).mean())}/{f3(per_seed(r, a, d, ('nfe100',), 'disc', S3).mean())}$"
                 for d in D6]
        cells.append(f"${f3(per_seed(r, a, 'energy', (ada,), 'disc', S3, snap=True).mean())}/"
                     f"{f3(per_seed(r, a, 'energy', ('nfe100',), 'disc', S3, snap=True).mean())}$")
        print(f"{labs[r]} & " + " & ".join(cells) + r" \\")
    plans = defaultdict(list)
    path = os.path.join(args.results, "plan_stats.csv")
    for row in csv.DictReader(open(path)):
        if int(row["seed"]) in S3:
            plans[(row["root"], row["data"])].append(float(row["final_changed"]))
    for r, lab in (("p1", "frozen, $n_z{=}1$"), ("p2k1", "decoupled, $n_z{=}1$")):
        print(f"re-assigned ({lab}) & " + " & ".join(f"${np.mean(plans[(r, d)]):.2f}$".replace("$0.", "$.") for d in D6) + r" & \\")


def tab_ts_snap(args):
    ada = f"nfe{args.ada_set}"
    print(f"%%% tab:ts-snap (Energy L = 24 snapped, ada95 set {args.ada_set}, 3 seeds; Diffusion-TS: our 1-seed run)")
    rows = [("Diffusion-TS", "p1", "diffts", "nfe1000", (0,)), ("I-CFM", "p1", "icfm", ada, S3),
            ("OT-CFM", "p1", "otcfm", ada, S3), ("ReFlow$^\\dagger$", "p1", "reflow", ada, S3)]
    rows += [(lab, r, a, ada, S3) for lab, r, a in BANK]
    print(block([(lab, [per_seed(r, a, "energy", (t,), m, ss, snap=True) for m in ("disc", "cfid", "corr")])
                 for lab, r, a, t, ss in rows], ddof=0))


def tab_ts_long(args):
    ada = f"nfe{args.ada_set}"
    print(f"%%% tab:ts-long (raw, ada95 set {args.ada_set}, seeds 0-2 where available, '*' = fewer seeds)")
    arms = [("I-CFM", "icfm"), ("OT-CFM", "otcfm"), ("ReFlow$^\\dagger$", "reflow"), ("MM, $n_z{=}8$", "mmflow_k8dec")]
    for m in ("disc", "cfid"):
        print(f"%% {m}")
        print(pub("Diffusion-TS (published)", PUB[m + "_long"]))
        print(block([(lab, [per_seed("long", a, d, (ada,), m, S3, L=L) for d, L in LONG]) for lab, a in arms],
                    ddof=0, star_below=3))


def welch_rows(title, arms, seeds, cols):
    print(f"  {title}")
    vals = {lab: [per_seed(r, a, d, sets, m, seeds, snap=d == "energy") for d, sets, m in cols] for lab, r, a, sets in arms}
    ref = arms[0][0]
    for lab, *_ in arms:
        cells = []
        for k, v in enumerate(vals[lab]):
            p = ""
            if lab != ref and len(v) > 1 and len(vals[ref][k]) > 1:
                p = f" p{ttest_ind(vals[ref][k], v, equal_var=False).pvalue:.2f}"
            cells.append(f"{f3(v.mean())}+-{f3(v.std(ddof=1)) if len(v) > 1 else '0'}({len(v)}){p}" if len(v) else "-")
        print(f"    {lab:26s}" + "  ".join(f"{c:>20s}" for c in cells))


def text(args):
    print("%%% text of sec:exp-ts and app:ts")
    # Diffusion-TS reproduction (Data and metrics)
    dts = [per_seed("p1", "diffts", d, (k,), "disc", (0,)) for d, k in
           zip(D6, ("nfe500", "nfe500", "nfe500", "nfe1000", "nfe1000", "nfe1000"))]
    print("Diffusion-TS re-run (official code, 1 seed), disc:", "/".join(f3(v.mean()) if len(v) else "-" for v in dts))
    # sampler
    for lab, r, a, sets in (("OT-CFM", "p1", "otcfm", ("nfe-1", "nfe-3", "nfe-4")), ("I-CFM", "p1", "icfm", ("nfe-1", "nfe-3", "nfe-4")),
                            ("MMC (flow map)", "pilot", "b2048e5a", FLOW_ADA), ("ReFlow", "p1", "reflow", ("nfe-1", "nfe-3", "nfe-4"))):
        n = [v["mean_nfe"] for k, v in M.items() if k[0] == r and k[3] == a and k[5] in sets and k[2] == 24 and "mean_nfe" in v]
        print(f"ada95 sampler, mean NFE per set, {lab}: {min(n):.0f}-{max(n):.0f}")
    e = {k: per_seed("p1", "otcfm", "fmri", (k,), "disc", (0,)) for k in ("nfe100", "nfe0", "nfe095", "nfe-1", "nfe-3")}
    print("fMRI OT-CFM seed 0, disc: Euler-100 {} | dopri5 to .999 {} | dopri5 to .95 {} (same sampler: set -1 {}, set -3 {})"
          .format(*[f3(v.mean()) if len(v) else "-" for v in e.values()]))
    cols = [(d, FLOW_ADA, m) for m in ("disc", "cfid") for d in D6]
    print("MMC (flow map) vs other MMC variants (mean+-sd over seeds, each seed = mean of draws -3/-4; Energy snapped; "
          "p = Welch vs MMC); columns: disc " + "/".join(H6) + ", then Context-FID")
    mmc = ("MMC (blocks 2048, Euler-5)", "pilot", "b2048e5a", FLOW_ADA)
    welch_rows("5 seeds: blocks 256 / Euler-20, and the persistent pool (n_z = 8, decoupled)",
               [mmc, ("blocks 256, Euler-20", "conf", "fresh256a", FLOW_ADA), ("pool n_z=8 decoupled", "p2k8", "mmflow_k8dec", FLOW_ADA)],
               S5, cols)
    welch_rows("2-seed pilot (seeds 0-1), 2x2 block size x endpoint Euler steps",
               [mmc, ("blocks 2048, Euler-20", "pilot", "b2048a", FLOW_ADA), ("blocks 256, Euler-5", "pilot", "b256e5a", FLOW_ADA),
                ("blocks 256, Euler-20", "conf", "fresh256a", FLOW_ADA)], range(2), cols)
    # one-step MMC paragraph
    one = ("1s_d3", "1s_d4")
    raw = per_seed("repconf", "mmrep_n256k4", "energy", one, "disc", S5)
    snp = per_seed("repconf", "mmrep_n256k4", "energy", one, "disc", S5, snap=True)
    print(f"MMC (one step) Energy disc: raw {f3(raw.mean())}, snapped {f3(snp.mean())}; Context-FID snapped "
          f"{f3(per_seed('repconf', 'mmrep_n256k4', 'energy', one, 'cfid', S5, snap=True).mean())}")
    for m in ("disc", "cfid"):
        print(f"one-step rows, {m} " + "/".join(H6) + " (Energy raw):")
        for lab, r, a, sets, ss in (("MMC (one step), 5 seeds", "repconf", "mmrep_n256k4", one, S5),
                                    ("attraction only (One-step MM l2), 3 seeds", "p1", "mm_none", ("nfe1",), S3),
                                    ("ReFlow 1 step, 3 seeds", "p1", "reflow", ("nfe1",), S3),
                                    ("ReFlow 1 step, 5 seeds", "p1", "reflow", ("nfe1",), S5),
                                    ("Distillation, 3 seeds", "p1", "distill", ("nfe1",), S3)):
            print(f"    {lab:42s}" + "/".join(f3(per_seed(r, a, d, sets, m, ss).mean()) for d in D6))
    # discrete channels of Energy
    for a in ("icfm", "otcfm"):
        print(f"raw Energy disc per seed (set -1), {a}:", [f3(x) for x in per_seed("p1", a, "energy", ("nfe-1",), "disc", S3)])
    print("Diffusion-TS Energy disc raw -> snapped: L = 24 {} -> {}, L = 128 {} -> {}".format(
        f3(per_seed("p1", "diffts", "energy", ("nfe1000",), "disc", (0,)).mean()),
        f3(per_seed("p1", "diffts", "energy", ("nfe1000",), "disc", (0,), snap=True).mean()),
        f3(per_seed("edev", "diffts", "energy", ("nfe1000",), "disc", (0,), L=128).mean()),
        f3(per_seed("edev", "diffts", "energy", ("nfe1000",), "disc", (0,), L=128, snap=True).mean())))
    # wall-clock
    path = os.path.join(args.results, "wallclock.csv")
    if os.path.exists(path):
        W = list(csv.DictReader(open(path)))
        print("wall-clock (s/step, steps 500-1499; ratio to OT-CFM of the same benchmark run):")
        for b in sorted({w["bench"] for w in W}):
            for d in ("etth", "energy", "fmri"):
                ref = [float(w["s_per_step"]) for w in W if w["bench"] == b and w["data"] == d and w["arm"] == "otcfm"][0]
                cells = [f"{w['arm']} {float(w['s_per_step']):.3f} ({float(w['s_per_step']) / ref:.2f}x)"
                         for w in W if w["bench"] == b and w["data"] == d]
                print(f"    {b:16s} {d:7s} " + ", ".join(cells))
    # endpoint solvers / block sizes
    path = os.path.join(args.results, "diag_ends.json")
    if os.path.exists(path):
        R = json.load(open(path))
        ds = [d for d in D6 if d in R]
        print("endpoint solvers (seed-0 model, blocks of 256 / Euler-20), regret of the block-256 plan vs the exact one:")
        for s in ("euler5", "euler20", "dopri5_0.001"):
            print(f"    {s:13s} regret256 " + " ".join(f"{R[d]['solvers'][s]['regret256']:.4f}" for d in ds)
                  + "   nfe " + " ".join(f"{R[d]['solvers'][s]['nfe']:.0f}" for d in ds))
        print("    block 2048 vs 256, matched cost change: " + " ".join(
            f"{d} {R[d]['blocks']['2048']['cost'] / R[d]['blocks']['256']['cost'] - 1:+.3f}" for d in ds)
              + " | LSAP wall per pool (s): " + " ".join(f"{R[d]['blocks']['2048']['lsap_wall']:.2f}" for d in ds))
    # long windows text
    print("long windows, Euler-4 Context-FID, ETTh 64/128/256 (seeds 0-2):")
    for lab, a in (("OT-CFM", "otcfm"), ("ReFlow", "reflow"), ("MM n_z=8", "mmflow_k8dec")):
        print(f"    {lab:9s}" + " ".join(f3(per_seed("long", a, "etth", ("nfe4",), "cfid", S3, L=L).mean()) for L in (64, 128, 256)))
    print("Energy long windows, snapped, disc ada95 -1 / Euler-100 and Context-FID ada95 -1, L = 64/128/256 (seeds 0-2):")
    for lab, r, a in (("OT-CFM 25k", "long", "otcfm"), ("MM n_z=8 25k", "long", "mmflow_k8dec"),
                      ("OT-CFM 50k", "elong", "otcfm"), ("MM n_z=8 50k", "elong", "mmflow_k8dec")):
        cells = []
        for L in (64, 128, 256):
            x, y = (per_seed(r, a, "energy", (k,), "disc", S3, L=L, snap=True) for k in ("nfe-1", "nfe100"))
            c = per_seed(r, a, "energy", ("nfe-1",), "cfid", S3, L=L, snap=True)
            cells.append(f"{f3(x.mean()) if len(x) else '-'}/{f3(y.mean()) if len(y) else '-'} ({len(x)}) {f3(c.mean()) if len(c) else '-'}")
        print(f"    {lab:13s}" + " | ".join(cells))
    print("Energy L = 128 OT-CFM development runs (seed 0), snapped, disc ada95 -1 / Euler-100, Context-FID -1 / Euler-100:")
    for a in sorted({k[3] for k in M if k[0] == "q_edev" and k[3] != "diffts"}):
        v = [per_seed("edev", a, "energy", (k,), m, (0,), L=128, snap=True) for m in ("disc", "cfid") for k in ("nfe-1", "nfe100")]
        print(f"    {a:24s}" + "  ".join(f"{f3(x.mean()) if len(x) else '-'}" for x in v))


SECTIONS = dict(tab_ts=tab_ts, tab_ts_corr=tab_ts_corr, tab_ts_few=tab_ts_few, tab_ts_ablation=tab_ts_ablation,
                tab_ts_snap=tab_ts_snap, tab_ts_long=tab_ts_long, text=text)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
    ap.add_argument("--ada-set", dest="ada_set", default="-1", choices=["-1", "-3"])
    ap.add_argument("--only", default=",".join(SECTIONS))
    args = ap.parse_args()
    load(args.results)
    for s in args.only.split(","):
        SECTIONS[s](args)
        print()
