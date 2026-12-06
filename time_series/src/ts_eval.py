"""Official Diffusion-TS metrics on a generated set (5 iterations each, as in the paper / notebooks).

python ts_eval.py --data energy --fake runs/.../fake_nfe1.npy [--metrics disc,pred,cfid,corr] [--iters 5]
Writes <fake>.metrics.json. TF (discriminative / predictive, TimeGAN code) runs on CPU so it never
competes for GPU memory; Context-FID (TS2Vec) runs on the visible GPU.
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # TimeGAN metrics need tf1 GRUCell (pip tf-keras)
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import scipy.stats  # noqa: E402

DTS = Path(os.environ.get("DIFFUSION_TS_DIR", Path(__file__).resolve().parent.parent / "third_party" / "Diffusion-TS"))  # $DIFFUSION_TS_DIR, default time_series/third_party/Diffusion-TS
sys.path.insert(0, str(DTS))

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--L", type=int, default=24)
p.add_argument("--fake", required=True)
p.add_argument("--metrics", default="disc,pred,cfid,corr")
p.add_argument("--iters", type=int, default=5)
p.add_argument("--ori", default="", help="override the reference set (default: the full Diffusion-TS train windows)")
args = p.parse_args()

stems = {"sines": "sine_ground_truth", "stocks": "stock_norm_truth", "etth": "etth_norm_truth",
         "mujoco": "mujoco_norm_truth", "energy": "energy_norm_truth", "fmri": "fMRI_norm_truth"}
run = args.data if args.L == 24 else f"{args.data}_{args.L}"
ori = np.load(args.ori or DTS / "OUTPUT" / run / "samples" / f"{stems[args.data]}_{args.L}_train.npy").astype(np.float32)
fake = np.load(args.fake)[: len(ori)].astype(np.float32)
assert fake.shape[1:] == ori.shape[1:], (fake.shape, ori.shape)
ms = args.metrics.split(",")
res = {"n_ori": len(ori), "n_fake": len(fake)}


def summ(name, vals):
    vals = np.asarray(vals, dtype=float)
    ci = scipy.stats.t.ppf(0.975, len(vals) - 1) * scipy.stats.sem(vals) if len(vals) > 1 else 0.0
    res[name] = float(vals.mean())
    res[name + "_ci"] = float(ci)
    res[name + "_all"] = vals.tolist()
    print(f"{name}: {vals.mean():.4f} ± {ci:.4f}", flush=True)


if "disc" in ms or "pred" in ms:
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.compat.v1.disable_eager_execution()
    from Utils.discriminative_metric import discriminative_score_metrics
    from Utils.predictive_metric import predictive_score_metrics
    if "disc" in ms:
        summ("disc", [discriminative_score_metrics(ori, fake)[0] for _ in range(args.iters)])
    if "pred" in ms:
        summ("pred", [predictive_score_metrics(ori, fake) for _ in range(args.iters)])

if "cfid" in ms:
    from Utils.context_fid import Context_FID
    summ("cfid", [Context_FID(ori, fake) for _ in range(args.iters)])

if "corr" in ms:
    import torch
    from Utils.cross_correlation import CrossCorrelLoss
    xr, xf = torch.from_numpy(ori), torch.from_numpy(fake)
    size = int(len(xr) / args.iters)
    vals = []
    for _ in range(args.iters):
        ri, fi = np.random.randint(0, len(xr), size), np.random.randint(0, len(xf), size)
        vals.append(CrossCorrelLoss(xr[ri], name="CrossCorrelLoss").compute(xf[fi]).item())
    summ("corr", vals)

# memorisation probe (only when the run held out data): NN distance generated->train vs held-out->train
split_path = Path(args.fake).parent / "split.npz"
if split_path.exists():
    import torch
    sp = np.load(split_path)
    held = torch.tensor(ori[sp["ho_idx"]]).flatten(1).cuda()
    train = torch.tensor(ori[sp["tr_idx"]]).flatten(1).cuda()
    gen = torch.tensor(fake[: len(held)]).flatten(1).cuda()
    nn = lambda a: torch.cat([torch.cdist(a[i:i + 2048], train).min(1).values for i in range(0, len(a), 2048)]).mean().item()
    res["nn_gen_train"], res["nn_held_train"] = nn(gen), nn(held)
    res["mem_ratio"] = res["nn_gen_train"] / res["nn_held_train"]
    print("mem_ratio", res["mem_ratio"])

json.dump(res, open(str(args.fake) + ".metrics.json", "w"))
