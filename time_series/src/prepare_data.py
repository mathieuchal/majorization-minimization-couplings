"""Write the training windows that ts_mm.py / ts_eval.py / quantize.py read (added for the release).

python src/prepare_data.py --data etth [--L 24]
  -> <Diffusion-TS>/OUTPUT/<run>/samples/<stem>_<L>_train.npy, run = <data> (L = 24) or <data>_<L> (long windows)

The files are exactly the ones the official Diffusion-TS code writes when it builds its training set (main.py ->
build_dataloader -> the train_dataset of Config/<cfg>.yaml with save2npy: True): all stride-1 windows of length L,
min-max scaled per channel, saved in [0, 1] (Sines: sine_ground_truth_*; MuJoCo is simulated with dm_control). In the
research runs the L = 24 files were written as a side effect of the official Diffusion-TS reproduction runs
(scripts/run_diffusion_ts.sh) and the long-window files (L = 64/128/256) by the same dataset class with the window
overridden, which is what this script does. Requires Data/datasets/ inside the Diffusion-TS clone (see README).
"""
import argparse
import os
import sys
from pathlib import Path

DTS = Path(os.environ.get("DIFFUSION_TS_DIR", Path(__file__).resolve().parent.parent / "third_party" / "Diffusion-TS"))
CFG = {"sines": "sines", "stocks": "stocks", "etth": "etth", "mujoco": "mujoco", "energy": "energy", "fmri": "fmri"}

p = argparse.ArgumentParser()
p.add_argument("--data", required=True, help="sines|stocks|etth|mujoco|energy|fmri")
p.add_argument("--L", type=int, default=24)
args = p.parse_args()

os.chdir(DTS)  # the configs' data_root paths are relative to the Diffusion-TS root
sys.path.insert(0, str(DTS))
from Utils.io_utils import instantiate_from_config, load_yaml_config, seed_everything  # noqa: E402

seed_everything(12345)  # main.py's default --seed (the dataset classes also seed their own RNG use)
cfg = load_yaml_config(f"Config/{CFG[args.data]}.yaml")
td = cfg["dataloader"]["train_dataset"]
td["params"]["window"] = args.L
run = args.data if args.L == 24 else f"{args.data}_{args.L}"
td["params"]["output_dir"] = os.path.join("OUTPUT", run)
ds = instantiate_from_config(td)
print(args.data, "L =", args.L, "->", os.path.join(DTS, "OUTPUT", run, "samples"), "windows:", len(ds))
