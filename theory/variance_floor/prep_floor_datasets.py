"""SVHN (cropped digits, torchvision) and CelebA (aligned, official split, centre crop 140 -> 32x32 bicubic)
as uint8 arrays [N, 3, 32, 32] + labels in $FLOOR_DATA/{svhn,celeba32}_{train,test}.npz (default FLOOR_DATA:
theory/data), the files read by exp_floor_scaling.py (FastNpz)."""
import glob
import io
import os
from multiprocessing import Pool

import numpy as np

OUT = os.environ.get("FLOOR_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
os.makedirs(OUT, exist_ok=True)


def svhn():
    import torchvision
    for split in ("train", "test"):
        ds = torchvision.datasets.SVHN(f"{OUT}/svhn", split=split, download=True)
        np.savez(f"{OUT}/svhn_{split}.npz", x=ds.data, y=np.asarray(ds.labels, np.int64))
        print("svhn", split, ds.data.shape, np.bincount(ds.labels), flush=True)


def dec(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert("RGB")
    w, h = im.size
    l, t = (w - 140) // 2, (h - 140) // 2
    return np.asarray(im.crop((l, t, l + 140, t + 140)).resize((32, 32), Image.BICUBIC)).transpose(2, 0, 1)


def celeba():
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    d = snapshot_download("flwrlabs/celeba", repo_type="dataset", local_dir=f"{OUT}/celeba_hf",
                          allow_patterns=["img_align+identity+attr/train-*", "img_align+identity+attr/test-*"])
    for split in ("train", "test"):
        imgs = []
        with Pool(64) as p:
            for f in sorted(glob.glob(f"{d}/img_align+identity+attr/{split}-*.parquet")):
                col = pq.read_table(f, columns=["image"]).column("image").to_pylist()
                imgs += p.map(dec, [c["bytes"] for c in col], chunksize=128)
        x = np.stack(imgs)
        np.savez(f"{OUT}/celeba32_{split}.npz", x=x, y=np.zeros(len(x), np.int64))
        print("celeba32", split, x.shape, flush=True)


if __name__ == "__main__":
    svhn()
    celeba()
    open(f"{OUT}/prep_ok", "w").close()
