"""ImageNet 32x32 for the floor-scaling study: the ImageNet-1k copy used by Priming (256x256 centre-cropped PNGs in
Arrow shards, $IMAGENET_ARROW_DIR: 505 train shards data-*.arrow + val/ 12 shards) box-downsampled 8x to 32x32
(exact 8x8 means, the downsampled-ImageNet recipe of Chrabaszcz et al. 2017). Unconditional: y = 0 for every image
(1000 classes x ~1281 images is too small a pool per class); the class labels are kept as `label`.
Writes $FLOOR_DATA/imagenet32_{train,test}.npz (x uint8 [N, 3, 32, 32], y, label); test = the 50k val images.
Default FLOOR_DATA: theory/data; default IMAGENET_ARROW_DIR: theory/data/imagenet-latents-images."""
import glob
import io
import os
from multiprocessing import Pool

import numpy as np
import pyarrow as pa

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
SRC = os.environ.get("IMAGENET_ARROW_DIR", os.path.join(_DATA, "imagenet-latents-images"))
OUT = os.environ.get("FLOOR_DATA", _DATA)


def shard(f):
    from PIL import Image
    t = pa.ipc.open_stream(open(f, "rb")).read_all()
    xs = []
    for im in t.column("image").to_pylist():
        im = Image.open(io.BytesIO(im["bytes"])).convert("RGB")
        w, h = im.size
        s = min(w, h)
        if (w, h) != (256, 256):
            im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        xs.append(np.asarray(im.resize((32, 32), Image.BOX)).transpose(2, 0, 1))
    return np.stack(xs), np.asarray(t.column("label").to_pylist(), np.int64)


if __name__ == "__main__":
    for split, pat in (("test", f"{SRC}/val/data-*.arrow"), ("train", f"{SRC}/data-*.arrow")):
        files = sorted(glob.glob(pat))
        with Pool(48) as p:
            parts = p.map(shard, files, chunksize=1)
        x = np.concatenate([a for a, _ in parts]); lab = np.concatenate([b for _, b in parts])
        np.savez(f"{OUT}/imagenet32_{split}.npz", x=x, y=np.zeros(len(x), np.int64), label=lab)
        print("imagenet32", split, x.shape, "classes", len(np.unique(lab)), "mean", x.mean() / 255, flush=True)
    open(f"{OUT}/imagenet32_ok", "w").close()
