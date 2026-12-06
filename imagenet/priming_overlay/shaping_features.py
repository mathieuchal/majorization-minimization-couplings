"""Step 1 of the shaped-source statistics: the lowest K x K orthonormal DCT-II band of every ImageNet training image
(CPU only). Images are read from Priming's prepared dataset (data/imagenet/imagenet-latents-images, the 256 x 256 images
of post-training), mapped to [-1, 1] as ToTensor * 2 - 1, unflipped. shaping_stats.py takes the class means of these
bands (mu_band) from this cache.

    CUDA_VISIBLE_DEVICES= nice -n 19 python shaping_features.py --out data/shaping --k 16

-> {out}/features_k{K}.npy [1281167, 3, K, K] float32 and {out}/labels.npy [1281167] int16.
(Extracted from the research script that also built the coupled-noise tables of an unreported pretraining pilot; the
`features` step is unchanged.)
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")                # one BLAS thread per worker process
import numpy as np

DATA = "data/imagenet/imagenet-latents-images"
N_TRAIN = 1281167


def dct_rows(k, n=256):
    """Rows 0..k-1 of the orthonormal DCT-II matrix (scipy.fft.dct(norm='ortho') convention)."""
    i = np.arange(n)
    f = np.arange(k)[:, None]
    d = np.sqrt(2. / n) * np.cos(np.pi * (2 * i + 1) * f / (2 * n))
    d[0] /= np.sqrt(2.)
    return d


def image_band(img, dk):
    """img: uint8 [H, W, 3] -> lowest k x k DCT coefficients [3, k, k] of the image in [-1, 1] (as ToTensor * 2 - 1)."""
    x = img.astype(np.float64).transpose(2, 0, 1) / 127.5 - 1.
    return dk @ x @ dk.T                                      # [3, k, k]; BLAS (a 3-operand einsum is ~100x slower)


def _features_chunk(args):
    start, stop, k = args
    from datasets import load_from_disk
    data = load_from_disk(DATA)
    dk = dct_rows(k)
    out = np.empty((stop - start, 3, k, k), np.float32)
    labels = np.empty(stop - start, np.int16)
    for j, i in enumerate(range(start, stop)):
        row = data[i]
        img = np.asarray(row["image"].convert("RGB"))
        if img.shape != (256, 256, 3):
            raise ValueError(f"image {i}: {img.shape}")
        out[j] = image_band(img, dk)
        labels[j] = row["label"]
    return start, out, labels


def features(out, k, workers):
    out.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(out / f"features_k{k}.npy", mode="w+", dtype=np.float32, shape=(N_TRAIN, 3, k, k))
    labels = np.empty(N_TRAIN, np.int16)
    chunks = [(a, min(a + 2000, N_TRAIN), k) for a in range(0, N_TRAIN, 2000)]
    with Pool(workers) as pool:
        for n, (start, f, lab) in enumerate(pool.imap_unordered(_features_chunk, chunks)):
            feats[start:start + len(f)] = f
            labels[start:start + len(f)] = lab
            if n % 100 == 0:
                print(f"features: {n}/{len(chunks)} chunks", flush=True)
    feats.flush()
    np.save(out / "labels.npy", labels)
    counts = np.bincount(labels, minlength=1000)
    print(f"features_k{k}: {N_TRAIN} images, classes {counts.min()}-{counts.max()} images", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/shaping")
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--workers", type=int, default=150)
    a = p.parse_args()
    features(Path(a.out), a.k, a.workers)


if __name__ == "__main__":
    main()
