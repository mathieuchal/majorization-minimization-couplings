"""Fig. 1 (right), images/imagenet_samples_mmgc.png: 4 x 4 grid of hand-picked one-step samples of per-feature MMC
m = 4 post-trained from Priming-L-160 (run l160_mmc_m4, step 25000, EMA weights, white noise, no guidance). Tile t of
class c has seed 1000 * c + t (gen_class_candidates.py; the research candidates were 36 tiles per class, batch 6, CPU).
The order is a fixed colour sweep read row by row. Writes the grid (256 px tiles, 3 px white gaps, 1033 x 1033) and a
JSON of the cells.

    python analysis/samples/make_fig1_grid.py --tiles <candidates>/tiles --out figures/imagenet_samples_mmgc.png
"""
import argparse
import json
from pathlib import Path

from PIL import Image

# (name, class, tile), row-major
GRID = [("fire engine", 555, 24), ("agaric", 992, 15), ("sea anemone", 108, 27), ("red fox", 277, 0),
        ("golden retriever", 207, 2), ("orange", 950, 32), ("leopard", 288, 0), ("rapeseed", 984, 16),
        ("hummingbird", 94, 5), ("castle", 483, 1), ("chameleon", 47, 31), ("megalith", 649, 0),
        ("volcano", 980, 15), ("daisy", 985, 5), ("dragonfly", 319, 12), ("jellyfish", 107, 16)]
N, S, GAP = 4, 256, 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True, help="tiles/ directory written by gen_class_candidates.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tiles = Path(a.tiles)
    W = N * S + (N - 1) * GAP
    im = Image.new("RGB", (W, W), "white")
    for i, (name, c, t) in enumerate(GRID):
        (p,) = tiles.glob(f"c{c:03d}_*_t{t:02d}_s{1000 * c + t}.png")
        r, q = divmod(i, N)
        im.paste(Image.open(p).convert("RGB"), (q * (S + GAP), r * (S + GAP)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    cells = [dict(name=n, cls=c, tile=t, seed=1000 * c + t) for n, c, t in GRID]
    out.with_suffix(".json").write_text(json.dumps(cells, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
