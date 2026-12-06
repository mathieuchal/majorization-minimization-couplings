"""Seeded one-step samples for the sample figures (Fig. 1 right, appendix sample panels). For each ImageNet class, --n
one-step samples from a Priming checkpoint
(no guidance: the L-160 net has guidance_tokens=0, so the cfg argument is a no-op), each drawn from its own noise seed

    seed = 1000 * class + tile      (tile = 0 .. n-1)

so any single tile can be regenerated alone (z = randn(1, 3, 256, 256, generator=seed) * net.noise_scale).
Writes, under --out:
    tiles/c{class}_{name}_t{tile}_s{seed}.png   every sample, lossless
    sheets/c{class}_{name}.jpg                  one numbered contact sheet per class (cols x rows)
    manifest_{worker}.json                      class, name, seeds, tile paths, checkpoint
Resumable: a class whose sheet exists is skipped. --start S gives tiles S .. S+n-1 (more samples). --device cpu (FP32) leaves the GPUs to a running training job.
--shaping-stats NPZ: shaped generator noise (shaping.install_shaping, as shaped_entry.py eval), for checkpoints
trained with it; the white z above is then mapped to the shaped source inside the generator, so seeds stay comparable.
The Priming clone (with the overlay of this release) is --priming-root or $PRIMING_ROOT (default ../../Priming).
"""
import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

PRIMING_ROOT = Path(os.environ.get("PRIMING_ROOT", Path(__file__).resolve().parents[2] / "Priming"))
if "--priming-root" in sys.argv:
    PRIMING_ROOT = Path(sys.argv[sys.argv.index("--priming-root") + 1])
sys.path.insert(0, str(PRIMING_ROOT))
import torch
from PIL import Image, ImageDraw, ImageFont
from timm.data import ImageNetInfo
from utils.checkpoint import load_released_model

SHORT = {387: "red panda", 437: "lighthouse", 724: "pirate ship", 108: "sea anemone", 323: "monarch butterfly", 468: "taxi", 829: "streetcar", 776: "saxophone", 850: "teddy bear", 738: "flowerpot", 701: "parachute", 476: "carousel"}

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True)
ap.add_argument("--model", default="priming_l_160")
ap.add_argument("--stage", default="posttraining", choices=["pretraining", "posttraining"])
ap.add_argument("--weights", default="ema", choices=["ema", "online"])
ap.add_argument("--classes", required=True, help="comma-separated ImageNet indices")
ap.add_argument("--n", type=int, default=36)
ap.add_argument("--start", type=int, default=0, help="first tile index (more samples of a class)")
ap.add_argument("--cols", type=int, default=6)
ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--out", required=True)
ap.add_argument("--worker", default="0")
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--shaping-stats", default=None, help="npz of shaping_stats.py (shaped-source checkpoints)")
ap.add_argument("--priming-root", default=str(PRIMING_ROOT))
a = ap.parse_args()
torch.set_num_threads(a.threads)

info = ImageNetInfo()
out = Path(a.out)
(out / "tiles").mkdir(parents=True, exist_ok=True)
(out / "sheets").mkdir(parents=True, exist_ok=True)
net, args = load_released_model(a.model, root=PRIMING_ROOT, checkpoint=a.checkpoint,
                                stage=a.stage, weights=a.weights, device=a.device, verify_release=False)
args = SimpleNamespace(**args)
if a.shaping_stats:
    import shaping as QP
    shaping = QP.install_shaping(a.shaping_stats)
    print(f"shaped noise: {a.shaping_stats} (s = {shaping.s:.2f})", flush=True)
dtype = next(net.parameters()).dtype
shape = (net.in_channels, net.input_size, net.input_size)

font_head = ImageFont.load_default(size=34)
font_tile = ImageFont.load_default(size=26)
manifest_path = out / f"manifest_{a.worker}.json"
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

for c in (int(s) for s in a.classes.split(",")):
    name = SHORT.get(c, info.index_to_description(c).split(",")[0])
    slug = f"c{c:03d}_" + name.replace(" ", "_").replace("'", "")
    tags = range(a.start, a.start + a.n)
    sheet_path = out / "sheets" / (f"{slug}.jpg" if a.start == 0 else f"{slug}_t{tags[0]:02d}-{tags[-1]:02d}.jpg")
    if sheet_path.exists():
        continue
    t0 = time.time()
    seeds = [1000 * c + j for j in tags]
    xs = []
    for i in range(0, a.n, a.batch):
        s = seeds[i:i + a.batch]
        z = torch.cat([torch.randn(1, *shape, generator=torch.Generator().manual_seed(k)) for k in s])
        z = (z * net.noise_scale).to(a.device, dtype)
        labels = torch.full((len(s),), c, dtype=torch.long, device=a.device)
        with torch.inference_mode():
            x = net.generate(len(s), labels=labels, cfg=1., args=args, verbose=False, z_t=z)
        xs.append(((x.float() + 1) / 2).clamp(0, 1).mul(255).round().to(torch.uint8).cpu())
    x = torch.cat(xs)

    tiles = []
    for j, im in enumerate(x):
        p = out / "tiles" / f"{slug}_t{tags[j]:02d}_s{seeds[j]}.png"
        Image.fromarray(im.permute(1, 2, 0).numpy()).save(p)
        tiles.append(str(p))

    # Contact sheet: header with class and seed rule, numbered tiles with a small gap.
    R, C, g, head = (a.n + a.cols - 1) // a.cols, a.cols, 4, 56
    sheet = Image.new("RGB", (C * 256 + (C + 1) * g, head + R * 256 + (R + 1) * g), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((g + 4, head // 2), f"{c:03d}  {name}    seed = {1000 * c} + tile", fill=(0, 0, 0), font=font_head,
           anchor="lm")
    for j, im in enumerate(x):
        r, k = divmod(j, C)
        X, Y = g + k * (256 + g), head + g + r * (256 + g)
        sheet.paste(Image.fromarray(im.permute(1, 2, 0).numpy()), (X, Y))
        w = 40 if tags[j] < 100 else 54
        d.rectangle((X, Y, X + w, Y + 32), fill=(0, 0, 0))
        d.text((X + w // 2, Y + 16), f"{tags[j]:02d}", fill=(255, 255, 255), font=font_tile, anchor="mm")
    sheet.save(sheet_path, quality=90)

    manifest[str(c) if a.start == 0 else f"{c}_from{a.start}"] = dict(name=name, slug=slug, seeds=seeds, tiles=tiles, sheet=str(sheet_path),
                            checkpoint=a.checkpoint, weights=a.weights, cfg=1.0, shaping=a.shaping_stats)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"{time.strftime('%H:%M:%S')} {sheet_path.stem}: {a.n} samples in {time.time() - t0:.0f}s", flush=True)
print("worker", a.worker, "done", flush=True)
