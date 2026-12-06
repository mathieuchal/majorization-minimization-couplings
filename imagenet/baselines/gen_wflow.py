"""Generate 50k class-balanced ImageNet-256 samples from a released W-Flow latent generator (hanjq17/W-Flow,
jiaqihan99/W-Flow: latent_sota_B_ot / latent_sota_L_ot), decoded with stabilityai/sd-vae-ft-mse.

Follows W-Flow's inference_ours.py (_load_model + generate_and_save): EMA weights, DitGen(**config.model),
model(c=labels, cfg_scale=w+1, deterministic=True, train=False, rng=torch.Generator seeded seed ^ first index),
postprocess = (VAE.decode(z / 0.18215) + 1) / 2 clamped to [0, 1], rounded to uint8. Their label order
np.arange(1000).repeat(50) is class = idx // 50, the order of Priming's eval.paper_batches.
inference_ours.py is not imported (it calls run_init() at import).

    WFLOW_ROOT=W-Flow WFLOW_HF_ROOT=wflow_hf CUDA_VISIBLE_DEVICES=0 wvenv/bin/python gen_wflow.py --name latent_sota_B_ot \
        --step 00200000 --config configs/gen/latent_sota_B_ot_8node.yaml --cfg-scale 1.19 --seed 1 \
        --out $PWD/samples/wflow_B_seed1.npy
(the script changes into the W-Flow clone, so --out must be absolute; --config is relative to the clone)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

WF = os.path.abspath(os.environ.get('WFLOW_ROOT', 'W-Flow'))                  # hanjq17/W-Flow clone (patched env.py)
HF = os.path.abspath(os.environ.get('WFLOW_HF_ROOT', 'wflow_hf'))             # snapshot of jiaqihan99/W-Flow
sys.path.insert(0, WF)
os.chdir(WF)
from dataset.dataset import get_postprocess_fn  # noqa: E402
from models.generator import DitGen  # noqa: E402
from utils.misc import load_config  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--step', required=True)
p.add_argument('--config', required=True)
p.add_argument('--cfg-scale', type=float, required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--out', required=True)
p.add_argument('--num-images', type=int, default=50000)
p.add_argument('--batch', type=int, default=50)
args = p.parse_args()
per_class = args.num_images // 1000
assert args.num_images % 1000 == 0 and args.num_images % args.batch == 0

config = load_config(args.config)
model_cfg = dict(config.model)
model_cfg.setdefault('num_classes', int(config.dataset.get('num_classes', 1000)))
model = DitGen(**model_cfg)
ckpt_path = os.path.join(HF, f'checkpoints/{args.name}/state_{args.step}.pt')
ckpt = torch.load(ckpt_path, map_location='cpu')
ema = ckpt.get('ema_model')
assert ema is not None, 'no ema_model in checkpoint'
missing, unexpected = model.load_state_dict(ema, strict=False)
assert not missing and not unexpected, (missing[:5], unexpected[:5])
step = ckpt.get('step', -1)
del ckpt
device = torch.device('cuda')
model = model.to(device).eval()
n_params = sum(q.numel() for q in model.parameters())
post = get_postprocess_fn(use_aug=False, use_latent=bool(config.dataset.get('use_latent', False)),
                          use_cache=bool(config.dataset.get('use_cache', False)))
print(f'{args.name} step {step}: {n_params / 1e6:.1f}M params, cfg {args.cfg_scale}, model {json.dumps(model_cfg)}',
      flush=True)

out = np.lib.format.open_memmap(args.out + '.part', mode='w+', dtype=np.uint8, shape=(args.num_images, 3, 256, 256))
t0 = time.time()
with torch.no_grad():
    for b, start in enumerate(range(0, args.num_images, args.batch)):
        labels = torch.from_numpy(np.arange(start, start + args.batch) // per_class).long().to(device)
        rng = torch.Generator(device=device)
        rng.manual_seed(args.seed ^ start)
        z = model(c=labels, cfg_scale=args.cfg_scale, deterministic=True, train=False, rng=rng)['samples']
        x = post(z).float().clamp(0, 1)
        out[start:start + args.batch] = x.mul(255).round().to(torch.uint8).cpu().numpy()
        if b % 100 == 0:
            print(f'{start + args.batch}/{args.num_images} {time.time() - t0:.0f}s', flush=True)
out.flush()
digest = hashlib.sha256(np.asarray(out[:1000]).tobytes()).hexdigest()
del out
os.replace(args.out + '.part', args.out)
meta = dict(name=args.name, ckpt=ckpt_path, ckpt_step=step, seed=args.seed, num_images=args.num_images,
            cfg_scale=args.cfg_scale, n_params=n_params, model_config=model_cfg, vae='stabilityai/sd-vae-ft-mse',
            order='class = idx // %d' % per_class, dtype='uint8 rounded', seconds=time.time() - t0,
            sha256_first1000=digest, torch=torch.__version__)
json.dump(meta, open(args.out + '.json', 'w'), indent=1, default=str)
print('done', json.dumps(meta, default=str), flush=True)
