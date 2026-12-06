"""Generate 50k class-balanced ImageNet-256 samples from a released PIXEL-space Drifting generator
(lambertae/drifting, hf://pixel_B_sota or hf://pixel_L_sota), CFG 1.0 as in the release.

Order = Priming eval.paper_batches: image idx has class idx // 50 (50 per class). Saved as rounded uint8
[N, 3, 256, 256] .npy, so Priming's official path (images.mul(255).round()) sees exactly these bytes.
The generator call and pixel postprocess are those of drifting/inference.py (generate_step) and
dataset.get_postprocess_fn(use_aug=False, use_latent=False, use_cache=False): (x + 1) / 2, clip [0, 1], NHWC -> NCHW.
inference.py itself is not imported: it calls jax.distributed.initialize() at import (multi-host TPU setup).

    DRIFTING_ROOT=drifting HF_ROOT=hf_cache JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=0 \
        venv/bin/python gen_drifting.py --init-from hf://pixel_B_sota --seed 1 --out samples/pixel_B_seed1.npy
(run from the baselines directory set up by setup_baselines.sh; HF_ROOT caches the released generators)
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.environ.get('DRIFTING_ROOT', 'drifting')))   # lambertae/drifting clone
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from utils.hsdp_util import data_shard, ddp_shard, set_global_mesh  # noqa: E402
from utils.init_util import load_generator_model_and_params  # noqa: E402
from utils.misc import prepare_rng  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--init-from', required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--out', required=True)
p.add_argument('--num-images', type=int, default=50000)
p.add_argument('--batch', type=int, default=250)
p.add_argument('--cfg-scale', type=float, default=1.0)
args = p.parse_args()
per_class = args.num_images // 1000
assert args.num_images % 1000 == 0 and args.num_images % args.batch == 0

set_global_mesh(1)
model, params, metadata = load_generator_model_and_params(args.init_from, hf_cache_dir=os.environ['HF_ROOT'])
cfg = metadata.get('model_config', {})
assert cfg.get('in_channels', 3) == 3, f'not a pixel-space model: {cfg}'
n_params = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(params))
print(f'{args.init_from}: {n_params / 1e6:.1f}M params, model_config {json.dumps(cfg)}', flush=True)


@jax.jit
def generate(params, labels, rng):
    labels = jax.lax.with_sharding_constraint(labels, data_shard())
    x = model.apply({'params': params}, train=False, rngs=prepare_rng(rng, ['noise']), c=labels,
                    cfg_scale=args.cfg_scale)['samples']
    x = jax.lax.with_sharding_constraint(x, ddp_shard())
    x = jnp.clip((x + 1) / 2, 0, 1).transpose(0, 3, 1, 2)
    return jnp.round(x * 255).astype(jnp.uint8)


out = np.lib.format.open_memmap(args.out + '.part', mode='w+', dtype=np.uint8, shape=(args.num_images, 3, 256, 256))
key = jax.random.PRNGKey(args.seed)
t0 = time.time()
for b, start in enumerate(range(0, args.num_images, args.batch)):
    labels = jnp.asarray(np.arange(start, start + args.batch) // per_class, dtype=jnp.int32)
    out[start:start + args.batch] = np.asarray(generate(params, labels, jax.random.fold_in(key, b)))
    if b % 40 == 0:
        print(f'{start + args.batch}/{args.num_images} {time.time() - t0:.0f}s', flush=True)
out.flush()
digest = hashlib.sha256(np.asarray(out[:1000]).tobytes()).hexdigest()
del out
os.replace(args.out + '.part', args.out)
meta = dict(init_from=args.init_from, seed=args.seed, num_images=args.num_images, cfg_scale=args.cfg_scale,
            n_params=n_params, model_config=cfg, order='class = idx // %d' % per_class, dtype='uint8 rounded',
            seconds=time.time() - t0, sha256_first1000=digest, jax=jax.__version__)
json.dump(meta, open(args.out + '.json', 'w'), indent=1, default=str)
print('done', json.dumps(meta, default=str), flush=True)
