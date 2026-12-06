"""Score external class-balanced samples (uint8 [N,3,256,256] .npy, class = idx // 50) with the Priming evaluators.

  official   eval.evaluate_paper_seed + finalize_paper_seed, unchanged: FID (LTH14 Inception, FP32, rounded uint8,
             JiT reference) and FDr5 (BF16 float images, FP64 moments, five encoders); the generator is replaced by
             reading the stored images at the same indices and labels as eval.paper_batches.
  native     the in-training metrics of eval.evaluate_samples on the same images: ADM Inception (load_inception,
             FP32, TF32 off) on float images in [0, 1] -> IS (compute_isc), precision/recall (k = 3, reference
             data/prc/VIRTUAL_imagenet256_labeled_inception.pt) through eval.inception_metrics.

    cd Priming && CUDA_VISIBLE_DEVICES=0 python eval_samples.py \
        --samples ../baselines/samples/pixel_B_seed1.npy --seed 1 --output-dir ../baselines/scores/pixel_B
(conda env 'priming'; setup.sh copies this file into the Priming clone, whose eval.py it imports.)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import eval as E  # noqa: E402
from metrics.specs import PAPER_SPECS  # noqa: E402
from models.encoders.adm import load_inception  # noqa: E402
from models.encoders.fid import FIDInception  # noqa: E402
from utils.collectives import DistributedContext  # noqa: E402
from utils.files import sha256, write_json  # noqa: E402
from utils.paths import configure_caches  # noqa: E402
from utils.posttrain_assets import paper_evaluation_assets  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--samples', required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--output-dir', required=True)
p.add_argument('--batch', type=int, default=32)
p.add_argument('--stats-dir')
p.add_argument('--fid-reference')
p.add_argument('--inception-weights')
args = p.parse_args()

configure_caches()
torch.set_num_threads(4)
torch.backends.cudnn.benchmark = True
images = np.load(args.samples, mmap_mode='r')
total = len(images)
assert images.shape[1:] == (3, 256, 256) and images.dtype == np.uint8 and total % 1000 == 0

assets = paper_evaluation_assets(args)
extractors = E.make_extractors(assets['weights'], 'cuda', PAPER_SPECS)
references = {name: Path(assets['stats_dir']) / filename for name, _, _, _, filename in PAPER_SPECS}
evaluator = E.FrechetEvaluator(extractors, references, device='cuda')
official = FIDInception(assets['inception_weights']).cuda()
native = load_inception(assets['weights']['FID(ADM)'], device='cuda')
prc_reference = torch.load(ROOT / 'data/prc/VIRTUAL_imagenet256_labeled_inception.pt', map_location='cpu',
                           weights_only=True)
feature_batches, logit_batches = [], []


def sample(labels, seed, start):
    rows = images[start:start + len(labels)]
    want = torch.arange(start, start + len(rows), device=labels.device) // (total // 1000)
    if not torch.equal(labels[:len(rows)], want):
        raise RuntimeError('stored image order differs from eval.paper_batches')
    x = torch.from_numpy(np.ascontiguousarray(rows)).cuda().float().div(255)
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        features, logits = native(x)
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    feature_batches.append(features.float().cpu())
    logit_batches.append(logits.float().cpu())
    return x


output = Path(os.path.expanduser(args.output_dir)) / f'n{total}_seed{args.seed}'
output.mkdir(parents=True, exist_ok=True)
fd = E.evaluate_paper_seed(sample, evaluator, official, output, total=total, batch=args.batch, seed=args.seed)
with np.load(assets['fid_reference'], allow_pickle=False) as archive:
    reference = {key: archive[key] for key in ('mu', 'sigma')}
metrics = E.finalize_paper_seed(output, total=total, world=1, fd=fd, reference=reference)
nat = E.inception_metrics(feature_batches, logit_batches, prc_reference, DistributedContext('auto'),
                          expected=total, device='cuda', k=3, batch_size=10000)
meta = json.load(open(args.samples + '.json')) if os.path.exists(args.samples + '.json') else {}
report = dict(samples=args.samples, seed=args.seed, num_images=total, **metrics, **nat, generator=meta,
              script_sha256=sha256(__file__), eval_sha256=sha256(ROOT / 'eval.py'),
              protocol='official FID/FDr5 = eval.evaluate_paper_seed on stored uint8 samples; IS/P/R = native ADM '
                       'Inception FP32 on the same images (eval.inception_metrics, k=3)')
write_json(output / 'results.json', report)
print(json.dumps({k: report[k] for k in ('seed', 'fid', 'fdr5', 'is', 'precision', 'recall')}), flush=True)
