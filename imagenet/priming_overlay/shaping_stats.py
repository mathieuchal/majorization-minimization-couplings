"""Step 2 of the shaped-source statistics (one GPU): writes the npz read by shaping.py / shaped_entry.py.

  s        0.8, the pretraining noise level of Priming-B-160 and Priming-L-160
  mu_band  [1000, 3, 16, 16] class means of the lowest 16 x 16 orthonormal DCT band per channel, over all 1,281,167
           training images (cache of shaping_features.py), flip-symmetrised (odd horizontal frequencies are 0 under
           random flips)
  chol     [256, 256, 3, 3] Cholesky factor of the pretraining inputs' colour covariance (1 - s)^2 C_kl + s^2 I per DCT
           coefficient, C_kl the within-class colour covariance (around mu_c) from --per-class images per class
           (random flips as in an epoch of the pretraining loader, seed 1)
Then checks the patched generator end to end on the released pretraining checkpoint of --model (online weights):
FID-5k (Inception, ADM reference) and DINOv2 FD-5k through eval.sample_images (model.generate), white noise vs
shaped noise. Results to --out (JSON). The paper runs used the file written by the default command (sha256
137b660236e66c02d97a6758be15f39d4875470985ad5f27826bf81c97fcb1a1); its check gave FID-5k 305.9 (white) vs 47.3
(shaped) on Priming-B-160 and, with --check-only --model priming_l_160, 285.2 vs 40.7 on Priming-L-160.

    CUDA_VISIBLE_DEVICES=0 nice -n 19 python shaping_stats.py --out outputs/shaping_check_b160.json
    CUDA_VISIBLE_DEVICES=0 python shaping_stats.py --check-only --model priming_l_160 --out outputs/shaping_check_l160.json

--check-only: skip the statistics, reuse the existing npz (Priming-L-160 was also pretrained at t = 0.8 with random
flips, so the same file serves both scales) and run only the end-to-end check.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, '.')
import shaping as QP

S = .8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--per-class', type=int, default=50)
    parser.add_argument('--eval-per-class', type=int, default=5)
    parser.add_argument('--model', default='priming_b_160')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--features', default='data/shaping', help='directory of shaping_features.py output')
    parser.add_argument('--stats', default='data/shaping/shaping_s08.npz', help='output npz')
    args = parser.parse_args()
    out = Path(args.stats)
    if args.check_only:
        return check(args, out, int(np.load(out)['n_images']), time.time())
    from data.imagenet import BImages
    start = time.time()
    d = QP._dct_rows(256, 256, 'cuda')

    feats = np.load(Path(args.features) / 'features_k16.npy', mmap_mode='r')
    labels = np.load(Path(args.features) / 'labels.npy').astype(np.int64)
    members = np.split(np.argsort(labels, kind='stable'), np.cumsum(np.bincount(labels))[:-1])
    mu = np.stack([np.asarray(feats[m], np.float64).mean(0) for m in members])         # [1000, 3, 16, 16]
    mu[..., 1::2] = 0.
    mu_full = torch.zeros(1000, 3, 256, 256, device='cuda')
    mu_full[..., :16, :16] = torch.from_numpy(mu).float()

    rng = np.random.default_rng(0)
    pick = [(0, int(i)) for m in members for i in rng.choice(m, args.per_class, replace=False)]
    data = BImages(Path('data/imagenet/imagenet-latents-images'), seed=1, hflip=True)
    torch.multiprocessing.set_sharing_strategy('file_system')
    loader = torch.utils.data.DataLoader(pick, batch_size=200, num_workers=16, collate_fn=lambda rows: (
        torch.stack([data[r][0] for r in rows]), torch.from_numpy(labels[[r[1] for r in rows]])))
    cov = torch.zeros(256, 256, 3, 3, device='cuda', dtype=torch.float64)
    n = 0
    for x, y in loader:
        x, y = x.cuda(), y.cuda()
        dc = (torch.einsum('kh,bchw,lw->bckl', d, x, d) - mu_full[y]).double()
        cov += torch.einsum('bihw,bjhw->hwij', dc, dc)
        n += len(x)
    cov = (1 - S) ** 2 * cov / n + S ** 2 * torch.eye(3, device='cuda', dtype=torch.float64)
    chol = torch.linalg.cholesky(cov).float().cpu().numpy()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, s=np.float32(S), mu_band=mu.astype(np.float32), chol=chol, n_images=np.int64(n),
             per_class=np.int64(args.per_class))
    print(f'wrote {out} from {n} images ({time.time() - start:.0f} s)', flush=True)
    check(args, out, n, start)


def check(args, out, n, start):
    # --- end-to-end check of the patched generator (model.generate -> Priming._forward_generator)
    from eval import make_extractors, FrechetEvaluator, sample_images
    from metrics.specs import SPECS
    from utils.paths import configure_caches
    from utils.posttrain_assets import paper_evaluation_assets
    from utils.checkpoint import load_released_model
    configure_caches()
    assets = paper_evaluation_assets(SimpleNamespace(stats_dir=None, fid_reference=None, inception_weights=None))
    specs = tuple(row for row in SPECS if row[0] in ('FID(ADM)', 'dinov2_cls'))
    evaluator = FrechetEvaluator(make_extractors(assets['weights'], 'cuda', specs),
                                 {name: Path(assets['stats_dir']) / f for name, _, _, _, f in specs}, device='cuda')
    model, sampling = load_released_model(args.model, stage='pretraining', weights='online', device='cuda',
                                          verify_release=False)
    labels_all = torch.arange(1000, device='cuda').repeat_interleave(args.eval_per_class)
    results = dict(stats=str(out), n_images=n, model=args.model, check={})
    for name in ('white', 'shaped'):
        if name == 'shaped':
            QP.install_shaping(out)
        torch.manual_seed(1234)
        evaluator.reset()
        for s0 in range(0, len(labels_all), 100):
            with torch.inference_mode():
                evaluator.update(sample_images(model, labels_all[s0:s0 + 100], sampling))
        fd, count = evaluator.compute()
        results['check'][name] = dict(fid5k=fd['FID(ADM)'], dinov2_fd5k=fd['dinov2_cls'], samples=count)
        print(name, json.dumps(results['check'][name]), f'({time.time() - start:.0f} s)', flush=True)
    Path(args.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).expanduser().write_text(json.dumps(results, indent=1))
    print('done', flush=True)


if __name__ == '__main__':
    main()
