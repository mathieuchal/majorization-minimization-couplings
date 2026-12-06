"""Run posttrain_mm.py or Priming's eval.py with the shaped source of shaping.py (rows "shaped source" of the ImageNet
results table).

The generator's input noise z becomes (1 - s) mu_c + IDCT(L_kl DCT(z)_kl) (class mean and per-frequency colour covariance
of Priming's pretraining inputs at s = 0.8; shaping_stats.py), installed on Priming._forward_generator, which every
generated image goes through: MMC's persistent and repulsion atoms and training samples (sample_images_with_grad) and the
in-training and official evaluations (generate). Nothing else changes: the config, seeds and recipe are the white-noise
run's. The stats file must be given explicitly; its sha256 is logged.

    torchrun --standalone --nproc_per_node=8 shaped_entry.py posttrain_mm --shaping-stats data/shaping/shaping_s08.npz \
        --config configs/posttrain/b160_mmc_m4_shaped.yaml --output outputs/posttrain/b160_mmc_m4_shaped
    torchrun --standalone --nproc_per_node=4 shaped_entry.py eval --shaping-stats data/shaping/shaping_s08.npz \
        --model priming_b_160 --checkpoint ... --num-images 50000 --seeds 1 2 3 --batch 32 --output-dir ...
"""
import hashlib
import logging
import sys

ENTRIES = ('posttrain_mm', 'eval')


def split_args(argv):
    """[entry, --shaping-stats PATH, rest...] -> (entry, PATH, rest)."""
    if not argv or argv[0] not in ENTRIES:
        raise SystemExit(f'usage: shaped_entry.py {{{",".join(ENTRIES)}}} --shaping-stats PATH ...')
    entry, rest = argv[0], list(argv[1:])
    if rest.count('--shaping-stats') != 1 or rest.index('--shaping-stats') + 1 >= len(rest):
        raise SystemExit('shaped_entry.py needs exactly one --shaping-stats PATH')
    i = rest.index('--shaping-stats')
    path = rest[i + 1]
    del rest[i:i + 2]
    return entry, path, rest


def main(argv=None):
    from utils.paths import resolve
    import shaping as QP
    entry, path, rest = split_args(list(sys.argv[1:] if argv is None else argv))
    path = resolve(path, canonical=True)
    shaping = QP.install_shaping(path)
    digest = hashlib.sha256(open(path, 'rb').read()).hexdigest()
    logging.getLogger(__name__).warning('[shaped] %s with shaped noise: %s (sha256 %s, s = %.2f)', entry, path, digest,
                                        shaping.s)
    if entry == 'posttrain_mm':
        import posttrain_mm
        return posttrain_mm.main(rest)
    import eval as evaluation
    return evaluation.main(rest)


if __name__ == '__main__':
    raise SystemExit(main())
