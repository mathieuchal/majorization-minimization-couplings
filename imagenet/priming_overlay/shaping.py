"""Shaped source (moment-matched Gaussian generator input) for Priming generators.

The generator's input noise z ~ N(0, I) is mapped to (1 - s) mu_c + IDCT(L_kl DCT(z)_kl), a Gaussian that matches, up
to second order, the inputs u = (1 - s) x + s eps the model saw in pretraining (s = 0.8 for Priming-B/L-160): mu_c is
the class mean image (its lowest k x k orthonormal DCT band per channel) and L_kl the Cholesky factor of the training
inputs' 3 x 3 colour covariance (1 - s)^2 C_kl + s^2 I at each orthonormal DCT coefficient (kl), with C_kl the
within-class colour covariance around mu_c (shaping_stats.py). It is a fixed invertible affine map of white noise,
installed on Priming._forward_generator, the one place where both post-training samples (sample_images_with_grad:
MMC atoms, repulsion atoms) and all evaluations (generate) enter the network. The unconditional label uses the mean
of the class means. Used through shaped_entry.py (training and official evaluation) and
analysis/samples/gen_class_candidates.py (sample figures).
"""
import math

_ORIGINAL_GENERATOR = []                     # Priming._forward_generator before install_shaping (for tests)


def _dct_rows(k, n, device):
    import torch
    i = torch.arange(n, dtype=torch.float64)
    f = torch.arange(k, dtype=torch.float64)[:, None]
    d = torch.cos(math.pi * (2 * i + 1) * f / (2 * n)) * math.sqrt(2. / n)
    d[0] /= math.sqrt(2.)
    return d.float().to(device)


class Shaping:
    """z [B, 3, H, W] (white noise), y [B] -> shaped generator input (module docstring)."""

    def __init__(self, path):
        import numpy as np
        with np.load(path) as stats:
            self.s = float(stats["s"])
            mu = stats["mu_band"].astype(np.float32)                         # [classes, 3, k, k]
            self.chol = stats["chol"].astype(np.float32)                     # [H, W, 3, 3]
        if mu.ndim != 4 or mu.shape[1] != 3 or mu.shape[2] != mu.shape[3] or self.chol.shape[2:] != (3, 3):
            raise ValueError(f"shaping stats: mu_band {mu.shape}, chol {self.chol.shape}")
        if not 0. < self.s < 1.:
            raise ValueError("shaping stats: s must be in (0, 1)")
        self.mu = np.concatenate([mu, mu.mean(0, keepdims=True)])            # last row: unconditional label
        self._cache = {}

    def _tensors(self, device):
        import torch
        key = str(device)
        if key not in self._cache:
            h, w = self.chol.shape[:2]
            if h != w:
                raise ValueError("shaping stats: square images only")
            self._cache[key] = (torch.from_numpy(self.mu).to(device), torch.from_numpy(self.chol).to(device),
                                _dct_rows(h, h, device), _dct_rows(self.mu.shape[-1], h, device))
        return self._cache[key]

    def __call__(self, z, y):
        import torch
        mu, chol, d, dk = self._tensors(z.device)
        if z.shape[1:] != (3, d.shape[0], d.shape[0]):
            raise ValueError(f"shaping expects [B, 3, {d.shape[0]}, {d.shape[0]}] noise, got {tuple(z.shape)}")
        with torch.autocast(z.device.type, enabled=False):
            c = torch.einsum("kh,bchw,lw->bckl", d, z.float(), d)
            c = torch.einsum("hwij,bjhw->bihw", chol, c)
            out = torch.einsum("kh,bckl,lw->bchw", d, c, d)
            out = out + (1 - self.s) * torch.einsum("kh,bckl,lw->bchw", dk, mu[y.long().clamp(max=len(mu) - 1)], dk)
        return out.to(z.dtype)


def install_shaping(path):
    from models import Priming
    shaping = Shaping(path)
    if not _ORIGINAL_GENERATOR:
        _ORIGINAL_GENERATOR.append(Priming._forward_generator)
    original = _ORIGINAL_GENERATOR[0]

    def _forward_generator(self, z, y, cfg=1.0, t_min=0.0, t_max=1.0):
        return original(self, shaping(z, y), y, cfg=cfg, t_min=t_min, t_max=t_max)

    Priming._forward_generator = _forward_generator
    return shaping
