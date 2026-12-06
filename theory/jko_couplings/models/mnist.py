"""MNIST models: a class-conditional residual U-Net (one-step) and its time-conditioned
flow-matching variant, plus an image-space ODE integrator."""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


######################
# BUILDING BLOCKS
######################

class ResidualBlock(nn.Module):
    def __init__(self, cin: int, cout: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.cond = nn.Linear(cond_dim, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x))
        h = h + self.cond(c)[:, :, None, None]
        h = F.relu(self.conv2(h))
        return h + self.skip(x)


class ConditionalResBlock(nn.Module):
    """Fixed-resolution residual block: two 3x3 convs + additive conditioning.
    No pooling, no upsampling -> cannot introduce interpolation-smoothing bias."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.cond = nn.Linear(cond_dim, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.relu(self.norm1(x)))
        h = h + self.cond(c)[:, :, None, None]
        h = self.conv2(F.relu(self.norm2(h)))
        return x + h


######################
# ONE-SHOT MODELS
######################


class DirectUNet(nn.Module):
    """One-step conditional map ``x0 -> image`` (no time)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.emb = nn.Embedding(num_classes, 32)
        self.cmlp = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.inc = nn.Conv2d(1, 32, 3, padding=1)
        self.d1 = ResidualBlock(32, 64, 64)
        self.d2 = ResidualBlock(64, 128, 64)
        self.d3 = ResidualBlock(128, 256, 64)
        self.u1 = ResidualBlock(256 + 128, 128, 64)
        self.u2 = ResidualBlock(128 + 64, 64, 64)
        self.u3 = ResidualBlock(64 + 32, 32, 64)
        self.outc = nn.Conv2d(32, 1, 3, padding=1)

    def _condition(self, c: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.d1(x1, c); x2p = F.max_pool2d(x2, 2)
        x3 = self.d2(x2p, c); x3p = F.max_pool2d(x3, 2)
        x4 = self.d3(x3p, c)
        u = self.u1(torch.cat([F.interpolate(x4, size=x3.shape[2:], mode="bilinear", align_corners=False), x3], 1), c)
        u = self.u2(torch.cat([F.interpolate(u, size=x2.shape[2:], mode="bilinear", align_corners=False), x2], 1), c)
        u = self.u3(torch.cat([u, x1], 1), c)
        return self.outc(u)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = self.cmlp(self.emb(y))
        return self._condition(c, x)

    def sample_noise(self, batch_size: int, device=None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        return torch.randn(batch_size, self.z_dim, device=device)


class DirectFlatNet(nn.Module):
    """One-step class-conditional generator with NO spatial resizing anywhere.

    Operates at full 28x28 resolution throughout via a stack of fixed-resolution
    residual blocks. Feasible here specifically because MNIST is tiny -- 8 blocks of
    3x3 convs already give a receptive field of ~37px, comfortably covering the image,
    and full-resolution convs at 64 channels are cheap at this size. Same (x, y) forward
    signature as DirectUNet, so it's a drop-in replacement in the existing trainers.
    """

    def __init__(self, num_classes: int = 10, channels: int = 64, n_blocks: int = 8, cond_dim: int = 64):
        super().__init__()
        self.emb = nn.Embedding(num_classes, cond_dim)
        self.inc = nn.Conv2d(1, channels, 3, padding=1)
        self.blocks = nn.ModuleList([ConditionalResBlock(channels, cond_dim) for _ in range(n_blocks)])
        self.outnorm = nn.GroupNorm(8, channels)
        self.outc = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = self.emb(y)
        h = self.inc(x)
        for block in self.blocks:
            h = block(h, c)
        return self.outc(F.relu(self.outnorm(h)))
        
    def sample_noise(self, batch_size: int, device=None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        return torch.randn(batch_size, 1, 28, 28, device=device)


class DirectFlatNetLatent(nn.Module):
    """DirectFlatNet variant with a compact vector latent instead of pixel-shaped noise.

    Rationale: MNIST's manifold has an intrinsic dimension far below 784 (geometric
    estimators typically put a single digit class around 8-14 dimensions, the full
    10-class manifold somewhat higher); feeding the network 784-dim pixel-shaped noise
    (`torch.randn_like(x1)`) asks a single forward pass to learn a heavily rank-deficient
    map with no natural local structure to exploit (samples of a high-dim isotropic
    Gaussian are all roughly equidistant from each other). Here identity information is
    injected purely through conditioning (the same FiLM mechanism already used for the
    class label) into a *fixed* learned spatial canvas, so the network's only job is to
    decode a compact code, not to fold noise onto a manifold. `z_dim` defaults to 32,
    comfortably above the ~10-16 range the literature suggests, leaving the optimizer
    some slack. Same trainer-facing API as DirectUNet/DirectFlatNet: `forward(z, y)` and
    `sample_noise(batch_size, device)`.
    """

    def __init__(self, num_classes: int = 10, channels: int = 64, n_blocks: int = 8,
                cond_dim: int = 64, z_dim: int = 32):
        super().__init__()
        self.z_dim = z_dim
        self.canvas = nn.Parameter(torch.randn(channels, 28, 28) * 0.02)   # fixed learned spatial seed
        self.z_mlp = nn.Sequential(nn.Linear(z_dim, cond_dim), nn.ReLU(),
                                   nn.Linear(cond_dim, cond_dim))
        self.emb = nn.Embedding(num_classes, cond_dim)
        self.blocks = nn.ModuleList([ConditionalResBlock(channels, cond_dim) for _ in range(n_blocks)])
        self.outnorm = nn.GroupNorm(8, channels)
        self.outc = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        c = self.z_mlp(z) + self.emb(y)                          # identity enters only via conditioning
        h = self.canvas.unsqueeze(0).expand(z.shape[0], -1, -1, -1)
        for block in self.blocks:
            h = block(h, c)
        return self.outc(F.relu(self.outnorm(h)))

    def sample_noise(self, batch_size: int, device=None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        return torch.randn(batch_size, self.z_dim, device=device)

######################
# FLOW MATCHING MODELS
######################

class FlowUNet(DirectUNet):
    """``DirectUNet`` + sinusoidal time embedding added to the class condition."""

    def __init__(self, num_classes: int = 10, t_dim: int = 32):
        super().__init__(num_classes)
        self.t_dim = t_dim
        self.tmlp = nn.Sequential(nn.Linear(t_dim, 32), nn.ReLU())

    def _temb(self, t: torch.Tensor) -> torch.Tensor:
        half = self.t_dim // 2
        fr = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000.0) / (half - 1)))
        a = t[:, None] * fr[None, :]
        return torch.cat([a.sin(), a.cos()], -1)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        c = self.cmlp(self.emb(y) + self.tmlp(self._temb(t)))
        return self._condition(c, x)

class FlowFlatNet(DirectFlatNet):
    """DirectFlatNet + sinusoidal time embedding, for the flow-matching variant.
    Same (x, y, t) forward signature as FlowUNet -- drop-in replacement."""

    def __init__(self, num_classes: int = 10, channels: int = 64, n_blocks: int = 8,
                cond_dim: int = 64, t_dim: int = 32):
        super().__init__(num_classes, channels, n_blocks, cond_dim)
        self.t_dim = t_dim
        self.tmlp = nn.Sequential(nn.Linear(t_dim, cond_dim), nn.ReLU())

    def _temb(self, t: torch.Tensor) -> torch.Tensor:
        half = self.t_dim // 2
        fr = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000.0) / (half - 1)))
        a = t[:, None] * fr[None, :]
        return torch.cat([a.sin(), a.cos()], -1)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        c = self.emb(y) + self.tmlp(self._temb(t))
        h = self.inc(x)
        for block in self.blocks:
            h = block(h, c)
        return self.outc(F.relu(self.outnorm(h)))


@torch.no_grad()
def fm_integrate_img(model: FlowUNet, x0: torch.Tensor, y: torch.Tensor, n_steps: int = 20) -> torch.Tensor:
    """Euler-integrate the image-space flow ``dx/dt = model(x, y, t)`` from 0 to 1."""
    x = x0.clone()
    dt = 1.0 / n_steps
    for k in range(n_steps):
        t = torch.full((x.shape[0],), k * dt, device=x.device)
        x = x + dt * model(x, y, t)
    return x
