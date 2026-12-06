"""Check that MatchingMM.pairing_cost gives the same value and gradient with pair_cost 'direct' and 'centered'
(random features with the shapes of an L-160 k=8 step on one GPU, a few feature maps; plain and featurewise index)."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.environ.get("PRIMING_ROOT", str(Path(__file__).resolve().parent)))   # the Priming clone
import torch
import posttrain_mm as pm

torch.manual_seed(0)
dev = "cuda"
C, B = 2, 64
dims = {"a": 200_000, "b": 50_000, "c": 4096}          # feature dimensions (a: a large ConvNeXt map)
cross = SimpleNamespace(weights={"a": 0.7, "b": 1.3, "c": 0.4}, bandwidths={"a": 300.0, "b": 80.0, "c": 5.0},
                        context=SimpleNamespace(differentiable_sum=lambda x: x), global_classes_per_step=16)
for k, dt in ((4, torch.bfloat16), (8, torch.bfloat16), (8, torch.float32)):
    feats0 = {n: (torch.randn(C * B, d, device=dev) * 2).to(dt) for n, d in dims.items()}
    other = {n: (torch.randn(C * B * k, d, device=dev) * 2 + 0.3).to(torch.bfloat16) for n, d in dims.items()}
    index = {n: torch.stack([torch.randperm(B * k, device=dev).reshape(B, k) for _ in range(C)]) for n in dims}
    for idx in (None, index):
        out = {}
        for mode in ("direct", "centered"):
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            feats = {n: v.detach().clone().requires_grad_(True) for n, v in feats0.items()}
            fake = SimpleNamespace(cross=cross, pair_cost=mode)
            val = pm.MatchingMM.pairing_cost(fake, feats, other, C, B, k, idx)
            peak = torch.cuda.memory_allocated() - base       # held for backward after the forward
            grads = torch.autograd.grad(val, tuple(feats.values()))
            out[mode] = (val.item(), grads, peak)
        (v1, g1, m1), (v2, g2, m2) = out["direct"], out["centered"]
        gerr = max(((a.float() - b.float()).norm() / a.float().norm()).item() for a, b in zip(g1, g2))
        print(f"k={k} {str(dt)[6:]} index={'featurewise' if idx else 'none'}: value {v1:.6f} vs {v2:.6f} (rel {abs(v1 - v2) / abs(v1):.1e}), "
              f"grad rel err {gerr:.1e}, memory held for backward {m1 / 2**30:.2f} -> {m2 / 2**30:.2f} GiB")
