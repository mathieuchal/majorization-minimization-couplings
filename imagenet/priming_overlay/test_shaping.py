"""CPU checks of the shaped source (shaping.py) and of shaped_entry.py's argument handling: the shaping map equals
scipy's orthonormal DCT construction, identity statistics leave the noise unchanged, install_shaping routes the
generator input through the map, and --shaping-stats is stripped before posttrain_mm / eval parse their arguments.
(The shaping and entry-point blocks of the research test, without its pretraining-pilot checks.)

    CUDA_VISIBLE_DEVICES= python test_shaping.py        # from the Priming clone root
"""
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from scipy.fft import dctn, idctn

sys.path.insert(0, '.')
import shaping as QP
import shaped_entry as SE
from models import Priming as PrimingModel

rng = np.random.default_rng(0)
with tempfile.TemporaryDirectory() as tmp:
    mu_b = rng.standard_normal((3, 3, 4, 4)).astype(np.float32)                  # 3 classes, 4 x 4 band
    lfac = (rng.standard_normal((256, 256, 3, 3)) * .1 + np.eye(3)).astype(np.float32)
    np.savez(Path(tmp) / 'st.npz', s=np.float32(.8), mu_band=mu_b, chol=lfac)
    sh = QP.Shaping(Path(tmp) / 'st.npz')
    zz, yy = torch.randn(2, 3, 256, 256), torch.tensor([2, 3])                  # 3 = unconditional label
    got = sh(zz, yy).double().numpy()
    ref = idctn(np.einsum('hwij,bjhw->bihw', lfac.astype(np.float64),
                          dctn(zz.double().numpy(), axes=(2, 3), norm='ortho')), axes=(2, 3), norm='ortho')
    full = np.zeros((2, 3, 256, 256))
    full[..., :4, :4] = np.stack([mu_b[2], mu_b.mean(0)])
    ref += .2 * idctn(full, axes=(2, 3), norm='ortho')
    assert np.abs(got - ref).max() < 1e-3, np.abs(got - ref).max()
    np.savez(Path(tmp) / 'id.npz', s=np.float32(.8), mu_band=np.zeros((3, 3, 4, 4), np.float32),
             chol=np.broadcast_to(np.eye(3, dtype=np.float32), (256, 256, 3, 3)).copy())
    assert torch.allclose(QP.Shaping(Path(tmp) / 'id.npz')(zz, yy), zz, atol=1e-4)  # identity stats: unchanged
    # install: the generator entry point sees the shaped noise; the default path is restored afterwards
    keep_gen = PrimingModel._forward_generator
    QP.install_shaping(Path(tmp) / 'st.npz')
    assert PrimingModel._forward_generator is not keep_gen
    stub = types.SimpleNamespace(label_drop_prob=0., net=lambda z, y, **kw: z, _cfg_kwargs=lambda *a, **k: {})
    assert torch.allclose(PrimingModel._forward_generator(stub, zz, yy), torch.from_numpy(got).float(), atol=1e-3)
    PrimingModel._forward_generator = keep_gen

assert SE.split_args(['posttrain_mm', '--config', 'c.yaml', '--shaping-stats', 's.npz', '--output', 'o']) == \
    ('posttrain_mm', 's.npz', ['--config', 'c.yaml', '--output', 'o'])
assert SE.split_args(['eval', '--shaping-stats', 's.npz', '--seeds', '1']) == ('eval', 's.npz', ['--seeds', '1'])
for bad in (['posttrain_mm', '--config', 'c.yaml'], ['train', '--shaping-stats', 's.npz'], ['eval', '--shaping-stats'],
            ['eval', '--shaping-stats', 'a', '--shaping-stats', 'b']):
    try:
        SE.split_args(bad)
        raise AssertionError(f'split_args accepted {bad}')
    except SystemExit as exc:
        assert 'shaped_entry' in str(exc)
print('shaping test ok')
