#!/bin/bash
# Baseline scoring setup (Drifting-B/L and W-Flow-B/L rows of tab:imagenet): clones of the two upstream repositories at
# the commits we used, their Python environments, and the released weights. Run from imagenet/baselines/.
#   Drifting: https://github.com/lambertae/drifting (MIT), commit 45ff03309633a1dbce51c1a89a0291d255026bef;
#             released pixel-space generators hf://pixel_B_sota and hf://pixel_L_sota (HF repo Goodeat/drifting).
#   W-Flow:   https://github.com/hanjq17/W-Flow (MIT), commit 1ccb34baf57f9f8f4e188460ea3d19b431403293, with
#             wflow_env.patch (VAE path from $SDVAE_HF_PATH); released latent generators latent_sota_{B,L}_ot
#             (HF repo jiaqihan99/W-Flow, step 200000) decoded with stabilityai/sd-vae-ft-mse.
# Scoring itself runs in Priming's conda env "priming" (../setup.sh copies eval_samples.py into the Priming clone).
# Needs uv (https://github.com/astral-sh/uv) for the two venvs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

[ -d drifting ] || git clone https://github.com/lambertae/drifting.git drifting
git -C drifting checkout -q 45ff03309633a1dbce51c1a89a0291d255026bef
[ -d W-Flow ] || git clone https://github.com/hanjq17/W-Flow.git W-Flow
git -C W-Flow checkout -q 1ccb34baf57f9f8f4e188460ea3d19b431403293
git -C W-Flow apply --check ../wflow_env.patch 2>/dev/null && git -C W-Flow apply ../wflow_env.patch

# Drifting JAX env (GPU build instead of jax[tpu]), python 3.10
uv venv -q --python 3.10 venv
grep -v -E "^(-f|--extra-index-url|jax\[tpu\]|jaxlib|torch|torchvision|wandb)" drifting/requirements.txt > req_gpu.txt
uv pip install -q --python venv/bin/python "jax[cuda12]==0.4.38" -r req_gpu.txt
uv pip install -q --python venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch==2.4.0 torchvision==0.19.0

# W-Flow torch env, python 3.10
uv venv -q --python 3.10 wvenv
uv pip install -q --python wvenv/bin/python torch==2.5.1 torchvision==0.20.1 diffusers==0.29.1 transformers==4.46.1 \
  huggingface_hub==0.24.7 numpy==1.26.4 tqdm torch-fidelity absl-py pyyaml requests Pillow wandb scipy safetensors
wvenv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("jiaqihan99/W-Flow", local_dir="wflow_hf",
                  allow_patterns=["checkpoints/latent_sota_B_ot/*", "checkpoints/latent_sota_L_ot/*"])
snapshot_download("stabilityai/sd-vae-ft-mse", local_dir="sdvae_ft_mse")
PY
mkdir -p samples scores hf_cache
echo "baselines ready"
