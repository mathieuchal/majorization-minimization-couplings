#!/bin/bash
# tab:partners (app:repulsion): partners at the solution nu_k = mu_1. Uniform disc (B = 12, 300 batches) and N(0, I_16)
# (B = 16, 150 batches), m = 1, 4, 16 (and 64; the Gaussian m = 64 row is slow and not reported). CPU, seed 0.
set -e
cd "$(dirname "$0")/.."
python check_partners.py
