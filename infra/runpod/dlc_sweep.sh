#!/usr/bin/env bash
# Experiment 007: the Discrete Log Clock configuration (d_model 128, d_mlp 512,
# 40k epochs), declared as SWEEP in experiments/007_dlc_p113/config.py: 30 seeds
# on the units (mul_units) and, as a control, on the full grid with 0 (mul).
# Runs already on disk are left alone; `crypto-interp runs status` lists them.
#
#     infra/runpod/dlc_sweep.sh [JOBS]           # the whole SWEEP
#     infra/runpod/dlc_sweep.sh [JOBS] SEEDS     # only these seeds, e.g. 1..1 to benchmark
#
# Set DEVICE=cuda on a GPU pod.
set -euo pipefail
JOBS="${1:-4}"
SEEDS="${2:-}"
DEVICE="${DEVICE:-cpu}"
if [ -z "$SEEDS" ]; then
    crypto-interp sweep --experiment 007_dlc_p113 --device "$DEVICE" --jobs "$JOBS"
else
    crypto-interp sweep --experiment 007_dlc_p113 --seeds "$SEEDS" \
        --grid task=mul_units,mul --device "$DEVICE" \
        --tag-format '{task}_seed{seed}' --skip-existing --jobs "$JOBS"
fi
crypto-interp runs status --experiment 007_dlc_p113
