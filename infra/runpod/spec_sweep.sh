#!/usr/bin/env bash
# Train an experiment's declared SWEEP (its population, in config.py), then
# report its status. Runs already on disk are left alone, so rerunning resumes
# the population where it stopped.
#
#     infra/runpod/spec_sweep.sh JOBS EXPERIMENT      # DEVICE=cuda on a GPU pod
#
# From your machine, through bootstrap.sh:
#     ssh "$POD" "SWEEP=spec_sweep.sh SWEEP_ARGS=008_population_v2 N_PARALLEL=8 bash -s" \
#         < infra/runpod/bootstrap.sh
set -euo pipefail
JOBS="${1:?usage: spec_sweep.sh JOBS EXPERIMENT}"
EXPERIMENT="${2:?usage: spec_sweep.sh JOBS EXPERIMENT}"
DEVICE="${DEVICE:-cpu}"
crypto-interp sweep --experiment "$EXPERIMENT" --device "$DEVICE" --jobs "$JOBS"
crypto-interp runs status --experiment "$EXPERIMENT"
