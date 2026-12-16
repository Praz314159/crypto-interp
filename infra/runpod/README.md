# RunPod sweep infrastructure

Run training sweeps on a rented GPU pod. Pods have no
session timeout, real SSH, and a persistent filesystem for the lifetime of
the pod — checkpoints just land on disk and get rsynced back.

Nothing here is account-specific; API keys live in your environment or
`.env` (gitignored), never in the repo.

## One-time setup

1. Create a RunPod account and add billing credit.
2. Settings → API Keys → create a key; export it as `RUNPOD_API_KEY`.
3. Settings → SSH Keys → add your `~/.ssh/id_ed25519.pub`.
4. (Optional, for `launch.sh`) install the CLI: `brew install runpod/runpodctl/runpodctl`
   and run `runpodctl config --apiKey "$RUNPOD_API_KEY"`.

## Pod spec

- **GPU:** one A100 PCIe (Secure Cloud, on-demand — not spot/interruptible).
  Full-rate fp64 covers the float64 basis tensors; the models themselves are
  tiny, so the win is running several training processes concurrently.
- **Template:** `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04`
  (any recent PyTorch+CUDA template works).
- **Disk:** 40 GB container disk. No network volume needed — results are
  rsynced back and the pod is terminated.

Launch from the web console (Pods → Deploy) with the spec above, or run
`infra/runpod/launch.sh`.

## Running a sweep

An experiment that declares a `SWEEP` in its `config.py` is trained with
`spec_sweep.sh`, here experiment 008:

```bash
# 0. Get the pod's SSH command from the console (Pods → Connect), e.g.:
POD="root@<pod-id>.runpod.io"   # adjust to the real host/port

# 1. Bootstrap + launch: clones the repo, installs, and trains the SWEEP in a
#    tmux session 'sweep', N_PARALLEL runs at a time:
ssh "$POD" "SWEEP=spec_sweep.sh SWEEP_ARGS=008_population_v2 N_PARALLEL=8 bash -s" \
    < infra/runpod/bootstrap.sh

# 2. Monitor. Each run's log prints the elapsed time every 1000 epochs; check
#    the first runs' speed before trusting the whole sweep's ETA:
ssh "$POD" tail -f /workspace/sweep.log
ssh "$POD" "cd /workspace/crypto-interp && tail -3 experiments/008_population_v2/runs/*.log"
ssh "$POD" "cd /workspace/crypto-interp && crypto-interp runs status --experiment 008_population_v2"

# 3. When done, pull the runs back:
rsync -az "$POD":/workspace/crypto-interp/experiments/008_population_v2/runs/ \
    experiments/008_population_v2/runs/

# 4. Terminate the pod in the console (or runpodctl remove pod <id>).
#    A stopped-but-not-terminated pod still bills for disk.
```

Rerunning step 1 on the same pod (after `tmux kill-session -t sweep`) trains
only the runs that are still missing. To continue on a new pod, first upload the
finished runs (`rsync` the other way) so they are skipped.

Older sweeps have their own scripts: `trajectory_sweep.sh` (the default
`SWEEP`; experiments 004 and 005) and `dlc_sweep.sh` (experiment 007).

## Cost expectations

The d_model=24 models are kernel-launch-bound, not FLOPs-bound: ~4–10 min
per 20k-epoch seed on GPU, several processes sharing one card. A 40-seed
sweep is ~1–3 h ≈ **$2–7** at A100 on-demand rates. Benchmark one seed
first (`N_PARALLEL=1`, watch the log) before trusting a larger sweep's ETA.

Experiment 008 is 396 runs of 40k epochs. By the estimate above that is ~8–20
min per run, so ~7–17 h at 8 runs at a time (~$10–25). Its runs range from
n = 53 to n = 211 (12–45k input pairs); on a laptop CPU they take 30–165 ms per
epoch, which is why they need the GPU.
