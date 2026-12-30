"""Experiment 012: LWE (h x sigma) phase boundary for SALSA angular transformers.

In Experiment 011, ``embed_type="angular"`` recovered the exact ternary secret
on 6/6 seeds at ``(q=29, dim=7, h=3, sigma=0.5)`` while opaque ``token`` failed
0/6. This sweep maps the exact failure boundary as secret Hamming weight ``h``
and Gaussian noise ``sigma`` increase:

  - Secret density: ``hamming_weight in [2, 3, 4, 5]`` (out of ``dim=7``)
  - Noise scale: ``sigma in [0.0, 0.5, 1.0, 1.5, 2.0]`` (``sigma/q`` up to 0.069)
  - 2 seeds per cell (40 runs total), ``num_epochs=10_000`` (~15-18 min locally).

Predictions:
  1. Exact SALSA secret recovery holds across low ``(h, sigma)`` and exhibits a
     sharp diagonal cliff in ``(h, sigma)`` space rather than gradual decay.
  2. Comparing ``lwe_recovery.max_head_secret_mass`` against chance ``h / dim``
     separates *attention coordinate-selection collapse* from *MLP modular-sum
     noise overflow* right at the cliff.

Usage:
    crypto-interp sweep --experiment 012_lwe_phase_boundary --jobs 4 --threads-per-job 2
    crypto-interp measure lwe_recovery --experiment 012_lwe_phase_boundary
    crypto-interp figure lwe-phase-diagram --experiment 012_lwe_phase_boundary --out lwe_phase.png
"""

from crypto_interp.training import ExperimentConfig
from crypto_interp.training.sweep import Sweep

CONFIG = ExperimentConfig(
    task="lwe",
    modulus=29,
    frac_train=0.6,
    seed=0,
    task_params={
        "dim": 7,
        "hamming_weight": 3,
        "secret_type": "ternary",
        "sigma": 0.5,
        "noise_mode": "quenched",
        "n_samples": 20_000,
    },
    d_model=64,
    d_mlp=256,
    num_heads=4,
    d_head=16,
    n_ctx=8,
    num_layers=2,
    embed_type="angular",
    lr=1e-3,
    weight_decay=0.5,
    warmup_steps=50,
    num_epochs=10_000,
    batch_size=256,
    lr_schedule="cosine",
    lr_min_ratio=0.1,
    save_every=2500,
    log_every=500,
    eval_every=50,
    device="auto",
    notes="LWE (h x sigma) phase boundary on q=29, dim=7 with SALSA angular encoding.",
)

SWEEP = Sweep.grid(
    seeds=2,
    tag="h{task_params__hamming_weight}_sig{task_params__sigma:g}_s{seed}",
    task_params__hamming_weight=[2, 3, 4, 5],
    task_params__sigma=[0.0, 0.5, 1.0, 1.5, 2.0],
)
