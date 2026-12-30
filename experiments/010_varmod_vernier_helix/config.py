"""Experiment 010: Variable-modulus arithmetic (m in 5..35) — Vernier corkscrews vs spontaneous RNS.

Passes the modulus ``m`` directly in the input sequence ``[a, b, m, =]`` while
holding out four unseen primes ``[11, 17, 23, 29]`` completely from training
for zero-shot generalization testing.

Sweep:
  - Tasks: ``var_add`` vs ``var_mul``.
  - Depth: ``num_layers in [1, 2]``, 3 seeds each.

Predictions:
  1. ``var_add`` learns a 3-D Vernier corkscrew in ``W_E`` (high ``vernier_helix.helix_r2``
     at a real period ``T* > max_modulus``) that transfers zero-shot to unseen primes
     (high ``varmod_accuracy.holdout_acc`` and ``holdout_within_1``).
  2. ``var_mul`` discovers spontaneous small-prime RNS periodicity (elevated
     ``vernier_helix.rns_r2`` at ``mod 3`` and ``mod 4``) rather than a single
     long-period corkscrew.

Usage:
    crypto-interp sweep --experiment 010_varmod_vernier_helix --jobs 4
    crypto-interp measure vernier_helix --experiment 010_varmod_vernier_helix
    crypto-interp measure varmod_accuracy --experiment 010_varmod_vernier_helix
"""

from crypto_interp.training import ExperimentConfig
from crypto_interp.training.sweep import Sweep

CONFIG = ExperimentConfig(
    task="var_add",
    modulus=35,
    frac_train=0.6,
    seed=0,
    task_params={"min_modulus": 5, "holdout_moduli": [11, 17, 23, 29]},
    d_model=64,
    d_mlp=256,
    num_heads=4,
    d_head=16,
    n_ctx=4,
    num_layers=2,
    lr=1e-3,
    weight_decay=1.0,
    warmup_steps=50,
    num_epochs=20_000,
    batch_size=512,
    lr_schedule="cosine",
    lr_min_ratio=0.1,
    save_every=2000,
    log_every=500,
    eval_every=25,
    device="auto",
    notes="Variable-modulus m=5..35 (unseen primes held out): Vernier corkscrew vs RNS.",
)

SWEEP = Sweep.grid(
    seeds=3,
    tag="{task}_L{num_layers}_s{seed}",
    task=["var_add", "var_mul"],
    num_layers=[1, 2],
)
