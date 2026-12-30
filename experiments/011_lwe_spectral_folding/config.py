"""Experiment 011: Toy LWE (q=29, dim=7, h=3, sigma=0.5) — Token vs SALSA Angular embeddings.

Trains small 2-layer transformers on quenched-noise ternary LWE samples
``(a_0, ..., a_6, =) -> (<a, s> + e) mod 29`` and evaluates secret recovery
via the batched SALSA differential attack (``measures.lwe_recovery``).

Sweep:
  - Input encoders: unconstrained ``embed_type="token"`` vs fixed harmonic
    SALSA-FRESCA ``embed_type="angular"``.
  - Width / regularization: ``weight_decay in [0.5, 1.0]``, 3 seeds each.

Predictions:
  1. Both encoders learn a denoised plane (``test_noiseless_acc > test_acc``)
     while absorbing quenched errors into orthogonal off-plane dimensions
     (elevated ``vernier_helix.broadband_floor``).
  2. ``embed_type="angular"`` eliminates the opaque token-table search and
     accelerates exact SALSA secret recovery (``lwe_recovery.secret_recovered``),
     while ``embed_type="token"`` concentrates ``W_E`` energy on folded secret
     frequencies (high ``we_secret_freq_share``).

Usage:
    crypto-interp sweep --experiment 011_lwe_spectral_folding --jobs 4
    crypto-interp measure lwe_recovery --experiment 011_lwe_spectral_folding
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
    embed_type="token",
    lr=1e-3,
    weight_decay=1.0,
    warmup_steps=50,
    num_epochs=15_000,
    batch_size=256,
    lr_schedule="cosine",
    lr_min_ratio=0.1,
    save_every=1500,
    log_every=500,
    eval_every=25,
    device="auto",
    notes="Toy LWE q=29 n=7 h=3 sigma=0.5: opaque token W_E vs SALSA angular encoding.",
)

SWEEP = Sweep.grid(
    seeds=3,
    tag="enc_{embed_type}_wd{weight_decay:g}_s{seed}",
    embed_type=["token", "angular"],
    weight_decay=[0.5, 1.0],
)
