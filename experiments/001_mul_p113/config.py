"""Experiment 001: modular multiplication mod 113, at Nanda et al.'s setup.

Nanda et al.'s modular-addition hyperparameters, applied to multiplication, so
the same Fourier and ablation methods apply and the difference shows: the
additive versus the multiplicative character basis.

    crypto-interp train --experiment 001_mul_p113 --seed 1
"""

from crypto_interp.training import ExperimentConfig

CONFIG = ExperimentConfig(
    task="mul",
    modulus=113,
    frac_train=0.3,
    seed=0,
    # Architecture (Nanda exact)
    d_model=128,
    d_mlp=512,
    num_heads=4,
    d_head=32,
    n_ctx=3,
    num_layers=1,
    # Optimization (Nanda exact)
    lr=1e-3,
    weight_decay=1.0,
    beta1=0.9,
    beta2=0.98,
    warmup_steps=10,
    num_epochs=8_000,
    # Logging
    save_every=500,
    log_every=100,
    metrics_every=50,
    # "auto" never picks MPS, which lacks float64: Nanda et al. find float64
    # cross-entropy essential for clean grokking dynamics.
    device="auto",
    notes=(
        "Does Nanda et al.'s Fourier algorithm for modular addition carry over "
        "to multiplication? Prediction: the same circuit, sparse in the "
        "multiplicative character basis of (Z/p)* rather than the additive "
        "basis of Z/p."
    ),
)
