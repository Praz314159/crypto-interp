"""Experiment 013: Platonic Clocks vs. Activation Nonlinearity on mul mod 113.

Causally tests two questions directly following Lab 1 (``mul_p113``):
  1. Platonic convergence: Do ReLU, GELU, pure quadratic (``sq`` = x^2), and
     odd ``tanh`` all converge to sparse discrete-log Fourier clocks?
  2. Helper causality & symmetry breaking: Lab 1 observed 37/37 auxiliary
     helpers at exact doubling frequency ``2k``, attributed to ReLU's quadratic
     ``x^2`` term. Does ``sq`` drop ``2k`` helpers (via two-neuron cos^2 + sin^2
     cancellation)? And since ``tanh`` is strictly odd (``f''(0) = 0``), must
     ``tanh`` break symmetry by shifting MLP pre-activations away from 0 toward
     the peak curvature point ``|z| = atanh(1/sqrt(3)) ≈ 0.658``?

Usage:
    crypto-interp sweep --experiment 013_activation_platonic --jobs 4
    crypto-interp measure helpers --experiment 013_activation_platonic
"""

from crypto_interp.training import ExperimentConfig
from crypto_interp.training.sweep import Sweep

CONFIG = ExperimentConfig(
    task="mul",
    modulus=113,
    frac_train=0.4,
    seed=0,
    d_model=48,
    d_mlp=64,
    num_heads=4,
    d_head=32,
    n_ctx=3,
    num_layers=1,
    act_fn="relu",
    lr=1e-3,
    weight_decay=0.5,
    beta1=0.9,
    beta2=0.98,
    warmup_steps=50,
    num_epochs=10_000,
    batch_size=512,
    lr_schedule="cosine",
    lr_min_ratio=0.05,
    eval_every=50,
    save_every=2000,
    log_every=2000,
    early_stop_loss=1e-5,
    early_stop_patience=200,
    device="auto",
    notes=(
        "Causal activation sweep on mul mod 113 (d_model=48, d_mlp=64, d_head=32, "
        "frac_train=0.4, batch_size=512, wd=0.5, cosine LR): ReLU vs GELU vs x^2 vs odd tanh."
    ),
)

SWEEP = Sweep.grid(
    seeds=4,
    tag="act_{act_fn}_s{seed}",
    act_fn=["relu", "gelu", "sq", "tanh"],
)
