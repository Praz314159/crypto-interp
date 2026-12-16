"""Experiment 006: modular addition mod 113, Nanda et al.'s original task.

The same architecture as the multiplication baseline (experiment 001), with
task="add". Addition mod 113 is the cyclic group Z/113, of prime order, so its
characters are the ordinary Fourier modes and no CRT failure is possible. It is
the contrast case for multiplication mod 113, whose group (Z/113)* has order
112 = 2^4 * 7. Every measure applies to it through the task's CyclicStructure.

    crypto-interp train --experiment 006_add_p113 --seed 1
"""

from crypto_interp.training import ExperimentConfig

CONFIG = ExperimentConfig(
    task="add",
    modulus=113,
    frac_train=0.3,
    seed=0,
    d_model=128,
    d_mlp=512,
    num_heads=4,
    d_head=32,
    n_ctx=3,
    num_layers=1,
    lr=1e-3,
    weight_decay=1.0,
    beta1=0.9,
    beta2=0.98,
    warmup_steps=10,
    num_epochs=20_000,
    save_every=500,
    log_every=500,
    metrics_every=50,
    device="auto",
    notes=(
        "Modular addition mod 113, Nanda et al.'s task: the contrast case for "
        "multiplication mod 113, analysed with the same measures."
    ),
)
