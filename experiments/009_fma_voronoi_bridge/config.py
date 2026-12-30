"""Experiment 009: Fixed-field FMA (a * b + c mod 23) and SoftmaxKV Voronoi bridge compression.

Over F_23, multiplication wants the multiplicative character basis of (F_23*, ×)
while addition wants the additive Fourier basis of (F_23, +). A plain 2-layer
transformer struggles with this basis clash; inserting a SoftmaxKVBridge between
layers 0 and 1 lets layer 0 compute a*b mod 23 and route it through discrete
Voronoi memory slots into layer 1's additive circuit.

Sweep:
  - Baseline: 2-layer transformer with no bridge (``bridge_type=None``).
  - Bridge compression arm: ``SoftmaxKVBridge`` across slot counts
    ``M in [4, 8, 16, 23, 64]``, 3 seeds each.

Predictions:
  1. Baseline stalls well below 100% test accuracy, while ``M >= 23`` groks
     cleanly with ``voronoi_bridge.product_purity`` and ``product_nmi`` near 1.0.
  2. Compressing ``bridge_slots`` below ``p = 23`` forces soft superposition
     across slots (rising ``normalized_entropy``) before grokking breaks down.

Usage:
    crypto-interp sweep --experiment 009_fma_voronoi_bridge --jobs 4
    crypto-interp measure voronoi_bridge --experiment 009_fma_voronoi_bridge
"""

from crypto_interp.training import ExperimentConfig
from crypto_interp.training.sweep import Sweep

CONFIG = ExperimentConfig(
    task="fma",
    modulus=23,
    frac_train=0.4,
    seed=0,
    d_model=64,
    d_mlp=256,
    num_heads=4,
    d_head=16,
    n_ctx=4,
    num_layers=2,
    bridge_type=None,
    bridge_after_layer=0,
    bridge_slots=64,
    bridge_temp=0.5,
    bridge_replace=True,
    lr=1e-3,
    weight_decay=1.0,
    warmup_steps=50,
    num_epochs=15_000,
    batch_size=512,
    lr_schedule="cosine",
    lr_min_ratio=0.1,
    save_every=1000,
    log_every=500,
    eval_every=25,
    device="auto",
    notes="FMA mod 23: baseline vs SoftmaxKVBridge slot-compression sweep.",
)

TAG = "br_{bridge_type}_M{bridge_slots}_s{seed}"
BASELINE = Sweep.cells([{"bridge_type": None, "bridge_slots": 0}], seeds=3, tag=TAG)
BRIDGES = Sweep.grid(
    seeds=3,
    tag=TAG,
    bridge_type=["softmax_kv"],
    bridge_slots=[4, 8, 16, 23, 64],
)
SWEEP = BASELINE + BRIDGES
