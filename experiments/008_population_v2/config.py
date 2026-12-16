"""Experiment 008: population v2, round 1 — how the structure of a cyclic group
shapes the algorithm a network learns for its operation.

Multiplication mod p is addition mod p − 1 with the tokens renamed
(tests/test_mul_add_equivalence.py), so the group can be chosen freely by
training addition mod n. Round 1 maps where each group's capacity boundary
lies, over MLP width and weight decay, with 3 seeds per cell. Round 2 puts ~40
seeds in the cells where outcomes vary.

Groups (n = the order of the group):

- structure band, n ≈ 96–128 so size is nearly fixed while p−1-style structure
  varies: 96 = 2⁵·3, 101 (prime), 105 = 3·5·7 (odd), 106 = 2·53, 112 = 2⁴·7,
  120 = 2³·3·5, 125 = 5³, 128 = 2⁷;
- size arm, prime n so there is no structure at all: 53, 101, 211;
- bridge: mul_units mod 113, the same group as addition mod 112 plus one
  output class that is never correct; it ties the population to multiplication
  and to the Discrete Log Clock setup.

Predictions, stated before training:

1. Prime n: no CRT failure at any width (a prime-order group has no proper
   subgroup). Across the size arm, the width at which runs start failing rises
   by about one neuron cluster per doubling of n.
2. Doubling: the share of even k, and of the order-2 character k = n/2, in K
   rises with the 2-adic valuation of n; it is at chance for odd n (101, 105,
   125), which have no order-2 character.
3. Two is special: no tripling or quintupling chains (χ_k → χ_3k, χ_5k) beyond
   chance at 105, 120 or 125, since the ReLU's square produces only χ_2k.
4. CRT failure rates differ from the random-K rate Σ_q (1/q)^|K| over the
   primes q dividing n, if the choice of K depends on the group's structure.
5. mul_units 113 and add 112 give the same outcome distribution, if the
   never-correct output class does not matter.
6. De-grokking spikes (measures.loss_spikes) rise across the size arm if they
   are a size effect, and track the smooth n (96, 120) within the band if they
   are structural.

    crypto-interp sweep --experiment 008_population_v2
    crypto-interp runs status --experiment 008_population_v2
"""

from crypto_interp.training import ExperimentConfig
from crypto_interp.training.sweep import Sweep

CONFIG = ExperimentConfig(
    task="add",
    modulus=112,
    frac_train=0.3,
    seed=0,
    d_model=24,
    d_mlp=32,
    num_heads=4,
    d_head=32,
    n_ctx=3,
    num_layers=1,
    lr=1e-3,
    weight_decay=1.0,
    beta1=0.9,
    beta2=0.98,
    warmup_steps=10,
    num_epochs=40_000,
    save_every=500,
    log_every=1000,
    metrics_every=100,
    device="auto",
    notes="Population v2, round 1: capacity boundaries of cyclic groups of chosen structure.",
)

TAG = "{task}{modulus}_m{d_mlp}_wd{weight_decay:g}_s{seed}"
WIDTHS = [12, 16, 20, 24, 32, 48]
WEIGHT_DECAYS = [1.0, 2.0]
BAND = [96, 101, 105, 106, 112, 120, 125, 128]
SIZE_ARM = [53, 101, 211]

GROUPS = Sweep.grid(
    seeds=3,
    tag=TAG,
    task=["add"],
    modulus=sorted(set(BAND) | set(SIZE_ARM)),
    d_mlp=WIDTHS,
    weight_decay=WEIGHT_DECAYS,
)
BRIDGE = Sweep.grid(
    seeds=3, tag=TAG, task=["mul_units"], modulus=[113], d_mlp=WIDTHS, weight_decay=WEIGHT_DECAYS
)
SWEEP = GROUPS + BRIDGE
