# crypto-interp

A toolkit for the mechanistic interpretability of cryptographically relevant
computational number theory.

When a neural network learns a number-theoretic task, what algorithm does it
learn? It might rediscover the one mathematicians know, find a variant, or do
something else. Which parts of the answer are forced by the mathematics, and
which come from the network's own constraints? crypto-interp trains small
transformers on such tasks and takes them apart. It starts with modular
arithmetic and the cyclic groups it lives in, the substrate of discrete-log and
lattice-based cryptography, and builds toward harder primitives and their
compositions.

Claims are made about populations of trained models, not single examples. A
mechanism is measured by named, versioned analyses that run over hundreds of
runs and return tables. A statement such as "this failure occurs at small
width when the group order has these factors" therefore comes with a
denominator, and anyone can regenerate it from the repository.

<p align="center">
  <img src="docs/img/cluster_k10.png" width="560"
       alt="The χ10 neuron cluster's output over all input pairs: noise in natural order, clean diagonal stripes in discrete-log order, matching cos(θ(a)+θ(b)).">
</p>

*An example of what the toolkit finds. A one-layer transformer trained on
multiplication mod 113 computes with the characters of the multiplicative
group. These 13 MLP neurons look like noise in natural order, but once inputs
are sorted by discrete log their output is cos(θ₁₀(a) + θ₁₀(b)) (correlation
0.965). Reproduce it with
`crypto-interp figure cluster --run tests/fixtures/mul_p113_d24_m32_seed1 --k 10 --out cluster.png`.*

## Install

```bash no-run
git clone https://github.com/Praz314159/crypto-interp && cd crypto-interp
pip install -e .            # Python ≥ 3.10; CPU is enough for everything but training sweeps
```

The repository includes a trained model, `tests/fixtures/mul_p113_d24_m32_seed1`
(multiplication mod 113), so everything below except training runs without a GPU:

```bash
crypto-interp measure kernel_noise --run tests/fixtures/mul_p113_d24_m32_seed1
crypto-interp measure helpers --run tests/fixtures/mul_p113_d24_m32_seed1
crypto-interp figure walkthrough --run tests/fixtures/mul_p113_d24_m32_seed1 --a 7 --b 12 --out walkthrough.png
```

## Architecture

The package is a stack of layers. Each layer imports only from layers below it,
and `tests/test_layering.py` enforces this.

```text
 cli        crypto-interp: train · sweep · runs · measure · figure
 ─────────────────────────────────────────────────────────────────────────────────
 figures    plots drawn from measure tables only     viz    one forward pass, drawn
 ─────────────────────────────────────────────────────────────────────────────────
 measures   named, versioned, cached analyses → tables, over runs and populations
 ─────────────────────────────────────────────────────────────────────────────────
 interp     Session · activation caches and hooks · patching · ablation · character bases
 ─────────────────────────────────────────────────────────────────────────────────
 training   training loop, callbacks, sweeps         runs   checkpoints · manifests · run index
 ─────────────────────────────────────────────────────────────────────────────────
 models     one-layer transformer with hook points   data   tasks and the group each computes
 ─────────────────────────────────────────────────────────────────────────────────
 reference  textbook algorithms (Tonelli–Shanks, Cipolla)      theory   closed-form results
```

**models** is a one-layer transformer with a hook point at every internal
activation. Its hook names (`blocks.0.mlp.hook_post`), activation cache,
`run_with_hooks` and patching helpers follow
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens), so
anyone who knows TransformerLens can read the internals. The model is our own,
because every model here is trained from scratch. Everything above this layer
is what TransformerLens does not attempt: the number-theoretic structure, the
measures, and the management of runs.

**data** defines the tasks. Each task that computes a cyclic group's operation
carries that group as a `CyclicStructure`: its order n, the tokens that are
group elements, and each token's coordinate in ℤ/n. Addition mod n is the group
itself. Multiplication mod p is addition mod p − 1 with the tokens renamed by
the discrete log, and `mul_units` restricts it to the units, as in the Discrete
Log Clock setup. Because every analysis is written against the structure, the
same measures apply to any cyclic group, of prime order or not.

**runs** makes every run self-describing. A checkpoint records its task, model
and training config, and a manifest describes the run for the run index, which
finds runs by config. **training** trains one run or a sweep, and records each
character's energy in the embedding during training.

**interp** holds the primitives: a `Session` (one model with its dataset,
character basis and shared forward passes), activation caches over the input
grids, character bases and projections, ablation of a character from the
embedding, and activation patching.

**measures** is where results come from. A measure is a function of a
`Session` that returns a dataclass. It is registered under a name and version,
cached by checkpoint content, and evaluated on one checkpoint, a training
trajectory or a population of runs. The 13 measures fall into five families:
which characters a model uses and how (energy support, ablation, helpers,
neuron clusters), the kernel/noise decomposition and the CRT regime, where
errors occur, the geometry of the embedding's clocks, and training dynamics.
See [docs/measures.md](docs/measures.md).

**figures** draws only from measure tables, so anything a plot shows is first a
measure: cached, versioned, testable, and exportable as data. **viz** draws one
forward pass of a live model. **cli** is a thin command over all of it.

## What it can do

**Train** one run, or a sweep of seeds over a grid of config overrides
(`infra/runpod/` runs sweeps on a rented GPU):

```bash no-run
crypto-interp train --experiment 003_dmodel_sweep_p113 --seed 1 --set d_model=24 --set d_mlp=32
crypto-interp sweep --experiment 003_dmodel_sweep_p113 --seeds 1..20 --set d_model=24 \
    --grid d_mlp=20,32 --grid weight_decay=1,2 --jobs 4
```

**Select runs** by config, and **measure** one checkpoint, a training
trajectory or a population, as a table:

```python no-run
from crypto_interp import measures, runs

pop = runs.query(experiment="003", d_model=24, d_mlp=20, seed=range(1, 21))
table = measures.kernel_noise.over(pop)  # one row per run
trajectory = measures.kernel_noise.over(pop[0], checkpoints="all")  # one row per checkpoint
```

**Inspect one model** through its `Session` and the same measures:

```pycon
>>> from crypto_interp import measures
>>> from crypto_interp.interp import Session
>>> S = Session.from_run("tests/fixtures/mul_p113_d24_m32_seed1")
>>> measures.energy_support(S).K  # the characters the model uses
(3, 10, 20, 51)
>>> measures.helpers(S).helpers  # χ20 has no neurons: the ReLU's second harmonic of χ10
(20,)
>>> S.ds.structure.n, S.ds.structure.order(56)  # the group (Z/113)*, of order 112
(112, 2)

```

**Add a measure.** It gets caching, population tables and the CLI for free:

```python
from dataclasses import dataclass

from crypto_interp.measures import measure


@dataclass
class EmbeddingNorm:
    norm: float


@measure("embedding_norm", version=1)
def embedding_norm(S) -> EmbeddingNorm:
    return EmbeddingNorm(float(S.model.embed.W_E.norm()))
```

**Intervene** by ablating a character from the embedding or patching
activations between forward passes ([docs/library.md](docs/library.md#interventions)),
and **plot**: `crypto-interp figure list` shows the 20 figure recipes.

## Documentation

- [Quickstart](docs/quickstart.md): the bundled model from the command line and from Python.
- [Tutorial](docs/tutorial.md): train, select runs, measure a population, write a measure.
- [Measures](docs/measures.md): every measure, what it computes, and its fields.
- [Library](docs/library.md): the layers, the run format, the group structure, and interventions.

Every code example in this README and in `docs/` runs in CI against the bundled
model, and shown outputs are checked.

## Layout

```text
crypto_interp/                      the package (the layers above)
experiments/<id>_<name>/config.py   one experiment's base config; its runs/ are not in git
infra/runpod/                       training sweeps on a rented GPU
docs/                               quickstart, tutorial, measure reference, library guide
tests/                              unit tests, and the bundled model in tests/fixtures/
```

## Citing

See [`CITATION.cff`](CITATION.cff). The code is MIT-licensed ([`LICENSE`](LICENSE)).
