# crypto-interp

[![CI](https://github.com/Praz314159/crypto-interp/actions/workflows/ci.yml/badge.svg)](https://github.com/Praz314159/crypto-interp/actions/workflows/ci.yml)

A toolkit for the mechanistic interpretability of cryptographically relevant
computational number theory.

crypto-interp trains small transformers on number-theoretic tasks and
reverse-engineers the algorithms they learn: whether they rediscover the
algorithms mathematicians know, find variants, or do something else, and which
parts of the answer the mathematics forces. It starts with modular arithmetic
in cyclic groups and builds toward harder primitives and their compositions.
Claims are made about populations of trained models, through versioned
analyses that anyone can regenerate from the repository.

## Features

- **Generalized algebraic & cryptographic tasks.** Cyclic groups (`add`, `mul`,
  `mul_units`), prime-field ring composition (`fma`: $a\cdot b + c \bmod p$),
  variable-modulus arithmetic with zero-shot held-out moduli (`var_add`,
  `var_mul`), and toy Learning With Errors (`lwe`: $\langle a, s\rangle + e
  \bmod q$), each backed by a typed `AlgebraicStructure`.
- **Fast, pluggable transformers.** BLAS/SDPA-accelerated multi-layer
  transformers with exact `last_token_only` training pruning, pluggable input
  encoders (`token`, SALSA-FRESCA `angular`), and inter-block basis bridges
  (`softmax_kv`) with named `HookPoint`s.
- **Measures.** Named, versioned, cached analyses — cyclic characters/clocks,
  kernel/noise decompositions, Vernier corkscrews & RNS (`vernier_helix`),
  per-modulus generalization (`varmod_accuracy`), Voronoi bridge routing
  (`voronoi_bridge`), and SALSA differential secret recovery (`lwe_recovery`) —
  returning pandas tables.
- **Self-describing runs.** Checkpoints record their task, model, training
  config, and minibatch RNG state for bit-exact resume; a run index selects
  runs by config.
- **Interventions.** Hooks, activation caches, character ablation and activation
  patching, following TransformerLens conventions.
- **Training and sweeps**, locally (with optional minibatching, cosine LR, and
  `eval_every` cadence) or on a rented GPU (`infra/runpod/`).
- **Figures and a CLI** built on the measures.
- **Checked documentation.** Every code example in this README and in `docs/`
  runs in CI.

## Install

```bash no-run
git clone https://github.com/Praz314159/crypto-interp && cd crypto-interp
pip install -e .            # Python ≥ 3.10
```

## Quick start

A trained model ships with the repository: `tests/fixtures/mul_p113_d24_m32_seed1`,
multiplication mod 113. No training or GPU needed.

```bash
crypto-interp measure kernel_noise --run tests/fixtures/mul_p113_d24_m32_seed1
crypto-interp measure helpers --run tests/fixtures/mul_p113_d24_m32_seed1
crypto-interp figure cluster --run tests/fixtures/mul_p113_d24_m32_seed1 --k 10 --out cluster.png
```

```pycon
>>> from crypto_interp import measures
>>> from crypto_interp.interp import Session
>>> S = Session.from_run("tests/fixtures/mul_p113_d24_m32_seed1")
>>> measures.energy_support(S).K  # characters the model uses
(3, 10, 20, 51)
>>> measures.helpers(S).helpers  # characters with no neurons of their own
(20,)

```

## Architecture

Each layer imports only from the layers below it (enforced by
`tests/test_layering.py`).

```text
cli
figures · viz
measures
interp
training · runs
models · data
reference · theory
```

| Layer | Responsibility |
|---|---|
| `cli` | The `crypto-interp` command: `train`, `sweep`, `runs`, `measure`, `figure`. |
| `figures` | Plots drawn only from measure tables. |
| `viz` | A drawing of one forward pass through a live model. |
| `measures` | Named, versioned analyses; cached by checkpoint content; mapped over runs into tables. |
| `interp` | `Session`, activation caches, hooks, patching, character ablation, character bases. |
| `training` | Training loop, callbacks, sweeps. |
| `runs` | Self-describing checkpoints, manifests, and the run index. |
| `models` | Fast BLAS/SDPA transformer with hook points, pluggable `InputEncoder`s (`token`, `angular`), and `Bridge`s (`softmax_kv`). |
| `data` | Tasks (`add`, `mul`, `fma`, `var_add`, `var_mul`, `lwe`) and typed `AlgebraicStructure`s (`Cyclic`, `Field`, `VariableModulus`, `Module`). |
| `reference` | Textbook algorithms (Tonelli–Shanks, Cipolla). |
| `theory` | Closed-form results the measures are compared against. |

Multiplication mod p is addition mod p − 1 with the tokens renamed by the
discrete log. `CyclicStructure` records the group order, its tokens and their
coordinates, and every analysis is written against it.

## Usage

Train one run, or sweep seeds over a grid of overrides:

```bash no-run
crypto-interp train --experiment 003_dmodel_sweep_p113 --seed 1 --set d_model=24 --set d_mlp=32
crypto-interp sweep --experiment 003_dmodel_sweep_p113 --seeds 1..20 --grid d_mlp=20,32 --jobs 4
```

Select runs and measure them:

```python no-run
from crypto_interp import measures, runs

pop = runs.query(experiment="003", d_model=24, d_mlp=20)
measures.kernel_noise.over(pop)  # one row per run
measures.kernel_noise.over(pop[0], checkpoints="all")  # one row per checkpoint
```

Add a measure:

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

List the figures:

```bash
crypto-interp figure list
```

## Documentation

| Page | Contents |
|---|---|
| [Quickstart](docs/quickstart.md) | The bundled model from the command line and from Python. |
| [Tutorial](docs/tutorial.md) | Train, select runs, measure a population, write a measure. |
| [Measures](docs/measures.md) | Every measure, what it computes, and its fields. |
| [Library](docs/library.md) | Layers, run format, the group structure, interventions. |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, checks and conventions.
AI coding agents should also read [AGENTS.md](AGENTS.md).

## Citing

See [`CITATION.cff`](CITATION.cff). MIT-licensed ([`LICENSE`](LICENSE)).
