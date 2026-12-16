# AGENTS.md

Instructions for AI coding agents working in this repository. Everything in
[CONTRIBUTING.md](CONTRIBUTING.md) applies; this file adds what an agent most
needs to get right.

## Before you change anything

- Read [docs/library.md](docs/library.md) for the layers, the run format and the
  group structure, and [docs/measures.md](docs/measures.md) for what each
  measure computes.
- The package is `crypto_interp/`. Experiments, runs, outputs and notes are
  research data, not code: `experiments/*/runs/`, `outputs/` and `notes/` are
  not in git.

## Commands

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q   # all must pass before a commit
```

Use `ruff==0.17.1` (the pinned version); another version formats differently.

## Rules

1. **Respect the layering** in `tests/test_layering.py`. Figures draw only from
   measure tables.
2. **Write analyses against the group.** Use `ds.structure` (a
   `CyclicStructure`) for the group order, tokens and coordinates; do not
   hard-code `p − 1`, tokens `1..p−1` or discrete logs. Multiplication mod p
   and addition mod p − 1 are the same group, and `tests/test_mul_add_equivalence.py`
   holds the code to that.
3. **Version measures.** If a measure's output for the same checkpoint changes,
   bump its `version`. A new measure needs a section in `docs/measures.md`.
4. **Never rewrite stored runs or the fixture.** Old checkpoints and manifests
   are read through compatibility code (`runs.checkpoint.modern_config`). The
   reference model in `tests/fixtures/` must not change.
5. **Keep docs executable.** Code in `README.md` and `docs/` runs in CI, and
   `pycon` blocks are doctests. Update shown outputs when behaviour changes.
6. **Prove refactors are neutral.** When restructuring code that produces
   results, compare outputs before and after (measures uncached, training
   checkpoints, figures) and report the comparison in the PR.
7. **Name things precisely.** `modulus` is a task's modulus and `n` its group
   order; `p` only where the value must be prime.
8. **Work in pull requests.** Branch from `main`, make coherent commits that
   each pass the checks, and never push to `main` directly.
