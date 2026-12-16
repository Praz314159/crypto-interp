# Contributing

Thanks for your interest. This guide covers setting up, the checks a change
must pass, and the conventions that keep results reproducible. For how the
package is organised, read [docs/library.md](docs/library.md) first.

## Setup

```bash
git clone https://github.com/Praz314159/crypto-interp && cd crypto-interp
pip install -e ".[dev]"     # Python ≥ 3.10; adds pytest and the pinned ruff
```

## Checks

CI runs these on Python 3.10, 3.11 and 3.12; run them before you push:

```bash
ruff check .
ruff format --check .
pytest -q
```

`ruff` is pinned (`ruff==0.17.1`) so local and CI formatting agree. The suite
includes `tests/test_docs.py`, which runs every code block in `README.md` and
`docs/`, so documentation that drifts from the code fails CI.

## Workflow

- Work on a branch and open a pull request against `main`.
- Keep each commit coherent and passing on its own: one change, with its tests
  and docs, and a message that says what changed and why.
- A refactor should not change results. Show it in the PR, for example by
  comparing measure outputs or training checkpoints before and after.

## Conventions

**Layering.** Each subpackage imports only from the layers below it, as listed
in `tests/test_layering.py`. Figures draw only from measure tables, never from
models.

**Measures.**

- A measure is a function of a `Session` returning a dataclass, registered with
  `@measure(name, version)`. Scalar and tuple fields become table columns;
  arrays stay in the cache.
- Bump `version` whenever the output for the same checkpoint changes, so stale
  cached results are not reused.
- Every measure needs a `###` section in `docs/measures.md`; a test enforces it.

**Tasks.** A task is a `build(modulus, frac_train, seed) -> Dataset` function in
`crypto_interp/data/`, registered in `_TASKS`. A task that computes a cyclic
group's operation sets the dataset's `structure` and is listed in
`GROUP_TASKS`; every measure then applies to it.

**Names.** `modulus` is the task's modulus (prime for the multiplication tasks).
`n` is the order of the task's cyclic group. `p` is reserved for functions that
take a prime.

**Runs and data.**

- An experiment is `experiments/<id>_<name>/config.py` defining `CONFIG`. Its
  `runs/` directory is not committed.
- Stored runs are never rewritten in place. Readers adapt to older formats
  (see `runs.checkpoint.modern_config`), and a run with a known problem is
  marked `"excluded"` in its manifest rather than deleted.
- Do not modify the reference model in `tests/fixtures/`; tests and docs depend
  on its exact numbers.

**Docs.** Code blocks tagged `bash`, `python` or `pycon` run in CI; `pycon`
output is checked as a doctest. Add `no-run` to a block's info string (as in
`bash no-run`) only when it cannot run in CI, such as installation or long
training.
