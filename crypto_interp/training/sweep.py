"""Sweep specs: an experiment's population of runs, declared in its config.

A :class:`Sweep` is a set of runs, each a cell of config overrides and a seed,
named by one tag format. An experiment's ``config.py`` defines ``SWEEP``
beside ``CONFIG``::

    ROUND1 = Sweep.grid(seeds=3, tag="m{d_mlp}_wd{weight_decay:g}_s{seed}",
                        d_mlp=[16, 32], weight_decay=[1.0, 2.0])
    ROUND2 = Sweep.cells([{"d_mlp": 16, "weight_decay": 2.0}], seeds=40, tag=ROUND1.tag)
    SWEEP = ROUND1 + ROUND2

Seeds are a count: ``seeds=3`` is seeds 1, 2, 3. A union keeps every run of
both parts, so the 40 seeds of a round-2 cell extend its 3 round-1 seeds rather
than repeat them. ``crypto-interp sweep --experiment X`` trains whatever is not
on disk, and :func:`status` (``crypto-interp runs status``) checks the
population against the spec.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import MISSING, dataclass, fields, replace
from pathlib import Path
from typing import Any

from .config import ExperimentConfig

# Fields that change how a run is recorded, not what is trained. They do not
# make a stored run differ from its spec.
CADENCE_FIELDS = frozenset(
    {
        "log_every",
        "save_every",
        "eval_every",
        "metrics_every",
        "fine_grained_until",
        "device",
        "notes",
        "early_stop_loss",
        "early_stop_patience",
    }
)


def _config_defaults() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(ExperimentConfig):
        if f.default is not MISSING:
            out[f.name] = f.default
        elif f.default_factory is not MISSING:
            out[f.name] = f.default_factory()
    return out


_CONFIG_DEFAULTS: dict[str, Any] = _config_defaults()

STATUSES = ("finished", "unfinished", "missing", "mismatched", "unexpected")


def with_overrides(cfg: ExperimentConfig, overrides: Mapping[str, Any]) -> ExperimentConfig:
    """``cfg`` with ``overrides`` applied, each coerced to its field's type.

    Dotted/nested ``task_params__<key>`` entries merge cleanly into a fresh copy
    of ``cfg.task_params``, enabling ``Sweep.grid`` and CLI ``--set`` over
    task-specific parameters (e.g. ``task_params__sigma=1.0``).
    """
    types = {f.name: f.type for f in fields(cfg)}
    coerced: dict[str, Any] = {}
    task_param_updates: dict[str, Any] = {}
    for key, value in overrides.items():
        if key.startswith("task_params__"):
            sub = key.removeprefix("task_params__")
            if not sub:
                raise ValueError("empty task_params__ key")
            if isinstance(value, str) and value.lower() in {"true", "false"}:
                task_param_updates[sub] = value.lower() == "true"
            else:
                task_param_updates[sub] = value
            continue
        if key not in types:
            raise ValueError(f"unknown config field {key!r}; known: {sorted(types)}")
        t = types[key] if isinstance(types[key], str) else types[key].__name__
        if t == "bool":
            coerced[key] = str(value).lower() in {"1", "true", "yes"}
        elif t in ("int", "float"):
            coerced[key] = {"int": int, "float": float}[t](value)
        elif t == "int | None":
            coerced[key] = None if value in (None, "", "none", "None") else int(value)
        elif t == "str | None":
            coerced[key] = None if value in (None, "", "none", "None") else str(value)
        elif t in ("list[int]", "tuple[int, ...]"):
            if isinstance(value, str):
                coerced[key] = [int(v.strip()) for v in value.split(",") if v.strip()]
            else:
                coerced[key] = [int(v) for v in value]
        else:
            coerced[key] = value
    if task_param_updates:
        base_tp = coerced.get("task_params", cfg.task_params)
        coerced["task_params"] = {**base_tp, **task_param_updates}
    return replace(cfg, **coerced)


@dataclass(frozen=True)
class SweepRun:
    """One run of a sweep: its name, and the overrides (seed included) that define it."""

    tag: str
    overrides: dict[str, Any]

    @property
    def seed(self) -> int:
        return self.overrides["seed"]


@dataclass(frozen=True)
class Sweep:
    """A population of runs: cells of config overrides, each with a set of seeds."""

    tag: str
    _runs: tuple[tuple[tuple[tuple[str, Any], ...], int], ...]  # ((cell items), seed)

    def __post_init__(self):
        tags: dict[str, tuple] = {}
        for cell, seed in self._runs:
            name = self.tag.format(**dict(cell), seed=seed)
            if tags.setdefault(name, (cell, seed)) != (cell, seed):
                raise ValueError(
                    f"tag {self.tag!r} names two different runs {name!r}: "
                    f"{dict(tags[name][0])} seed {tags[name][1]} and {dict(cell)} seed {seed}"
                )

    @classmethod
    def grid(cls, *, seeds: int | Iterable[int], tag: str, **axes: Iterable) -> Sweep:
        """Every combination of the ``axes`` values, each with ``seeds``."""
        cells = [dict(zip(axes, combo, strict=True)) for combo in itertools.product(*axes.values())]
        return cls.cells(cells, seeds=seeds, tag=tag)

    @classmethod
    def cells(
        cls, cells: Iterable[Mapping[str, Any]], *, seeds: int | Iterable[int], tag: str
    ) -> Sweep:
        """The given cells, each with ``seeds`` (a count n means seeds 1..n)."""
        seed_list = list(range(1, seeds + 1)) if isinstance(seeds, int) else list(seeds)
        runs = []
        for cell in cells:
            if "seed" in cell:
                raise ValueError("a cell may not set the seed; use seeds=")
            items = tuple(sorted(cell.items()))
            runs.extend((items, s) for s in seed_list)
        return cls(tag, tuple(dict.fromkeys(runs)))

    def __add__(self, other: Sweep) -> Sweep:
        if other.tag != self.tag:
            raise ValueError(
                f"cannot join sweeps named by different tags: {self.tag!r}, {other.tag!r}"
            )
        return Sweep(self.tag, tuple(dict.fromkeys(self._runs + other._runs)))

    def __iter__(self) -> Iterator[SweepRun]:
        for cell, seed in self._runs:
            yield SweepRun(self.tag.format(**dict(cell), seed=seed), {**dict(cell), "seed": seed})

    def __len__(self) -> int:
        return len(self._runs)

    @property
    def cell_keys(self) -> list[str]:
        """The override keys that vary across the sweep's cells."""
        return sorted({k for cell, _ in self._runs for k, _ in cell})


# ---------- status ----------


def _differences(expected: dict, stored: dict) -> list[str]:
    """Run-defining fields whose stored value differs from the spec's."""
    out = []
    for key, want in expected.items():
        if key in CADENCE_FIELDS:
            continue
        if key not in stored:
            if key in _CONFIG_DEFAULTS and want == _CONFIG_DEFAULTS[key]:
                continue
            have = None
        else:
            have = stored[key]
        if isinstance(want, float) and isinstance(have, (int, float)):
            same = float(have) == want
        elif isinstance(want, tuple) and isinstance(have, list):
            same = list(want) == have
        else:
            same = have == want
        if not same:
            out.append(f"{key}: {have!r} (spec {want!r})")
    return out


def finished(run_dir: str | Path, cfg: ExperimentConfig) -> bool:
    """Whether the run in ``run_dir`` is done under ``cfg``: its latest checkpoint
    is at the final epoch, or it stopped early under the config's early-stop rule."""
    from ..runs import checkpoint_epoch, checkpoint_paths

    run_dir = Path(run_dir)
    ckpts = checkpoint_paths(run_dir)
    if not ckpts:
        return False
    if checkpoint_epoch(ckpts[-1]) >= cfg.num_epochs - 1:
        return True
    losses = run_dir / "losses.pt"
    if cfg.early_stop_loss > 0 and losses.exists():
        import torch

        test = torch.load(losses, weights_only=False)["test_losses"]
        return bool(test) and test[-1] < cfg.early_stop_loss
    return False


def status(sweep: Sweep, base: ExperimentConfig, runs_dir: str | Path):
    """One row per expected run (and per unexpected run directory): its status
    (see :data:`STATUSES`) and, for a mismatch, which fields differ."""
    import pandas as pd

    from ..runs import Run, checkpoint_epoch, checkpoint_paths

    runs_dir = Path(runs_dir)
    rows, expected_tags = [], set()
    for run in sweep:
        expected_tags.add(run.tag)
        row = {"tag": run.tag, **run.overrides, "status": "missing", "detail": ""}
        path = runs_dir / run.tag
        ckpts = checkpoint_paths(path)
        if ckpts:
            cfg = with_overrides(base, run.overrides)
            stored = Run.open(path).config()
            diff = _differences(cfg.to_checkpoint_dict(), stored)
            latest = checkpoint_epoch(ckpts[-1])
            if diff:
                row.update(status="mismatched", detail="; ".join(diff))
            elif finished(path, cfg):
                row.update(status="finished", detail=f"epoch {latest}")
            else:
                row.update(status="unfinished", detail=f"epoch {latest} of {cfg.num_epochs - 1}")
        rows.append(row)
    if runs_dir.exists():
        for path in sorted(runs_dir.iterdir()):
            if path.is_dir() and path.name not in expected_tags and checkpoint_paths(path):
                rows.append({"tag": path.name, "status": "unexpected", "detail": "not in the spec"})
    return pd.DataFrame(rows)
