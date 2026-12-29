"""``crypto-interp train`` and ``crypto-interp sweep``.

``sweep`` has two forms. With ``--seeds`` it trains seeds × a grid of overrides
given as flags. Without, it trains the experiment's declared population, the
``SWEEP`` in its ``config.py`` (see :mod:`crypto_interp.training.sweep`): every
run of the spec that is not on disk yet.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

from ..runs import DEFAULT_ROOT, checkpoint_paths
from .select import parse_assignments, parse_value

# Fields that change how often things are logged, not what is trained; they
# are left out of default run names.
_CADENCE = {
    "log_every",
    "save_every",
    "eval_every",
    "metrics_every",
    "device",
    "notes",
    "early_stop_loss",
    "early_stop_patience",
}


def load_experiment(root: Path, experiment: str):
    """The module ``<root>/<experiment>/config.py``."""
    path = Path(root) / experiment / "config.py"
    if not path.exists():
        raise SystemExit(f"no config at {path}")
    spec = importlib.util.spec_from_file_location(f"experiment_{experiment}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_experiment_config(root: Path, experiment: str):
    """``CONFIG`` from ``<root>/<experiment>/config.py``."""
    return load_experiment(root, experiment).CONFIG


def load_experiment_sweep(root: Path, experiment: str):
    """``(CONFIG, SWEEP)`` from the experiment's ``config.py``; it must declare ``SWEEP``."""
    module = load_experiment(root, experiment)
    if not hasattr(module, "SWEEP"):
        raise SystemExit(f"{experiment}/config.py declares no SWEEP; pass --seeds and --grid")
    return module.CONFIG, module.SWEEP


def with_overrides(cfg, overrides: dict):
    """``cfg`` with ``overrides`` applied, each coerced to its field's type."""
    from ..training.sweep import with_overrides as apply

    try:
        return apply(cfg, overrides)
    except ValueError as e:
        raise SystemExit(str(e)) from e


def default_tag(overrides: dict, seed: int) -> str:
    """``d_model24_d_mlp32_seed3`` from the run-defining overrides and the seed."""
    parts = [
        f"{k}{v:g}" if isinstance(v, float) else f"{k}{v}"
        for k, v in sorted(overrides.items())
        if k not in _CADENCE | {"seed"}
    ]
    return "_".join(parts + [f"seed{seed}"])


def add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--experiment", required=True, help="directory under the experiments root")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config field, repeatable (d_model=24, weight_decay=2)",
    )
    p.add_argument("--num-epochs", type=int)
    p.add_argument("--save-every", type=int)
    p.add_argument("--metrics-every", type=int)
    p.add_argument("--device")


def _cli_overrides(args) -> dict:
    out = parse_assignments(args.set)
    for key in ("num_epochs", "save_every", "metrics_every", "device"):
        if getattr(args, key) is not None:
            out[key] = getattr(args, key)
    return out


def train_main(args) -> None:
    from ..data import TaskSpec
    from ..interp.metrics import EmbeddingEnergyCallback
    from ..training import resume, train

    overrides = _cli_overrides(args)
    if args.seed is not None:
        overrides["seed"] = args.seed
    cfg = with_overrides(load_experiment_config(args.root, args.experiment), overrides)
    callbacks = []
    if cfg.metrics_every > 0:
        task = TaskSpec(cfg.task, cfg.modulus, cfg.frac_train, cfg.seed, params=cfg.task_params)
        callbacks.append(EmbeddingEnergyCallback.for_task(task, every=cfg.metrics_every))

    if args.resume:
        result = resume(
            cfg, Path(args.resume), additional_epochs=cfg.num_epochs, callbacks=callbacks
        )
    else:
        run_dir = (
            args.root / args.experiment / "runs" / (args.tag or default_tag(overrides, cfg.seed))
        )
        if checkpoint_paths(run_dir):
            raise SystemExit(
                f"{run_dir} already has checkpoints; choose another --tag, or "
                "--resume one of them (a run directory holds one run)"
            )
        result = train(cfg, run_dir, callbacks=callbacks)
    print(f"run_dir={result['run_dir']}")


def sweep_main(args) -> None:
    """Train a sweep in parallel subprocesses: the experiment's SWEEP, or the
    seeds × grid given as flags."""
    jobs = _spec_jobs(args) if args.seeds is None else _flag_jobs(args)
    _run_jobs(jobs, args)


def _spec_jobs(args) -> list[tuple[str, dict]]:
    """The runs of the experiment's SWEEP that are not on disk yet."""
    from ..training.sweep import status

    given = [f for f in ("set", "grid") if getattr(args, f)]
    given += [f for f in ("tag_format", "num_epochs") if getattr(args, f) is not None]
    if given:
        flags = ", ".join("--" + f.replace("_", "-") for f in given)
        raise SystemExit(f"{flags}: the experiment's SWEEP defines the runs; edit it instead")
    base, sweep = load_experiment_sweep(args.root, args.experiment)
    cadence = _cli_overrides(args)  # only --save-every, --metrics-every, --device remain
    table = status(sweep, base, args.root / args.experiment / "runs")
    counts = table["status"].value_counts().to_dict()
    print(", ".join(f"{n} {s}" for s, n in counts.items()), f"of {len(sweep)} in the spec")
    for row in table[table["status"].isin(["unfinished", "mismatched"])].itertuples():
        print(f"  not touched: {row.tag} ({row.status}: {row.detail})")
    by_tag = {run.tag: run.overrides for run in sweep}
    missing = table.loc[table["status"] == "missing", "tag"]
    return [(tag, {**cadence, **by_tag[tag]}) for tag in missing]


def _flag_jobs(args) -> list[tuple[str, dict]]:
    """Seeds × the --grid cells, named by --tag-format (or the default)."""
    from ..training.sweep import finished

    seeds = parse_value(args.seeds)
    seeds = list(seeds) if isinstance(seeds, (range, list)) else [seeds]
    grid = parse_assignments(args.grid)
    keys = sorted(grid)
    values = [v if isinstance(v, (range, list)) else [v] for v in (grid[k] for k in keys)]
    fixed = _cli_overrides(args)
    jobs = []
    for combo in itertools.product(*values):
        cell = dict(zip(keys, combo, strict=True))
        for seed in seeds:
            tag = (
                args.tag_format.format(**fixed, **cell, seed=seed)
                if args.tag_format
                else default_tag({**fixed, **cell}, seed)
            )
            run_dir = args.root / args.experiment / "runs" / tag
            if args.skip_existing and checkpoint_paths(run_dir):
                cfg = with_overrides(
                    load_experiment_config(args.root, args.experiment), {**fixed, **cell}
                )
                state = (
                    "finished"
                    if finished(run_dir, cfg)
                    else "unfinished: resume it with `train --resume`, or remove it, then rerun"
                )
                print(f"skip {tag} ({state})")
                continue
            jobs.append((tag, {**fixed, **cell, "seed": seed}))
    return jobs


def _run_jobs(jobs: list[tuple[str, dict]], args) -> None:
    """Train each ``(tag, overrides)`` in a subprocess, ``--jobs`` at a time."""
    print(f"{len(jobs)} runs, {args.jobs} at a time")
    env = os.environ.copy()
    if args.threads_per_job:
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = str(args.threads_per_job)
    queue = list(jobs)
    running, failed, start = [], [], time.time()
    while queue or running:
        while queue and len(running) < args.jobs:
            tag, overrides = queue.pop(0)
            cmd = [
                sys.executable, "-u", "-m", "crypto_interp.cli", "train",
                "--experiment", args.experiment, "--root", str(args.root), "--tag", tag,
                "--seed", str(overrides["seed"]),
            ]  # fmt: skip
            for k, v in overrides.items():
                if k != "seed":
                    cmd += ["--set", f"{k}={v}"]
            runs_dir = args.root / args.experiment / "runs"
            runs_dir.mkdir(parents=True, exist_ok=True)
            log = open(runs_dir / f"{tag}.log", "w")
            running.append(
                (tag, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log)
            )
            print(f"  started {tag}")
        time.sleep(1.0)
        for item in list(running):
            tag, proc, log = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            result = "done" if proc.returncode == 0 else f"FAILED (rc {proc.returncode})"
            if proc.returncode:
                failed.append(tag)
            print(f"  [{time.time() - start:6.0f}s] {tag} {result}")
    if failed:
        raise SystemExit(f"{len(failed)} runs failed: {failed}")
