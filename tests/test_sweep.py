"""Sweep specs: declaring a population, training it, and checking it."""

import json
import shutil

import pytest

from crypto_interp.cli import main
from crypto_interp.runs import checkpoint_paths
from crypto_interp.training import ExperimentConfig
from crypto_interp.training.sweep import Sweep, status

TAG = "m{d_mlp}_wd{weight_decay:g}_s{seed}"


def test_grid_names_every_run_and_carries_the_seed():
    sweep = Sweep.grid(seeds=2, tag=TAG, d_mlp=[8, 16], weight_decay=[1.0, 2.0])
    runs = list(sweep)
    assert len(sweep) == len(runs) == 8
    assert runs[0].tag == "m8_wd1_s1" and runs[0].overrides == {
        "d_mlp": 8,
        "weight_decay": 1.0,
        "seed": 1,
    }
    assert sweep.cell_keys == ["d_mlp", "weight_decay"]


def test_a_union_extends_seeds_instead_of_repeating_them():
    round1 = Sweep.grid(seeds=3, tag=TAG, d_mlp=[8, 16], weight_decay=[1.0])
    round2 = Sweep.cells([{"d_mlp": 8, "weight_decay": 1.0}], seeds=5, tag=TAG)
    both = round1 + round2
    assert len(both) == 6 + 2  # seeds 4 and 5 of the m8 cell are new
    assert {r.tag for r in both} >= {"m8_wd1_s5", "m16_wd1_s3"}


def test_specs_that_cannot_name_their_runs_are_refused():
    with pytest.raises(ValueError, match="names two different runs"):
        Sweep.grid(seeds=2, tag="m{d_mlp}_s{seed}", d_mlp=[8], weight_decay=[1.0, 2.0])
    with pytest.raises(ValueError, match="seeds="):
        Sweep.cells([{"d_mlp": 8, "seed": 3}], seeds=1, tag=TAG)
    with pytest.raises(ValueError, match="different tags"):
        Sweep.grid(seeds=1, tag=TAG, d_mlp=[8], weight_decay=[1.0]) + Sweep.grid(
            seeds=1, tag="other_{d_mlp}_{weight_decay}_{seed}", d_mlp=[8], weight_decay=[1.0]
        )


CONFIG = """
from crypto_interp.training import ExperimentConfig
from crypto_interp.training.sweep import Sweep

CONFIG = ExperimentConfig(task="mul", modulus=7, d_model=8, d_mlp=16, num_heads=2, d_head=4,
                          num_epochs=12, save_every=5, log_every=1000)
SWEEP = Sweep.grid(seeds=2, tag="m{d_mlp}_wd{weight_decay:g}_s{seed}",
                   d_mlp=[8, 16], weight_decay=[1.0])
"""


@pytest.fixture
def experiment(tmp_path):
    (tmp_path / "001_toy").mkdir()
    (tmp_path / "001_toy" / "config.py").write_text(CONFIG)
    return tmp_path


def _status(root):
    import importlib.util

    spec = importlib.util.spec_from_file_location("cfg", root / "001_toy" / "config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = status(module.SWEEP, module.CONFIG, root / "001_toy" / "runs")
    return dict(zip(table["tag"], table["status"], strict=True)), table


def test_the_spec_trains_and_status_finds_every_kind_of_problem(experiment, capsys):
    root = experiment
    runs = root / "001_toy" / "runs"
    main(["sweep", "--root", str(root), "--experiment", "001_toy", "--jobs", "4"])
    states, _ = _status(root)
    assert set(states.values()) == {"finished"} and len(states) == 4

    shutil.rmtree(runs / "m8_wd1_s1")  # missing
    checkpoint_paths(runs / "m8_wd1_s2")[-1].unlink()  # unfinished
    shutil.copytree(runs / "m16_wd1_s1", runs / "stray")  # unexpected
    manifest = runs / "m16_wd1_s2" / "manifest.json"
    m = json.loads(manifest.read_text())
    m["train_config"]["weight_decay"] = 2.0  # mismatched
    manifest.write_text(json.dumps(m))

    states, table = _status(root)
    assert states == {
        "m8_wd1_s1": "missing",
        "m8_wd1_s2": "unfinished",
        "m16_wd1_s1": "finished",
        "m16_wd1_s2": "mismatched",
        "stray": "unexpected",
    }
    assert "weight_decay" in table.set_index("tag").loc["m16_wd1_s2", "detail"]

    capsys.readouterr()
    main(["runs", "status", "--root", str(root), "--experiment", "001_toy"])
    report = capsys.readouterr().out
    assert "1 finished, 1 unfinished, 1 missing, 1 mismatched, 1 unexpected" in report

    # Rerunning the spec trains only the missing run and leaves the rest alone.
    main(["sweep", "--root", str(root), "--experiment", "001_toy", "--jobs", "4"])
    out = capsys.readouterr().out
    assert "1 runs, 4 at a time" in out and "started m8_wd1_s1" in out
    assert "not touched: m8_wd1_s2 (unfinished" in out
    assert _status(root)[0]["m8_wd1_s1"] == "finished"


def test_the_spec_is_the_only_definition_of_its_runs(experiment):
    with pytest.raises(SystemExit, match="--grid: the experiment's SWEEP defines the runs"):
        main(["sweep", "--root", str(experiment), "--experiment", "001_toy", "--grid", "d_mlp=4"])


def test_an_experiment_without_a_spec_needs_seeds(tmp_path):
    (tmp_path / "002_plain").mkdir()
    cfg = ExperimentConfig(task="mul", modulus=7)
    (tmp_path / "002_plain" / "config.py").write_text(
        "from crypto_interp.training import ExperimentConfig\n"
        f"CONFIG = ExperimentConfig(task={cfg.task!r}, modulus={cfg.modulus})\n"
    )
    with pytest.raises(SystemExit, match="declares no SWEEP"):
        main(["sweep", "--root", str(tmp_path), "--experiment", "002_plain"])


def test_legacy_manifest_missing_new_default_fields_still_matches(experiment):
    root = experiment
    runs = root / "001_toy" / "runs"
    main(["sweep", "--root", str(root), "--experiment", "001_toy", "--jobs", "2"])

    manifest = runs / "m8_wd1_s1" / "manifest.json"
    m = json.loads(manifest.read_text())
    for key in ("embed_type", "bridge_type", "batch_size", "lr_schedule", "eval_every"):
        m["train_config"].pop(key, None)
    manifest.write_text(json.dumps(m))

    states, _ = _status(root)
    assert states["m8_wd1_s1"] == "finished"


def test_task_params_double_underscore_overrides_and_sweep():
    from crypto_interp.training.sweep import with_overrides

    base = ExperimentConfig(
        task="lwe",
        modulus=29,
        task_params={"dim": 7, "hamming_weight": 2, "sigma": 0.0},
    )
    sw = Sweep.grid(
        seeds=2,
        tag="h{task_params__hamming_weight}_sig{task_params__sigma:g}_s{seed}",
        task_params__hamming_weight=[2, 3],
        task_params__sigma=[0.0, 0.5],
    )
    assert len(sw) == 8
    runs = list(sw)
    assert runs[0].tag == "h2_sig0_s1"
    updated = with_overrides(base, {"task_params__hamming_weight": 4, "task_params__sigma": 1.5})
    assert updated.task_params == {"dim": 7, "hamming_weight": 4, "sigma": 1.5}
    assert base.task_params["hamming_weight"] == 2  # original config untouched
