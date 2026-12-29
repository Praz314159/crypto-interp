"""Tests for generalized algebraic/cryptographic tasks: FMA, variable-modulus, and LWE."""

from __future__ import annotations

import json
import shutil
import time

import pytest
import torch

from crypto_interp.data import (
    FIELD_TASKS,
    GROUP_TASKS,
    LWE_TASKS,
    VARIABLE_MODULUS_TASKS,
    FieldStructure,
    ModuleStructure,
    TaskSpec,
    VariableModulusStructure,
    available_tasks,
)
from crypto_interp.interp import Session, load_run
from crypto_interp.runs import Run, checkpoint_paths, load_checkpoint, read_manifest
from crypto_interp.training import ExperimentConfig, resume, train


def test_available_tasks_and_families():
    tasks = set(available_tasks())
    assert {"add", "mul", "mul_units", "sqrt_of_product", "fma", "var_add", "var_mul", "lwe"} <= (
        tasks
    )
    assert GROUP_TASKS == {"add", "mul", "mul_units"}
    assert FIELD_TASKS == {"fma"}
    assert VARIABLE_MODULUS_TASKS == {"var_add", "var_mul"}
    assert LWE_TASKS == {"lwe"}


def test_task_spec_params_canonical_hashable_and_json_roundtrip():
    plain = TaskSpec("mul", 7, 0.3, 1)
    assert plain.to_dict() == {"task": "mul", "modulus": 7, "frac_train": 0.3, "seed": 1}
    assert "params" not in plain.to_dict()

    s1 = TaskSpec("var_add", 15, 0.5, 2, params={"holdout_moduli": [7, 11], "min_modulus": 5})
    s2 = TaskSpec("var_add", 15, 0.5, 2, params={"min_modulus": 5, "holdout_moduli": (7, 11)})
    assert s1 == s2
    assert {s1: "ok"}[s2] == "ok"

    round_trip = TaskSpec.from_dict(json.loads(json.dumps(s1.to_dict())))
    assert round_trip == s1
    assert round_trip.params_dict == {"holdout_moduli": [7, 11], "min_modulus": 5}


def test_fma_exhaustive_units_only_and_sampled():
    spec = TaskSpec("fma", 7, frac_train=0.4, seed=3)
    ds = spec.build()
    assert ds.seq_len == 4 and ds.vocab_size == 8 and ds.n_answer_tokens == 7 and ds.eq_token == 7
    assert len(ds.inputs) == 7**3
    assert ds.structure == FieldStructure.of(7) == spec.structure()
    a, b, c, eq = ds.inputs.T
    assert (eq == 7).all()
    assert torch.equal(ds.labels, (a * b + c) % 7)

    # Determinism
    ds2 = spec.build()
    assert torch.equal(ds.inputs, ds2.inputs) and torch.equal(ds.train_mask, ds2.train_mask)

    # Units-only restricts a, b to F_p* while c ranges over F_p.
    ds_u = TaskSpec("fma", 7, frac_train=0.5, seed=0, params={"units_only": True}).build()
    assert len(ds_u.inputs) == 6 * 6 * 7
    assert ds_u.inputs[:, 0].min() == 1 and ds_u.inputs[:, 1].min() == 1
    assert ds_u.inputs[:, 2].min() == 0

    # Sampled subset
    ds_s = TaskSpec("fma", 11, frac_train=0.5, seed=1, params={"n_samples": 120}).build()
    assert len(ds_s.inputs) == 120
    assert len({tuple(r) for r in ds_s.inputs.tolist()}) == 120  # unique triples

    with pytest.raises(ValueError, match="prime"):
        TaskSpec("fma", 9).build()


@pytest.mark.parametrize(("task", "op"), [("var_add", "+"), ("var_mul", "×")])
def test_varmod_exhaustive_holdout_and_sampling(task, op):
    spec = TaskSpec(
        task,
        11,
        frac_train=0.5,
        seed=2,
        params={"min_modulus": 5, "holdout_moduli": [7, 11]},
    )
    ds = spec.build()
    expected_n = sum(m * m for m in range(5, 12))
    assert len(ds.inputs) == expected_n
    assert ds.seq_len == 4 and ds.vocab_size == 13 and ds.n_answer_tokens == 11
    assert ds.eq_token == 12
    assert isinstance(ds.structure, VariableModulusStructure)
    assert ds.structure == spec.structure()
    assert ds.structure.op == op and ds.structure.holdout_moduli == (7, 11)

    a, b, m, eq = ds.inputs.T
    assert (eq == 12).all()
    assert (a >= 0).all() and (a < m).all() and (b >= 0).all() and (b < m).all()
    expected_y = ((a + b) % m) if op == "+" else ((a * b) % m)
    assert torch.equal(ds.labels, expected_y)
    assert torch.equal(ds.metadata["moduli"], m)

    # Zero-shot holdout invariant: zero leakage into train_mask.
    for hm in (7, 11):
        hm_mask = m == hm
        assert hm_mask.any()
        assert not ds.train_mask[hm_mask].any()
        assert ds.test_mask[hm_mask].all()
    for tm in (5, 6, 8, 9, 10):
        tm_mask = m == tm
        assert ds.train_mask[tm_mask].any() and ds.test_mask[tm_mask].any()

    # Sampled mode
    ds_s = TaskSpec(
        task, 25, frac_train=0.5, seed=1, params={"min_modulus": 5, "n_samples": 210}
    ).build()
    assert len(ds_s.inputs) == 21 * 10
    a_s, b_s, m_s, _ = ds_s.inputs.T
    assert torch.equal(ds_s.labels, ((a_s + b_s) % m_s) if op == "+" else ((a_s * b_s) % m_s))


def test_varmod_validation():
    with pytest.raises(ValueError, match="min_modulus"):
        TaskSpec("var_add", 10, params={"min_modulus": 12}).build()
    with pytest.raises(ValueError, match="holdout_moduli"):
        TaskSpec("var_add", 10, params={"min_modulus": 5, "holdout_moduli": [3]}).build()
    with pytest.raises(ValueError, match="every modulus"):
        TaskSpec("var_add", 6, params={"min_modulus": 5, "holdout_moduli": [5, 6]}).build()


@pytest.mark.parametrize("secret_type", ["ternary", "binary", "uniform"])
def test_lwe_secret_types_and_noiseless_labels(secret_type):
    spec = TaskSpec(
        "lwe",
        17,
        frac_train=0.5,
        seed=4,
        params={
            "dim": 6,
            "hamming_weight": 3,
            "secret_type": secret_type,
            "sigma": 0.0,
            "n_samples": 500,
        },
    )
    ds = spec.build()
    assert isinstance(ds.structure, ModuleStructure)
    assert ds.structure == spec.structure()
    assert ds.seq_len == 7 and ds.vocab_size == 18 and ds.n_answer_tokens == 17
    assert ds.structure.hamming_weight == 3 and ds.structure.noise_mode == "none"

    nz = [v for v in ds.structure.secret if v != 0]
    if secret_type == "binary":
        assert set(nz) == {1}
    elif secret_type == "ternary":
        assert set(nz) <= {1, 16}
    else:
        assert all(1 <= v < 17 for v in nz)

    a = ds.inputs[:, :-1]
    s = ds.metadata["secret"]
    assert (ds.inputs[:, -1] == 17).all()
    assert torch.equal(ds.metadata["noiseless_labels"], (a @ s) % 17)
    assert torch.equal(ds.labels, ds.metadata["noiseless_labels"])
    assert (ds.metadata["errors"] == 0).all()


def test_lwe_quenched_noise_and_explicit_secret():
    spec = TaskSpec(
        "lwe",
        29,
        frac_train=0.5,
        seed=7,
        params={"dim": 4, "secret": [1, 0, -1, 2], "sigma": 1.0, "n_samples": 4000},
    )
    ds = spec.build()
    assert ds.structure.secret == (1, 0, 28, 2)
    assert ds.structure.noise_mode == "quenched" and ds.structure.sigma == 1.0
    noiseless = ds.metadata["noiseless_labels"]
    errors = ds.metadata["errors"]
    assert torch.equal(ds.labels, (noiseless + errors) % 29)
    assert errors.abs().sum() > 0
    err_std = float(errors.float().std())
    assert 0.8 < err_std < 1.2

    # noise_mode="none" suppresses noise even if sigma > 0
    ds_clean = TaskSpec(
        "lwe",
        29,
        frac_train=0.5,
        seed=7,
        params={
            "dim": 4,
            "secret": [1, 0, -1, 2],
            "sigma": 1.0,
            "noise_mode": "none",
            "n_samples": 100,
        },
    ).build()
    assert (ds_clean.metadata["errors"] == 0).all()
    assert ds_clean.structure.sigma == 0.0


def test_end_to_end_train_resume_and_reload_for_new_tasks(tmp_path):
    # 1. FMA with SoftmaxKV bridge: n_ctx auto-sized from 3 -> 4
    fma_dir = tmp_path / "exp_fma" / "runs" / "r1"
    train(
        ExperimentConfig(
            task="fma",
            modulus=7,
            d_model=8,
            d_mlp=16,
            num_heads=2,
            d_head=4,
            num_layers=2,
            bridge_type="softmax_kv",
            bridge_after_layer=0,
            bridge_slots=8,
            num_epochs=6,
            save_every=5,
            log_every=1000,
        ),
        fma_dir,
    )
    model, ds, ckpt = load_run(checkpoint_paths(fma_dir)[-1])
    assert model.cfg.n_ctx == 4 and ds.seq_len == 4
    assert isinstance(ds.structure, FieldStructure)
    with pytest.raises(ValueError, match="no default basis"):
        Session(model, ds)
    basis, ci = ds.structure.additive_basis()
    sess = Session(model, ds, basis=basis, ci=ci)
    tr, te, acc = sess.evaluate()
    assert tr > 0 and te > 0 and 0.0 <= acc <= 1.0

    # 2. Variable-modulus with holdout_moduli: manifest & Run.open preserve params
    var_dir = tmp_path / "exp_var" / "runs" / "r1"
    train(
        ExperimentConfig(
            task="var_add",
            modulus=11,
            task_params={"min_modulus": 5, "holdout_moduli": [7, 11]},
            d_model=8,
            d_mlp=16,
            num_heads=2,
            d_head=4,
            num_epochs=6,
            save_every=5,
            log_every=1000,
        ),
        var_dir,
    )
    run = Run.open(var_dir)
    assert run.task.params_dict == {"holdout_moduli": [7, 11], "min_modulus": 5}
    assert read_manifest(var_dir)["task"]["params"] == {"holdout_moduli": [7, 11], "min_modulus": 5}
    _, var_ds, _ = load_run(run.latest())
    assert var_ds.structure.holdout_moduli == (7, 11)

    # 3. LWE with AngularEmbed + minibatch + cosine + eval_every: bit-exact resume
    lwe_cfg = ExperimentConfig(
        task="lwe",
        modulus=13,
        frac_train=0.5,
        seed=1,
        task_params={"dim": 5, "hamming_weight": 2, "sigma": 0.5, "n_samples": 300},
        d_model=8,
        d_mlp=16,
        num_heads=2,
        d_head=4,
        num_layers=2,
        embed_type="angular",
        batch_size=32,
        lr_schedule="cosine",
        eval_every=5,
        num_epochs=25,
        save_every=10,
        log_every=1000,
    )
    straight = tmp_path / "lwe_straight"
    train(lwe_cfg, straight)
    ref = load_checkpoint(checkpoint_paths(straight)[-1])
    assert ref.model_config.n_ctx == 6

    resumed_dir = tmp_path / "lwe_resumed"
    resumed_dir.mkdir()
    ckpt10 = resumed_dir / "checkpoint_000010.pt"
    shutil.copy2(straight / "checkpoint_000010.pt", ckpt10)
    resume(lwe_cfg, ckpt10, additional_epochs=14)
    res = load_checkpoint(checkpoint_paths(resumed_dir)[-1])

    assert res.epoch == ref.epoch == 24
    assert res.train_losses == ref.train_losses
    assert res.test_losses == ref.test_losses
    for k, v in ref.model_state.items():
        assert torch.equal(res.model_state[k], v), k


def test_new_task_build_performance_guardrail():
    t0 = time.perf_counter()
    ds_fma = TaskSpec("fma", 23).build()
    ds_var = TaskSpec("var_add", 35, params={"min_modulus": 5}).build()
    ds_lwe = TaskSpec(
        "lwe", 29, params={"dim": 7, "hamming_weight": 3, "sigma": 0.5, "n_samples": 20_000}
    ).build()
    elapsed = time.perf_counter() - t0
    assert len(ds_fma.inputs) == 23**3
    assert len(ds_var.inputs) == sum(m * m for m in range(5, 36))
    assert len(ds_lwe.inputs) == 20_000
    assert elapsed < 2.0, f"Vectorized dataset builds took {elapsed:.2f}s (expected < 2.0s)"
