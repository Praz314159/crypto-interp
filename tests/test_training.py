import torch

from crypto_interp.runs import checkpoint_paths, load_checkpoint
from crypto_interp.training import ExperimentConfig, resume, train


def _cfg(**kw):
    kw.setdefault("num_epochs", 20)
    kw.setdefault("save_every", 10)
    kw.setdefault("log_every", 1000)
    return ExperimentConfig(
        task="mul",
        modulus=7,
        d_model=8,
        d_mlp=16,
        num_heads=2,
        d_head=4,
        **kw,
    )


def test_train_writes_schema_2_and_resume_continues_exactly(tmp_path):
    run = tmp_path / "run"
    train(_cfg(), run)

    ckpts = checkpoint_paths(run)
    assert [load_checkpoint(c).epoch for c in ckpts] == [0, 10, 19]
    last = load_checkpoint(ckpts[-1])
    assert last.source_schema == 2 and len(last.train_losses) == 20

    resume(_cfg(), ckpts[-1], additional_epochs=5)
    resumed = load_checkpoint(checkpoint_paths(run)[-1])

    straight = tmp_path / "straight"
    train(_cfg(num_epochs=25), straight)
    reference = load_checkpoint(checkpoint_paths(straight)[-1])

    assert resumed.epoch == reference.epoch == 24
    assert resumed.train_losses == reference.train_losses
    for k, v in reference.model_state.items():
        assert torch.equal(resumed.model_state[k], v), k


def test_energy_callback_records_and_continues_across_resume(tmp_path):
    import pytest

    from crypto_interp.data import TaskSpec
    from crypto_interp.interp.metrics import EmbeddingEnergyCallback

    def cb():
        return EmbeddingEnergyCallback.for_task(TaskSpec("mul", 7), every=5)

    run, straight = tmp_path / "run", tmp_path / "straight"
    train(_cfg(), run, callbacks=[cb()])
    resume(_cfg(), checkpoint_paths(run)[-1], additional_epochs=5, callbacks=[cb()])
    train(_cfg(num_epochs=25), straight, callbacks=[cb()])

    resumed = torch.load(run / "metrics.pt", weights_only=False)
    reference = torch.load(straight / "metrics.pt", weights_only=False)
    assert resumed["epochs"] == reference["epochs"] == [0, 5, 10, 15, 20]
    assert (resumed["freq_energies"] == reference["freq_energies"]).all()
    assert resumed["config"]["metrics_every"] == 5

    with pytest.raises(ValueError, match="'sqrt_of_product'"):
        EmbeddingEnergyCallback.for_task(TaskSpec("sqrt_of_product", 7), every=5)


def test_no_callbacks_writes_no_metrics(tmp_path):
    train(_cfg(), tmp_path / "run")
    assert not (tmp_path / "run" / "metrics.pt").exists()


def test_minibatch_cosine_eval_every_resume_is_exact(tmp_path):
    import shutil

    kw = dict(
        num_epochs=25,
        batch_size=8,
        lr_schedule="cosine",
        lr_min_ratio=0.1,
        eval_every=5,
        save_every=10,
    )
    straight = tmp_path / "straight"
    train(_cfg(**kw), straight)
    reference = load_checkpoint(checkpoint_paths(straight)[-1])
    assert reference.rng_state is not None

    # Resume from the epoch-10 checkpoint for the remaining 14 epochs (11..24).
    resumed_dir = tmp_path / "resumed"
    resumed_dir.mkdir()
    ckpt10 = resumed_dir / "checkpoint_000010.pt"
    shutil.copy2(straight / "checkpoint_000010.pt", ckpt10)
    resume(_cfg(**kw), ckpt10, additional_epochs=14)
    resumed = load_checkpoint(checkpoint_paths(resumed_dir)[-1])

    assert resumed.epoch == reference.epoch == 24
    assert resumed.train_losses == reference.train_losses
    assert resumed.test_losses == reference.test_losses
    for k, v in reference.model_state.items():
        assert torch.equal(resumed.model_state[k], v), k


def test_cosine_lr_schedule_values():
    import pytest

    from crypto_interp.models import Transformer, TransformerConfig
    from crypto_interp.training import make_optimizer

    model = Transformer(TransformerConfig(d_vocab=8, d_model=8, d_mlp=16, num_heads=2, d_head=4))
    opt, sched = make_optimizer(
        model,
        {
            "lr": 1e-3,
            "weight_decay": 1.0,
            "warmup_steps": 4,
            "num_epochs": 14,
            "lr_schedule": "cosine",
            "lr_min_ratio": 0.1,
        },
    )
    lrs = []
    for _ in range(18):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    assert lrs[0] == pytest.approx(0.0)
    assert lrs[2] == pytest.approx(5e-4)
    assert lrs[4] == pytest.approx(1e-3)
    assert lrs[9] == pytest.approx(5.5e-4)  # midpoint of cosine decay between 1.0 and 0.1
    assert lrs[14] == pytest.approx(1e-4)
    assert lrs[17] == pytest.approx(1e-4)  # clamped past num_epochs


def test_train_with_angular_encoder_and_softmax_kv_bridge(tmp_path):
    from crypto_interp.interp import run_with_cache

    run = tmp_path / "pluggable"
    train(
        _cfg(
            num_epochs=10,
            num_layers=2,
            embed_type="angular",
            embed_harmonics=(1, 2),
            bridge_type="softmax_kv",
            bridge_after_layer=0,
            bridge_slots=8,
            fine_grained_until=3,
        ),
        run,
    )
    ckpt = load_checkpoint(checkpoint_paths(run)[-1])
    model = ckpt.build_model()
    assert model.cfg.embed_type == "angular"
    assert model.cfg.embed_modulus == 7
    assert model.cfg.embed_harmonics == [1, 2]
    assert model.cfg.bridge_type == "softmax_kv"

    fg = torch.load(run / "fine_grained.pt", weights_only=False)
    assert tuple(fg["W_E"].shape) == (3, 8, 8)

    ds = ckpt.task.build()
    _, cache = run_with_cache(model, ds.inputs[:4])
    assert cache["bridge.hook_weights"].shape == (4, 3, 8)


def test_training_data_caches_and_invalidates_on_mutation():
    from crypto_interp.data import TaskSpec
    from crypto_interp.training import TrainingData

    ds = TaskSpec("mul", 7, 0.5, 0).build()
    data = TrainingData.of(ds, "cpu")
    x1, y1 = data.train_tensors()
    x1_again, y1_again = data.train_tensors()
    assert x1 is x1_again and y1 is y1_again

    # Reassignment invalidates the cached slice.
    data.inputs = data.inputs.clone()
    x2, _ = data.train_tensors()
    assert x2 is not x1

    # In-place mutation also invalidates the cached slice.
    data.inputs.zero_()
    x3, _ = data.train_tensors()
    assert (x3 == 0).all()


def test_eval_every_skips_redundant_test_evaluations(tmp_path, monkeypatch):
    from crypto_interp.training import loop

    calls = []
    orig = loop._loss_fn

    def counting_loss(model, inputs, labels, n_answer_tokens, use_float64):
        calls.append(len(inputs))
        return orig(model, inputs, labels, n_answer_tokens, use_float64)

    monkeypatch.setattr(loop, "_loss_fn", counting_loss)
    train(_cfg(num_epochs=10, eval_every=5, save_every=10, log_every=1000), tmp_path / "fast")
    fast_calls = len(calls)

    calls.clear()
    train(_cfg(num_epochs=10, eval_every=1, save_every=10, log_every=1000), tmp_path / "every")
    every_calls = len(calls)

    # 10 train calls + 3 test calls (epochs 0, 5, 9) vs 10 train + 10 test calls.
    assert fast_calls == 13
    assert every_calls == 20
