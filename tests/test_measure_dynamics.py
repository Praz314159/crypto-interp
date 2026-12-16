"""Run measures: grok_status and dynamics_markers on small training runs."""

import pytest

from crypto_interp.measures import dynamics_markers, grok_status
from crypto_interp.runs import Run
from crypto_interp.training import ExperimentConfig, train


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from crypto_interp.data import TaskSpec
    from crypto_interp.interp.metrics import EmbeddingEnergyCallback

    path = tmp_path_factory.mktemp("exp") / "runs" / "r"
    cfg = ExperimentConfig(
        task="mul",
        modulus=11,
        d_model=16,
        d_mlp=32,
        num_heads=2,
        d_head=8,
        num_epochs=300,
        save_every=100,
        log_every=1000,
        lr=3e-3,
        fine_grained_until=20,
    )
    train(cfg, path, callbacks=[EmbeddingEnergyCallback.for_task(TaskSpec("mul", 11), every=10)])
    return Run.open(path)


def test_grok_status_reads_the_loss_history(run):
    g = grok_status(run)
    hist = run.load().train_losses
    assert g.status in {"grokked", "memorized-only", "no-fit"}
    assert g.final_train_loss == pytest.approx(hist[-1])
    if g.memorized_epoch is not None:
        assert hist[g.memorized_epoch] < 0.1 <= hist[g.memorized_epoch - 1]
    table = grok_status.over([run])
    assert list(table["status"]) == [g.status]


def test_dynamics_markers_read_metrics_and_fine_grained(run):
    # A high threshold keeps K a proper subset of the 5 characters at p = 11.
    d = dynamics_markers(run, threshold=0.5)
    assert d.K and len(d.epochs) == len(d.ratio) == 30
    assert d.ratio_at is not None
    assert d.bifurcation_epoch is None or d.bifurcation_epoch in set(d.epochs.tolist())
    assert d.bifurcation_epoch_fine is None or d.bifurcation_epoch_fine < 20


def test_dynamics_markers_when_K_is_everything(run):
    d = dynamics_markers(run, threshold=0.0)
    assert len(d.K) == 5 and d.bifurcation_epoch is None and d.ratio_at is None


def test_excursions_after_solving():
    from crypto_interp.measures.dynamics import excursions

    assert excursions([1.0, 0.5, 0.2], solved=1e-3, spike=1e-2) == []  # never solved
    # solved at 2; a spike 3-5 that recovers at 6; noise below `spike` is not a spike;
    # a second spike from 9 that never recovers
    losses = [1.0, 0.1, 1e-4, 0.05, 0.3, 5e-3, 1e-4, 5e-3, 1e-4, 0.2, 0.02]
    assert excursions(losses, solved=1e-3, spike=1e-2) == [(3, 6, 0.3), (9, None, 0.2)]
    # hysteresis: dipping between the thresholds does not end a spike
    assert excursions([1e-4, 0.1, 5e-3, 0.1, 1e-4], solved=1e-3, spike=1e-2) == [(1, 4, 0.1)]


def test_loss_spikes_separates_optimizer_from_generalization_spikes():
    from types import SimpleNamespace

    from crypto_interp.measures import loss_spikes

    test = [1.0, 1e-4, 0.5, 1e-4, 1e-4, 0.3, 1e-4, 0.2]  # spikes at 2, 5, and 7 (unrecovered)
    train = [1.0, 1e-5, 0.4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5]  # only the first is in train too
    history = SimpleNamespace(train_losses=train, test_losses=test)
    run = SimpleNamespace(id="synthetic", load=lambda: history)
    s = loss_spikes.fn(run)
    assert (s.solved_epoch, s.n_spikes, s.n_unrecovered, s.max_spike) == (1, 3, 1, 0.5)
    assert (s.n_train_spikes, s.n_with_train_spike) == (1, 1)
    assert list(s.spike_start) == [2, 5, 7] and list(s.spike_end) == [3, 6, -1]


def test_loss_spikes_on_a_training_run(run):
    from crypto_interp.measures import loss_spikes

    s = loss_spikes(run)
    assert s.n_spikes == len(s.spike_start) and s.n_unrecovered <= s.n_spikes
    assert list(loss_spikes.over([run])["n_spikes"]) == [s.n_spikes]
