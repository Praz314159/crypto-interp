"""Tests for generalized measures: vernier_helix, varmod_accuracy, voronoi_bridge, lwe_recovery."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from crypto_interp import measures as M
from crypto_interp.cli import main as cli_main
from crypto_interp.data import TaskSpec
from crypto_interp.interp import Session
from crypto_interp.models import HookPoint, Transformer, TransformerConfig
from crypto_interp.runs import Run, checkpoint_paths
from crypto_interp.training import ExperimentConfig, train

# ---------- 1. vernier_helix ----------


def test_vernier_helix_recovers_exact_corkscrew_and_rns_triangle():
    ds = TaskSpec("var_add", 35, params={"min_modulus": 5, "n_samples": 100}).build()
    v = ds.structure.n_values  # 36
    cfg = TransformerConfig(d_vocab=ds.vocab_size, d_model=8, d_mlp=16, num_heads=2, d_head=4)
    model = Transformer(cfg)

    # Synthetic clean 3-D Vernier corkscrew at exact real period T = 40.0
    x = torch.arange(v, dtype=torch.float32)
    with torch.no_grad():
        model.embed.W_E.zero_()
        model.embed.W_E[0, :v] = torch.cos(2.0 * math.pi * x / 40.0)
        model.embed.W_E[1, :v] = torch.sin(2.0 * math.pi * x / 40.0)
        model.embed.W_E[2, :v] = 0.05 * x

    S = Session(model, ds, require_basis=False)
    res = M.vernier_helix(S, period_min=2.0, period_max=80.0, n_grid=781)
    assert res.n_values == 36
    assert abs(res.dominant_period - 40.0) < 0.15
    assert res.helix_r2 == pytest.approx(1.0, abs=1e-6)
    assert res.broadband_floor == pytest.approx(0.0, abs=1e-6)
    assert res.pc123_var == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(res.off_plane_norm, 0.0, atol=1e-6)

    # Synthetic pure mod-3 RNS triangle
    with torch.no_grad():
        model.embed.W_E.zero_()
        model.embed.W_E[0, :v] = torch.cos(2.0 * math.pi * x / 3.0)
        model.embed.W_E[1, :v] = torch.sin(2.0 * math.pi * x / 3.0)

    res_rns = M.vernier_helix(S)
    assert res_rns.top_rns_modulus == 3
    assert res_rns.top_rns_r2 == pytest.approx(1.0, abs=1e-6)
    assert res_rns.pc12_var == pytest.approx(1.0, abs=1e-6)


# ---------- 2. varmod_accuracy ----------


class _OracleVarMod(nn.Module):
    """Exact on seen moduli, off by +1 mod m on held-out moduli."""

    def __init__(self, vocab_size: int, holdout: set[int]) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.holdout = holdout
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, *, last_token_only: bool = False) -> torch.Tensor:
        a, b, m = x[:, 0], x[:, 1], x[:, 2]
        ans = (a + b) % m
        for hm in self.holdout:
            ans = torch.where(m == hm, (ans + 1) % m, ans)
        logits = torch.full((len(x), 1, self.vocab_size), -10.0)
        logits[torch.arange(len(x)), 0, ans] = 10.0
        return logits


def test_varmod_accuracy_oracle_separates_seen_and_holdout():
    ds = TaskSpec(
        "var_add", 11, frac_train=0.5, seed=0, params={"min_modulus": 5, "holdout_moduli": [7, 11]}
    ).build()
    S = Session(_OracleVarMod(ds.vocab_size, {7, 11}), ds, require_basis=False)
    res = M.varmod_accuracy(S)
    assert res.train_acc == pytest.approx(1.0)
    assert res.seen_test_acc == pytest.approx(1.0)
    assert res.holdout_acc == pytest.approx(0.0)
    assert res.holdout_within_1 == pytest.approx(1.0)
    assert res.holdout_within_2 == pytest.approx(1.0)
    assert res.holdout_moduli == (7, 11)
    assert res.is_holdout.tolist() == [m in {7, 11} for m in res.moduli]


# ---------- 3. voronoi_bridge ----------


class _OracleBridgeModel(nn.Module):
    """Stub exposing bridge.hook_weights with exact one-hot routing by (a*b) mod p."""

    def __init__(self, p: int, uniform: bool = False) -> None:
        super().__init__()
        self.p = p
        self.uniform = uniform
        self.dummy = nn.Parameter(torch.zeros(1))
        self.bridge = nn.Module()
        self.bridge.hook_weights = HookPoint()
        self.bridge.hook_weights.give_name("bridge.hook_weights")

    def hook_points(self):
        return [self.bridge.hook_weights]

    def remove_all_hooks(self):
        self.bridge.hook_weights.remove_hooks()

    def cache_all(self, cache: dict):
        def save(t, name):
            cache[name] = t.detach()

        self.bridge.hook_weights.add_hook(save)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq = x.shape
        if self.uniform:
            w = torch.full((bsz, seq, self.p), 1.0 / self.p)
        else:
            prod = (x[:, 0] * x[:, 1]) % self.p
            w = torch.zeros(bsz, seq, self.p)
            w[torch.arange(bsz), -1, prod] = 1.0
        self.bridge.hook_weights(w)
        return torch.zeros(bsz, seq, self.p + 1)


def test_voronoi_bridge_perfect_codebook_and_uniform():
    ds = TaskSpec("fma", 7, frac_train=0.5, seed=0).build()

    S_sharp = Session(_OracleBridgeModel(7, uniform=False), ds, require_basis=False)
    r_sharp = M.voronoi_bridge(S_sharp)
    assert r_sharp.n_slots == 7 and r_sharp.active_slots == 7
    assert r_sharp.normalized_entropy == pytest.approx(0.0, abs=1e-6)
    assert r_sharp.mean_max_weight == pytest.approx(1.0, abs=1e-6)
    assert r_sharp.product_purity == pytest.approx(1.0, abs=1e-6)
    assert r_sharp.product_nmi == pytest.approx(1.0, abs=1e-6)

    S_unif = Session(_OracleBridgeModel(7, uniform=True), ds, require_basis=False)
    r_unif = M.voronoi_bridge(S_unif)
    assert r_unif.normalized_entropy == pytest.approx(1.0, abs=1e-5)
    assert r_unif.effective_slots == pytest.approx(7.0, abs=1e-4)

    # Model without bridge raises cleanly
    plain = Transformer(TransformerConfig(d_vocab=8, d_model=8, d_mlp=16, num_heads=2, d_head=4))
    with pytest.raises(ValueError, match="bridge"):
        M.voronoi_bridge(Session(plain, ds, require_basis=False))


# ---------- 4. lwe_recovery ----------


class _OracleLWE(nn.Module):
    """Exact noiseless LWE oracle with W_E concentrated at folded secret frequency."""

    def __init__(self, q: int, secret: tuple[int, ...]) -> None:
        super().__init__()
        self.q = q
        self.register_buffer("s", torch.tensor(secret, dtype=torch.long))
        w_e = torch.zeros(4, q + 1)
        vals = torch.arange(q, dtype=torch.float32)
        k = next((min(v, q - v) for v in secret if v % q != 0), 1)
        w_e[0, :q] = torch.cos(2.0 * math.pi * k * vals / q)
        w_e[1, :q] = torch.sin(2.0 * math.pi * k * vals / q)
        self.embed = SimpleNamespace(W_E=nn.Parameter(w_e))
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor, *, last_token_only: bool = False) -> torch.Tensor:
        ans = (x[:, :-1] @ self.s) % self.q
        logits = torch.full((len(x), 1, self.q + 1), -10.0)
        logits[torch.arange(len(x)), 0, ans] = 10.0
        return logits


def test_lwe_recovery_oracle_recovers_exact_secret_under_quenched_noise():
    ds = TaskSpec(
        "lwe",
        19,
        frac_train=0.5,
        seed=0,
        params={"dim": 5, "secret": [1, 0, 18, 0, 1], "sigma": 1.0, "n_samples": 1000},
    ).build()
    model = _OracleLWE(19, ds.structure.secret)
    S = Session(model, ds, require_basis=False)
    res = M.lwe_recovery(S, n_probes=128, seed=0)

    assert res.secret_recovered is True
    assert res.recovered_secret == (1, 0, 18, 0, 1)
    assert res.soft_secret_recovered is True
    assert res.soft_recovered_secret == (1, 0, 18, 0, 1)
    assert res.coord_accuracy == pytest.approx(1.0)
    assert res.support_recall == pytest.approx(1.0)
    assert res.mean_confidence == pytest.approx(1.0)
    assert res.test_noiseless_acc == pytest.approx(1.0)
    assert res.test_within_1 == pytest.approx(1.0)
    assert res.test_acc < 0.8  # quenched noise degrades raw noisy test_acc while noiseless=1.0
    assert res.we_top_freq == 1
    assert res.we_secret_freq_share == pytest.approx(1.0, abs=1e-6)


# ---------- 5. End-to-end caching, over(), and CLI integration ----------


def test_generalized_measures_cache_over_and_cli(tmp_path, capsys):
    # Train one small checkpoint each for fma+softkv, var_add+holdout, and lwe+angular
    fma_dir = tmp_path / "exp" / "runs" / "fma_r"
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
            num_epochs=4,
            save_every=5,
            log_every=1000,
        ),
        fma_dir,
    )
    var_dir = tmp_path / "exp" / "runs" / "var_r"
    train(
        ExperimentConfig(
            task="var_add",
            modulus=11,
            task_params={"min_modulus": 5, "holdout_moduli": [7]},
            d_model=8,
            d_mlp=16,
            num_heads=2,
            d_head=4,
            num_epochs=4,
            save_every=5,
            log_every=1000,
        ),
        var_dir,
    )
    lwe_dir = tmp_path / "exp" / "runs" / "lwe_r"
    train(
        ExperimentConfig(
            task="lwe",
            modulus=13,
            task_params={"dim": 4, "hamming_weight": 2, "sigma": 0.5, "n_samples": 200},
            d_model=8,
            d_mlp=16,
            num_heads=2,
            d_head=4,
            embed_type="angular",
            batch_size=32,
            num_epochs=4,
            save_every=5,
            log_every=1000,
        ),
        lwe_dir,
    )

    # Caching round-trip (JSON + NPZ) for all 4 measures
    for run_dir, measure_fn in [
        (fma_dir, M.voronoi_bridge),
        (fma_dir, M.vernier_helix),
        (var_dir, M.varmod_accuracy),
        (var_dir, M.vernier_helix),
        (lwe_dir, M.lwe_recovery),
        (lwe_dir, M.vernier_helix),
    ]:
        ckpt = checkpoint_paths(run_dir)[-1]
        first = measure_fn.at(ckpt)
        cached = measure_fn.at(ckpt)
        assert type(first) is type(cached)
        df = measure_fn.over(Run.open(run_dir))
        assert len(df) == 1 and "epoch" in df.columns

    # Applicability predicates match task structure & architecture cleanly
    fma_run, var_run, lwe_run = Run.open(fma_dir), Run.open(var_dir), Run.open(lwe_dir)
    assert M.vernier_helix.applies(fma_run) and M.vernier_helix.applies(lwe_run)
    assert M.voronoi_bridge.applies(fma_run) and not M.voronoi_bridge.applies(lwe_run)
    assert M.varmod_accuracy.applies(var_run) and not M.varmod_accuracy.applies(fma_run)
    assert M.lwe_recovery.applies(lwe_run) and not M.lwe_recovery.applies(var_run)
    assert not M.energy_support.applies(lwe_run)

    # Cyclic-only measures still refuse non-cyclic checkpoints safely
    with pytest.raises(ValueError, match="no default basis"):
        M.energy_support.at(checkpoint_paths(lwe_dir)[-1])

    # CLI measure command works end-to-end on the new measures
    capsys.readouterr()
    cli_main(["measure", "lwe_recovery", "--run", str(lwe_dir)])
    out = capsys.readouterr().out
    assert "test_noiseless_acc" in out and "secret_recovered" in out

    # CLI figure recipes render PNGs cleanly for all new figures
    import matplotlib

    matplotlib.use("Agg")
    lwe_res = M.lwe_recovery.at(checkpoint_paths(lwe_dir)[-1])
    assert lwe_res.hamming_weight == 2
    assert lwe_res.attn_secret_mass is not None and 0.0 <= lwe_res.attn_secret_mass <= 1.0
    assert lwe_res.max_head_secret_mass is not None and lwe_res.attn_coord_profile.shape == (4,)

    for recipe, run_dir in [
        ("vernier-helix", var_dir),
        ("varmod-accuracy", var_dir),
        ("voronoi-bridge", fma_dir),
        ("lwe-recovery", lwe_dir),
        ("lwe-phase-diagram", lwe_dir),
    ]:
        png = tmp_path / f"{recipe}.png"
        cli_main(["figure", recipe, "--run", str(run_dir), "--out", str(png)])
        assert png.stat().st_size > 0, recipe


@pytest.mark.parametrize(
    "exp_name",
    [
        "009_fma_voronoi_bridge",
        "010_varmod_vernier_helix",
        "011_lwe_spectral_folding",
        "012_lwe_phase_boundary",
    ],
)
def test_new_experiment_configs_and_sweeps_are_valid(exp_name):
    import importlib.util
    from pathlib import Path

    from crypto_interp.training.sweep import with_overrides

    repo = Path(__file__).resolve().parents[1]
    path = repo / "experiments" / exp_name / "config.py"
    spec = importlib.util.spec_from_file_location(f"test_{exp_name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(mod.SWEEP) > 0
    seen_cells = set()
    for run in mod.SWEEP:
        cfg = with_overrides(mod.CONFIG, run.overrides)
        cell_key = tuple((k, v) for k, v in sorted(run.overrides.items()) if k != "seed")
        if cell_key in seen_cells:
            continue
        seen_cells.add(cell_key)
        task = TaskSpec(cfg.task, cfg.modulus, cfg.frac_train, cfg.seed, params=cfg.task_params)
        struct = task.structure()
        d_vocab = struct.n_values + 1
        model_dict = {**cfg.to_checkpoint_dict(), "d_vocab": d_vocab}
        if model_dict.get("embed_type") == "angular" and model_dict.get("embed_modulus") is None:
            model_dict["embed_modulus"] = cfg.modulus
        model = Transformer(TransformerConfig.from_dict(model_dict))
        assert sum(p.numel() for p in model.parameters()) > 0
