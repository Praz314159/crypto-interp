"""Figures render from measure-shaped tables (smoke tests on synthetic data)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from crypto_interp.figures import kernel as kfig  # noqa: E402

REGIMES = ["grokked", "algorithmic-but-noisy", "CRT-fail", "intermediate"]


@pytest.fixture
def traj():
    rows = []
    for p in (113, 127):
        for seed, reg in enumerate(REGIMES):
            for epoch in range(0, 2000, 500):
                decay = 10.0 ** (-epoch / 400)
                rows.append(
                    dict(
                        run=f"e{p}/s{seed}",
                        modulus=p,
                        seed=seed,
                        epoch=epoch,
                        regime=reg,
                        L_emp=4 * decay + 1e-6,
                        L_sym=3 * decay + 1e-8,
                        L_K=3 * decay,
                        crt_floor=float(np.log(2)) if reg == "CRT-fail" else 0.0,
                        K=(2, 4) if reg == "CRT-fail" else (3, 10, 51),
                    )
                )
    return pd.DataFrame(rows)


def test_all_kernel_figures_render(traj):
    finals = traj[traj["epoch"] == traj["epoch"].max()]
    one = traj[traj["run"] == "e113/s0"]
    for fig in (
        kfig.regimes(finals),
        kfig.trajectory(one),
        kfig.trajectory_grid(traj, "t"),
        kfig.trajectory_overlay(traj),
    ):
        assert fig.axes
        matplotlib.pyplot.close(fig)


def test_error_figures_render(S):
    from crypto_interp.figures import errors as efig
    from crypto_interp.measures import errors

    e = errors(S)
    for fig in (
        efig.profile(e, S.ds.structure, "ref"),
        efig.population({"ref": e}, {"ref": "grokked"}),
    ):
        assert fig.axes
        matplotlib.pyplot.close(fig)


def test_clock_figures_render():
    from crypto_interp.figures import clock as cfig

    tokens = pd.DataFrame(
        [
            {"regime": REGIMES[i % 2], "err_a": 0.02 * (i % 3), "err_b": 0.0, "in_dev": 0.01 * i}
            for i in range(40)
        ]
    )
    fig = cfig.residual_vs_error(tokens)
    assert fig.axes
    matplotlib.pyplot.close(fig)


def test_noise_figures_render():
    from crypto_interp.figures import noise as nfig
    from crypto_interp.measures import NOISE_CLASSES

    rows = [
        {
            "seed": s,
            "regime": REGIMES[s],
            "L_emp": 1e-3 * (s + 1),
            "L_sym": 1e-4,
            "noise_at_target_var": 1e-3 * (s + 1),
            "total_power": 10.0,
            **{c: 10.0 / len(NOISE_CLASSES) for c in NOISE_CLASSES},
        }
        for s in range(4)
    ]
    fig = nfig.population(pd.DataFrame(rows))
    assert fig.axes
    matplotlib.pyplot.close(fig)


def test_character_figures_render(S):
    from crypto_interp.figures import characters as chfig
    from crypto_interp.measures import (
        char_ablation,
        energy_support,
        fourier2d,
        helpers,
        neuron_clusters,
    )

    h, nc = helpers(S), neuron_clusters(S)
    for fig in (
        chfig.ablation(char_ablation(S), energy_support(S), "ref"),
        chfig.delta_spectrum(h),
        chfig.delta(h, 10, S.ds.structure),
        chfig.cluster(nc, 10, S.ds.structure),
        chfig.fourier2d(fourier2d(S)),
    ):
        assert fig.axes
        matplotlib.pyplot.close(fig)


def test_population_and_theory_figures_render():
    from crypto_interp.figures import populations as pf
    from crypto_interp.figures import theory as tf
    from crypto_interp.measures.dynamics import DynamicsMarkers

    lat = pd.DataFrame(
        [
            {"modulus": p, "regime": r, "K": (3, 10), "helper_mult": (2,)}
            for p in (113, 127)
            for r in ("grokked", "CRT-fail")
        ]
    )
    dm = pd.DataFrame(
        [
            {"d_mlp": d, "status": s, "K": (3, 10), "cliff_epoch": 100 * d}
            for d in (16, 32)
            for s in ("grokked", "no-fit")
        ]
    )
    dyn = pd.DataFrame(
        [
            {"K_class": c, "bifurcation_epoch": 100, "cliff_epoch": 900, "ratio_at": 5.0}
            for c in ("primitive", "mixed")
        ]
    )
    marker = DynamicsMarkers(
        (3,), "primitive", 900, 100, 200, None, 5.0, np.arange(0, 1000, 100), np.linspace(1, 50, 10)
    )
    fvu = {"widths": [1, 2], "primary": [0.5, 0.2], "helper": [0.3, 0.05]}
    for fig in (
        pf.lattice(lat),
        pf.by_d_mlp(dm),
        pf.cliff_vs_bifurcation(dyn),
        pf.bifurcation_overlay({1: marker}),
        tf.helper_fvu(fvu, 10),
    ):
        assert fig.axes
        matplotlib.pyplot.close(fig)


def test_generalized_measure_figures_render():
    from crypto_interp.figures import bridge as bfig
    from crypto_interp.figures import lwe as lfig
    from crypto_interp.figures import varmod as vmfig
    from crypto_interp.figures import vernier as vfig
    from crypto_interp.measures import (
        LWERecovery,
        VarModAccuracy,
        VernierHelix,
        VoronoiBridge,
    )

    vh = VernierHelix(
        n_values=36,
        dominant_period=40.0,
        dominant_r2=0.95,
        helix_r2=0.99,
        linear_r2=0.04,
        broadband_floor=0.01,
        pc12_var=0.95,
        pc123_var=0.99,
        effective_rank=2.1,
        rns_moduli=(2, 3, 4, 5, 6, 7),
        top_rns_modulus=3,
        top_rns_r2=0.4,
        periods=np.geomspace(2.0, 72.0, 60),
        period_r2=np.linspace(0.1, 0.95, 60),
        rns_r2=np.array([0.1, 0.4, 0.2, 0.15, 0.2, 0.18]),
        off_plane_norm=np.linspace(0.01, 0.1, 36),
        pca_var_ratio=np.array([0.55, 0.40, 0.04, 0.01]),
    )
    vm = VarModAccuracy(
        train_acc=0.99,
        seen_test_acc=0.97,
        holdout_acc=0.88,
        holdout_within_1=0.96,
        holdout_within_2=0.99,
        moduli=(5, 6, 7, 8, 9, 10, 11),
        holdout_moduli=(7, 11),
        acc_by_modulus=np.array([0.98, 0.97, 0.86, 0.96, 0.97, 0.95, 0.90]),
        within1_by_modulus=np.array([1.0, 0.99, 0.95, 0.99, 0.99, 0.98, 0.97]),
        within2_by_modulus=np.ones(7),
        is_holdout=np.array([False, False, True, False, False, False, True]),
    )
    vb = VoronoiBridge(
        n_slots=16,
        active_slots=12,
        active_fraction=0.75,
        mean_entropy=0.2,
        normalized_entropy=0.07,
        mean_max_weight=0.94,
        effective_slots=11.5,
        product_purity=0.99,
        product_nmi=0.98,
        slot_usage=np.linspace(0.12, 0.0, 16),
        mean_slot_weight=np.linspace(0.11, 0.01, 16),
    )
    lwe = LWERecovery(
        q=13,
        dim=4,
        hamming_weight=2,
        sigma=0.5,
        train_acc=0.92,
        test_acc=0.74,
        test_noiseless_acc=0.99,
        test_within_1=1.0,
        test_within_2=1.0,
        secret_recovered=True,
        coord_accuracy=1.0,
        support_recall=1.0,
        mean_confidence=0.96,
        true_secret=(1, 0, 12, 0),
        recovered_secret=(1, 0, 12, 0),
        soft_secret_recovered=True,
        soft_coord_accuracy=1.0,
        soft_support_recall=1.0,
        soft_recovered_secret=(1, 0, 12, 0),
        we_top_freq=1,
        we_top_freq_share=0.82,
        we_secret_freq_share=0.82,
        attn_secret_mass=0.72,
        max_head_secret_mass=0.91,
        coord_confidence=np.array([0.95, 0.98, 0.94, 0.97]),
        diff_hist=np.full((4, 13), 1.0 / 13.0),
        we_spectrum=np.array([0.82, 0.05, 0.04, 0.03, 0.03, 0.03]),
        attn_coord_profile=np.array([0.36, 0.14, 0.36, 0.14]),
    )
    phase_df = pd.DataFrame(
        [
            {
                "q": 29,
                "dim": 7,
                "hamming_weight": h,
                "sigma": s,
                "secret_recovered": (h <= 3 and s <= 1.0),
                "test_noiseless_acc": 0.95 if (h <= 3 and s <= 1.0) else 0.05,
                "max_head_secret_mass": 0.85 if (h <= 3 and s <= 1.0) else h / 7.0,
            }
            for h in (2, 3, 4)
            for s in (0.0, 0.5, 1.0)
        ]
    )

    for fig in (
        vfig.helix_profile(vh, "demo"),
        vmfig.accuracy_by_modulus(vm, "demo"),
        bfig.routing(vb, "demo"),
        lfig.recovery(lwe, "demo"),
        lfig.phase_diagram(phase_df, "demo"),
    ):
        assert fig.axes
        matplotlib.pyplot.close(fig)
