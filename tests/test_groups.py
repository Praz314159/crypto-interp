"""Population tables and figures across cyclic groups."""

import itertools
import math

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from crypto_interp.measures import groups as G  # noqa: E402


@pytest.mark.parametrize("n", [12, 30, 49, 64, 97])
@pytest.mark.parametrize("m", [1, 2, 3])
def test_random_k_crt_rate_matches_enumeration(n, m):
    subsets = list(itertools.combinations(range(1, n // 2 + 1), m))
    brute = sum(math.gcd(n, *K) > 1 for K in subsets) / len(subsets)
    assert G.random_k_crt_rate(n, m) == pytest.approx(brute, abs=1e-12)


def test_number_helpers():
    assert G.random_k_crt_rate(101, 4) == 0.0  # a prime-order group cannot fail
    assert math.isnan(G.random_k_crt_rate(12, 7))  # more characters than there are
    assert [G.two_adic(n) for n in (96, 105, 112, 128)] == [5, 0, 4, 7]
    assert G.factor_str(112) == "2⁴·7" and G.factor_str(101) == "101"


def _runs():
    """A synthetic population: two groups, two widths, three seeds each."""
    rows = []
    outcomes = {  # (modulus, d_mlp) -> regimes and K per seed
        (12, 8): [("intermediate", (1, 2, 3, 4, 5, 6))] * 3,
        (12, 16): [("grokked", (1, 6)), ("CRT-fail", (2, 4)), ("grokked", (5, 6))],
        (15, 8): [("grokked", (1, 2)), ("grokked", (4,)), ("grokked", (7,))],
        (15, 16): [("grokked", (1, 7))] * 3,
    }
    for (modulus, d_mlp), seeds in outcomes.items():
        for seed, (regime, K) in enumerate(seeds, 1):
            rows.append(dict(
                run=f"add{modulus}_m{d_mlp}_s{seed}", task="add", modulus=modulus, n=modulus,
                d_mlp=d_mlp, weight_decay=1.0, seed=seed, regime=regime, K=K,
                helper_mult=(2,) if regime == "grokked" else None,
                n_spikes=1 if seed == 1 else 0,
                solved_epoch=10.0 if regime == "grokked" else np.nan,
            ))  # fmt: skip
    return G.with_group_columns(pd.DataFrame(rows))


def test_group_columns_and_their_baselines():
    runs = _runs().set_index("run")
    r = runs.loc["add12_m16_s1"]  # K = (1, 6) in Z/12
    assert r.group == "add12" and r.nu2 == 2 and r.learned and r.size_K == 2
    assert r.even_share == 0.5 and r.even_chance == pytest.approx(3 / 6)
    assert r.has_order2 == 1.0 and r.order2_chance == pytest.approx(2 / 6)
    assert r.crt_chance == pytest.approx(G.random_k_crt_rate(12, 2))
    assert runs.loc["add12_m16_s2", "crt_fail"]
    assert np.isnan(runs.loc["add15_m8_s1", "has_order2"])  # odd n: no order-2 character
    assert np.isnan(runs.loc["add12_m8_s1", "even_share"])  # intermediate: no K statistics
    assert runs.loc["add12_m8_s1", "spiked"] != runs.loc["add12_m8_s1", "spiked"]  # never solved


def test_cells_capacity_and_round_two():
    cells = G.cell_table(_runs())
    c = cells.set_index(["group", "d_mlp"])
    assert (c.loc[("add12", 16), "n_grokked"], c.loc[("add12", 16), "n_crt_fail"]) == (2, 1)
    assert c.loc[("add12", 16), "mixed"] and not c.loc[("add15", 8), "mixed"]
    cap = G.capacity(cells).set_index("group")["transition_width"]
    assert cap["add12"] == 16 and cap["add15"] == 8  # 2/3 grokked is enough
    assert G.round2_cells(cells) == [
        {"task": "add", "modulus": 12, "d_mlp": 16, "weight_decay": 1.0}
    ]


def test_every_group_figure_renders():
    from crypto_interp.figures import groups as F

    runs = _runs()
    cells = G.cell_table(runs)
    bridge = pd.concat([runs, runs.assign(task="mul_units", modulus=13, group="mul_units13")])
    for fig in (
        F.capacity_map(cells),
        F.size_arm(G.capacity(cells)),
        F.doubling(runs),
        F.helper_multipliers(runs),
        F.crt(runs),
        F.bridge(bridge, "mul_units13", "add12"),
        F.spikes(runs),
    ):
        assert fig.axes
        matplotlib.pyplot.close(fig)


CONFIG = """
from crypto_interp.training import ExperimentConfig
from crypto_interp.training.sweep import Sweep

CONFIG = ExperimentConfig(task="add", modulus=12, d_model=8, d_mlp=16, num_heads=2, d_head=4,
                          num_epochs=30, save_every=10, log_every=1000, metrics_every=10)
TAG = "{task}{modulus}_m{d_mlp}_s{seed}"
SWEEP = (Sweep.grid(seeds=2, tag=TAG, task=["add"], modulus=[11, 12, 13], d_mlp=[8, 16])
         + Sweep.grid(seeds=2, tag=TAG, task=["mul_units"], modulus=[13], d_mlp=[8, 16]))
"""


def test_report_end_to_end(tmp_path, capsys):
    from crypto_interp.cli import main

    root = tmp_path / "experiments"
    (root / "001_groups").mkdir(parents=True)
    (root / "001_groups" / "config.py").write_text(CONFIG)
    main(["sweep", "--root", str(root), "--experiment", "001_groups", "--jobs", "4"])
    out = tmp_path / "report"
    main(["report", "--root", str(root), "--experiment", "001", "--out", str(out)])
    written = {p.name for p in out.iterdir()}
    assert {"runs.csv", "cells.csv", "capacity.csv", "round2.py", "capacity.png"} <= written
    assert {
        "size_arm.png",
        "bridge_mul_units13.png",
    } <= written  # primes 11, 13; mul_units13 / add12
    cells = {}
    exec((out / "round2.py").read_text(), cells)
    assert isinstance(cells["ROUND2_CELLS"], list)
    assert len(pd.read_csv(out / "runs.csv")) == 16
