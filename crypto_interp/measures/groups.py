"""Population tables across cyclic groups: what a population of runs learned,
group by group, beside the chance baseline for each statistic.

- :func:`run_table`: one row per run, joining ``kernel_noise``, ``grok_status``,
  ``loss_spikes`` and (for runs that learned a K) ``helpers``, with the columns
  of :func:`with_group_columns`.
- :func:`cell_table`: one row per cell (group, width, weight decay) over its
  seeds; :func:`capacity` the narrowest width at which each group groks; and
  :func:`round2_cells` the cells whose seeds disagree, where more seeds are
  most informative.

A run *learned* a K unless its regime is ``intermediate``: those runs use
nearly every character, and statistics of K mean nothing for them. The chance
baselines are for a K of the same size drawn uniformly from the characters
1..⌊n/2⌋. For CRT failure that is :func:`random_k_crt_rate`.
"""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import combinations

import numpy as np

#: Group columns, in the order the tables group by.
GROUP_KEYS = ["group", "task", "modulus", "n"]
CELL_KEYS = [*GROUP_KEYS, "d_mlp", "weight_decay"]


def prime_factors(n: int) -> list[int]:
    out, d = [], 2
    while d * d <= n:
        if n % d == 0:
            out.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        out.append(n)
    return out


def factor_str(n: int) -> str:
    """``n`` factored, e.g. ``2⁴·7``."""
    sup = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    parts = []
    for q in prime_factors(n):
        e = 0
        while n % q == 0:
            n //= q
            e += 1
        parts.append(f"{q}{str(e).translate(sup)}" if e > 1 else str(q))
    return "·".join(parts)


def two_adic(n: int) -> int:
    """The exponent of 2 in ``n``."""
    return (n & -n).bit_length() - 1


@lru_cache(maxsize=None)
def random_k_crt_rate(n: int, m: int) -> float:
    """P(gcd(K ∪ {n}) > 1) for K a uniformly random m-subset of 1..⌊n/2⌋.

    The gcd exceeds 1 iff some prime q dividing n divides every k in K; by
    inclusion–exclusion over sets S of those primes, with d = ∏S,
    P = Σ_S (−1)^{|S|+1} C(⌊N/d⌋, m) / C(N, m), N = ⌊n/2⌋.
    """
    N = n // 2
    if m <= 0 or m > N:
        return float("nan")
    primes = prime_factors(n)
    total = 0.0
    for size in range(1, len(primes) + 1):
        for S in combinations(primes, size):
            d = math.prod(S)
            total += (-1) ** (size + 1) * math.comb(N // d, m)
    return total / math.comb(N, m)


def with_group_columns(df):
    """``df`` (with task, modulus, n, regime, K, and optionally helper_mult,
    n_spikes, solved_epoch) plus the group statistics and their chance baselines."""
    out = df.copy()
    out["group"] = out["task"] + out["modulus"].astype(str)
    out["nu2"] = out["n"].map(two_adic)
    out["learned"] = out["regime"] != "intermediate"
    out["size_K"] = out["K"].map(len)

    def per_run(row):
        n, K, N = row["n"], list(row["K"]), row["n"] // 2
        if not row["learned"] or not K:
            return [np.nan] * 5
        m = len(K)
        even = n % 2 == 0  # only an even-order group has the order-2 character k = n/2
        return [
            float(np.mean([k % 2 == 0 for k in K])),
            (N // 2) / N,
            float(n // 2 in K) if even else np.nan,
            m / N if even else np.nan,
            random_k_crt_rate(int(n), m),
        ]

    cols = ["even_share", "even_chance", "has_order2", "order2_chance", "crt_chance"]
    out[cols] = out.apply(per_run, axis=1, result_type="expand")
    out["crt_fail"] = out["regime"] == "CRT-fail"
    if "n_spikes" in out:
        out["spiked"] = (out["n_spikes"] > 0).where(out["solved_epoch"].notna())
    return out


def run_table(pop):
    """One row per run of ``pop``: config, regime, K, helpers, grok status and
    spikes, with :func:`with_group_columns`."""
    from . import grok_status, helpers, kernel_noise, loss_spikes

    df = kernel_noise.over(pop)
    status = grok_status.over(pop)[["run", "status", "memorized_epoch", "cliff_epoch"]]
    spikes = loss_spikes.over(pop)[["run", "solved_epoch", "n_spikes", "n_with_train_spike"]]
    df = df.merge(status, on="run").merge(spikes, on="run")
    learned = {r.id for r in pop} & set(df.loc[df["regime"] != "intermediate", "run"])
    if learned:
        h = helpers.over([r for r in pop if r.id in learned])
        df = df.merge(
            h[["run", "primaries", "helpers", "helper_of", "helper_mult"]], on="run", how="left"
        )
    else:
        df["helper_mult"] = None
    return with_group_columns(df)


def cell_table(runs):
    """One row per cell: outcome counts over its seeds, whether they disagree, and
    the group statistics averaged over its runs that learned a K."""
    rows = []
    for key, g in runs.groupby(CELL_KEYS, sort=True):
        learned = g[g["learned"]]
        regimes = g["regime"].value_counts()
        row = dict(zip(CELL_KEYS, key, strict=True))
        row.update(
            n_runs=len(g),
            n_grokked=int(regimes.get("grokked", 0)),
            n_noisy=int(regimes.get("algorithmic-but-noisy", 0)),
            n_crt_fail=int(regimes.get("CRT-fail", 0)),
            n_intermediate=int(regimes.get("intermediate", 0)),
            mixed=len(regimes) > 1,
            mean_size_K=learned["size_K"].mean(),
            even_share=learned["even_share"].mean(),
            even_chance=learned["even_chance"].mean(),
            order2_rate=learned["has_order2"].mean(),
            order2_chance=learned["order2_chance"].mean(),
            crt_rate=learned["crt_fail"].mean() if len(learned) else np.nan,
            crt_chance=learned["crt_chance"].mean(),
        )
        if "spiked" in g:
            row["spike_rate"] = g["spiked"].mean()
        rows.append(row)
    import pandas as pd

    return pd.DataFrame(rows)


def capacity(cells, grok_fraction: float = 2 / 3):
    """Per group and weight decay, the narrowest width at which at least
    ``grok_fraction`` of the seeds grok (NaN if none does)."""
    import pandas as pd

    rows = []
    for key, g in cells.groupby([*GROUP_KEYS, "weight_decay"], sort=True):
        ok = g[g["n_grokked"] >= grok_fraction * g["n_runs"]]
        rows.append(
            {
                **dict(zip([*GROUP_KEYS, "weight_decay"], key, strict=True)),
                "transition_width": ok["d_mlp"].min() if len(ok) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def round2_cells(cells) -> list[dict]:
    """The cells whose seeds reached different regimes, as ``Sweep.cells`` input."""
    mixed = cells[cells["mixed"]]
    return [
        {"task": r.task, "modulus": int(r.modulus), "d_mlp": int(r.d_mlp),
         "weight_decay": float(r.weight_decay)}
        for r in mixed.itertuples()
    ]  # fmt: skip
