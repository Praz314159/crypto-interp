"""Figures for a population across cyclic groups (tables from
:mod:`crypto_interp.measures.groups`), one per question:

- :func:`capacity_map`: the grokked fraction of each (group, width) cell, per
  weight decay; where each group's capacity boundary lies.
- :func:`size_arm`: the transition width against the group order, for prime
  orders (no structure, so only size varies).
- :func:`doubling`: the share of even k in K and the presence of the order-2
  character, each against chance, by group.
- :func:`helper_multipliers`: which power relations the helpers follow, by group.
- :func:`crt`: the CRT-failure rate against the random-K rate, by group.
- :func:`bridge`: multiplication mod p beside addition mod p − 1.
- :func:`spikes`: the share of solved runs that later spike, by group.

Groups are ordered by task (addition first) and then by order n, and labelled
with n and its factorisation.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..measures.groups import factor_str


def _order(df) -> list[str]:
    keys = df.drop_duplicates("group")[["group", "task", "n"]]
    keys = keys.assign(other=keys["task"] != "add").sort_values(["other", "n"])
    return list(keys["group"])


def _labels(df) -> dict[str, str]:
    out = {}
    for r in df.drop_duplicates("group").itertuples():
        f = factor_str(int(r.n))
        if r.task == "add":
            out[r.group] = f"n={r.n}" + (f" ({f})" if f != str(r.n) else " (prime)")
        else:
            out[r.group] = f"{r.task} {r.modulus} (n={r.n})"
    return out


def capacity_map(cells):
    wds = sorted(cells["weight_decay"].unique())
    groups, labels = _order(cells), _labels(cells)
    widths = sorted(cells["d_mlp"].unique())
    ncols = min(2, len(wds))
    nrows = -(-len(wds) // ncols)
    panel = (3 + 0.8 * len(widths), 1.5 + 0.45 * len(groups))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel[0] * ncols, panel[1] * nrows), squeeze=False
    )
    for ax in axes.flat[len(wds) :]:
        ax.axis("off")
    for ax, wd in zip(axes.flat, wds, strict=False):
        sub = cells[cells["weight_decay"] == wd].set_index(["group", "d_mlp"])
        frac = np.full((len(groups), len(widths)), np.nan)
        for i, g in enumerate(groups):
            for j, w in enumerate(widths):
                if (g, w) in sub.index:
                    r = sub.loc[(g, w)]
                    frac[i, j] = r["n_grokked"] / r["n_runs"]
                    mark = " C" if r["n_crt_fail"] else ""
                    ax.text(
                        j,
                        i,
                        f"{r['n_grokked']}/{r['n_runs']}{mark}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if frac[i, j] > 0.6 else "black",
                    )
        cmap = plt.get_cmap("Greens").copy()
        cmap.set_bad("#e5e7eb")  # cells with no runs
        ax.imshow(np.ma.masked_invalid(frac), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(widths)), widths)
        ax.set_yticks(range(len(groups)), [labels[g] for g in groups], fontsize=8)
        ax.set(xlabel="d_mlp", title=f"weight decay {wd:g}")
    fig.suptitle("grokked / runs per cell (C: the cell has a CRT failure)")
    fig.tight_layout()
    return fig


def size_arm(cap):
    """``cap`` from :func:`~crypto_interp.measures.groups.capacity`."""
    from ..measures.groups import prime_factors

    prime = cap[(cap["task"] == "add") & cap["n"].map(lambda n: prime_factors(int(n)) == [n])]
    fig, ax = plt.subplots(figsize=(6, 4))
    for wd, g in prime.groupby("weight_decay"):
        g = g.sort_values("n")
        ax.plot(g["n"], g["transition_width"], "o-", label=f"weight decay {wd:g}")
    ax.set(xlabel="group order n (prime)", ylabel="narrowest d_mlp that groks",
           title="capacity boundary against size alone")  # fmt: skip
    if prime.empty:
        ax.text(0.5, 0.5, "no prime-order groups", ha="center", transform=ax.transAxes)
    else:
        ax.set_xscale("log", base=2)
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def doubling(runs):
    learned = runs[runs["learned"]]
    groups, labels = _order(runs), _labels(runs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(len(groups))
    excess = [
        learned.loc[learned["group"] == g, "even_share"]
        - learned.loc[learned["group"] == g, "even_chance"]
        for g in groups
    ]
    nu2 = [int(runs.loc[runs["group"] == g, "nu2"].iloc[0]) for g in groups]
    ax1.bar(x, [e.mean() for e in excess], yerr=[e.sem() if len(e) > 1 else 0 for e in excess],
            color=plt.get_cmap("viridis")(np.array(nu2) / max(max(nu2), 1)))  # fmt: skip
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(
        x,
        [f"{labels[g]}\nν₂={v}" for g, v in zip(groups, nu2, strict=True)],
        fontsize=7,
        rotation=45,
        ha="right",
    )
    ax1.set(ylabel="share of even k in K − chance", title="even characters beyond chance")
    even = [g for g in groups if runs.loc[runs["group"] == g, "n"].iloc[0] % 2 == 0]
    xe = np.arange(len(even))
    obs = [learned.loc[learned["group"] == g, "has_order2"].mean() for g in even]
    chance = [learned.loc[learned["group"] == g, "order2_chance"].mean() for g in even]
    ax2.bar(xe - 0.2, obs, 0.4, label="observed")
    ax2.bar(xe + 0.2, chance, 0.4, label="chance", color="lightgray")
    ax2.set_xticks(xe, [labels[g] for g in even], fontsize=7, rotation=45, ha="right")
    ax2.set(ylabel="share of runs with k = n/2 in K", title="the order-2 character (even n only)")
    ax2.legend()
    fig.tight_layout()
    return fig


def helper_multipliers(runs):
    groups, labels = _order(runs), _labels(runs)
    kinds = {2: "×2", 3: "×3", 5: "×5"}
    counts = {k: [] for k in [*kinds.values(), "other j", "none ≤ 8"]}
    for g in groups:
        mults = [m for ms in runs.loc[runs["group"] == g, "helper_mult"].dropna() for m in ms]
        for j, name in kinds.items():
            counts[name].append(sum(m == j for m in mults))
        counts["other j"].append(sum(m not in kinds and m != 0 for m in mults))
        counts["none ≤ 8"].append(sum(m == 0 for m in mults))
    fig, ax = plt.subplots(figsize=(10, 4))
    x, bottom = np.arange(len(groups)), np.zeros(len(groups))
    for name, values in counts.items():
        ax.bar(x, values, bottom=bottom, label=name)
        bottom += np.array(values)
    ax.set_xticks(x, [labels[g] for g in groups], fontsize=7, rotation=45, ha="right")
    ax.set(ylabel="helpers", title="helper multipliers: χ_helper = χ_(j·primary)")
    ax.legend()
    fig.tight_layout()
    return fig


def crt(runs):
    learned = runs[runs["learned"]]
    groups, labels = _order(runs), _labels(runs)
    x = np.arange(len(groups))
    obs = [learned.loc[learned["group"] == g, "crt_fail"].mean() for g in groups]
    chance = [learned.loc[learned["group"] == g, "crt_chance"].mean() for g in groups]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - 0.2, obs, 0.4, label="observed", color="#dc2626")
    ax.bar(x + 0.2, chance, 0.4, label="random K of the same size", color="lightgray")
    ax.set_xticks(x, [labels[g] for g in groups], fontsize=7, rotation=45, ha="right")
    ax.set(ylabel="CRT failures / runs that learned a K", title="CRT failure against chance")
    ax.legend()
    fig.tight_layout()
    return fig


def bridge(runs, mul_group: str = "mul_units113", add_group: str = "add112"):
    pair = runs[runs["group"].isin([mul_group, add_group])]
    wds = sorted(pair["weight_decay"].unique())
    fig, axes = plt.subplots(1, len(wds) + 1, figsize=(5 * (len(wds) + 1), 4))
    for ax, wd in zip(axes, wds, strict=False):
        for g, style in ((add_group, "o-"), (mul_group, "s--")):
            sub = pair[(pair["group"] == g) & (pair["weight_decay"] == wd)]
            rate = sub.groupby("d_mlp")["regime"].apply(lambda r: (r == "grokked").mean())
            ax.plot(rate.index, rate.values, style, label=g)
        ax.set(
            xlabel="d_mlp",
            ylabel="grokked fraction",
            ylim=(-0.05, 1.05),
            title=f"weight decay {wd:g}",
        )
        ax.legend()
    ax = axes[-1]
    learned = pair[pair["learned"]]
    sizes = sorted(learned["size_K"].unique()) or [0]
    for offset, g in ((-0.2, add_group), (0.2, mul_group)):
        counts = learned.loc[learned["group"] == g, "size_K"].value_counts()
        ax.bar(np.array(sizes) + offset, [counts.get(s, 0) for s in sizes], 0.4, label=g)
    ax.set(xlabel="|K|", ylabel="runs that learned a K", title="size of K")
    ax.legend()
    fig.suptitle("the bridge: multiplication mod p and addition mod p − 1")
    fig.tight_layout()
    return fig


def spikes(runs):
    groups, labels = _order(runs), _labels(runs)
    x = np.arange(len(groups))
    solved = runs[runs["spiked"].notna()]
    rate = [solved.loc[solved["group"] == g, "spiked"].mean() for g in groups]
    n = [int((solved["group"] == g).sum()) for g in groups]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x, rate, color="#7c3aed")
    for xi, r, k in zip(x, rate, n, strict=True):
        ax.text(xi, (0 if np.isnan(r) else r) + 0.01, f"n={k}", ha="center", fontsize=7)
    ax.set_xticks(x, [labels[g] for g in groups], fontsize=7, rotation=45, ha="right")
    ax.set(ylabel="solved runs that later spike", title="de-grokking by group")
    fig.tight_layout()
    return fig
