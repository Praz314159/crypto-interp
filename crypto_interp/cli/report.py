"""``crypto-interp report``: the tables and figures for a population across groups.

::

    crypto-interp report --experiment 008_population_v2 --out reports/008

writes ``runs.csv``, ``cells.csv`` and ``capacity.csv``
(:mod:`crypto_interp.measures.groups`), one figure per question
(:mod:`crypto_interp.figures.groups`), and ``round2.py``: the cells whose seeds
reached different regimes, ready to add to the experiment's SWEEP.
"""

from __future__ import annotations

from .select import select


def report_main(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..figures import groups as F
    from ..measures import groups as G

    pop = select(args)
    if not len(pop):
        raise SystemExit("the selection matches no runs")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    runs = G.run_table(pop)
    cells = G.cell_table(runs)
    cap = G.capacity(cells)
    for name, table in (("runs", runs), ("cells", cells), ("capacity", cap)):
        table.to_csv(out / f"{name}.csv", index=False)

    round2 = G.round2_cells(cells)
    lines = [
        "# Cells whose seeds reached different regimes: where more seeds are most informative.",
        "# Add them to the experiment's SWEEP, e.g.",
        "#     SWEEP = GROUPS + BRIDGE + Sweep.cells(ROUND2_CELLS, seeds=40, tag=TAG)",
        "ROUND2_CELLS = [",
        *(f"    {cell!r}," for cell in round2),
        "]",
    ]
    (out / "round2.py").write_text("\n".join(lines) + "\n")

    groups = set(runs["group"])
    prime_orders = cap[
        (cap["task"] == "add") & cap["n"].map(lambda n: G.prime_factors(int(n)) == [n])
    ]
    figures = [
        ("capacity", lambda: F.capacity_map(cells)),
        ("doubling", lambda: F.doubling(runs)),
        ("helpers", lambda: F.helper_multipliers(runs)),
        ("crt", lambda: F.crt(runs)),
        ("spikes", lambda: F.spikes(runs)),
    ]
    if prime_orders["n"].nunique() > 1:
        figures.append(("size_arm", lambda: F.size_arm(cap)))
    for g in sorted(groups):  # a bridge: mul_units mod p beside add mod p − 1, when both ran
        if g.startswith("mul_units") and f"add{int(g[len('mul_units') :]) - 1}" in groups:
            add = f"add{int(g[len('mul_units') :]) - 1}"
            figures.append((f"bridge_{g}", lambda g=g, add=add: F.bridge(runs, g, add)))
    for name, draw in figures:
        fig = draw()
        fig.savefig(out / f"{name}.png", dpi=args.dpi, bbox_inches="tight")
        plt.close(fig)

    regimes = runs["regime"].value_counts()
    print(
        f"{len(runs)} runs in {len(groups)} groups: "
        + ", ".join(f"{n} {r}" for r, n in regimes.items())
    )
    print(f"{len(round2)} of {len(cells)} cells have seeds that disagree → round2.py")
    print(
        f"wrote {out}/: runs.csv cells.csv capacity.csv round2.py "
        + " ".join(f"{n}.png" for n, _ in figures)
    )
