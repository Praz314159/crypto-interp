"""Figures for :mod:`crypto_interp.measures.bridge`."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def routing(vb, title: str = ""):
    """Slot utilization and Voronoi routing summary from a :class:`VoronoiBridge` result."""
    fig, (ax_u, ax_m) = plt.subplots(
        1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [2.2, 1]}
    )

    order = np.argsort(-vb.slot_usage)
    xs = np.arange(vb.n_slots)
    ax_u.bar(
        xs,
        vb.slot_usage[order],
        color="#0f766e",
        alpha=0.85,
        label="argmax usage",
    )
    ax_u.plot(
        xs,
        vb.mean_slot_weight[order],
        color="#dc2626",
        lw=1.4,
        label="mean softmax weight",
    )
    ax_u.set(
        xlabel="slot (ranked by argmax usage)",
        ylabel="fraction of inputs",
        title=(f"Active slots: {vb.active_slots}/{vb.n_slots} (eff.={vb.effective_slots:.1f})"),
    )
    ax_u.legend(fontsize=8)
    ax_u.grid(True, alpha=0.3, axis="y")

    labels = ["active\nfrac", "1 − norm\nentropy", "mean max\nweight"]
    vals = [vb.active_fraction, 1.0 - vb.normalized_entropy, vb.mean_max_weight]
    bar_colors = ["#0f766e", "#2563eb", "#7c3aed"]
    if vb.product_purity is not None and vb.product_nmi is not None:
        labels += ["product\npurity", "product\nNMI"]
        vals += [vb.product_purity, vb.product_nmi]
        bar_colors += ["#d97706", "#dc2626"]

    ax_m.bar(np.arange(len(vals)), vals, color=bar_colors, edgecolor="black", linewidth=0.4)
    ax_m.set_xticks(np.arange(len(vals)))
    ax_m.set_xticklabels(labels, fontsize=8)
    ax_m.set(ylim=(0, 1.08), ylabel="score", title="Voronoi sharpness & translation")
    for i, v in enumerate(vals):
        ax_m.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8, fontweight="bold")
    ax_m.grid(True, alpha=0.3, axis="y")

    fig.suptitle(f"{title} Voronoi bridge diagnostics".strip(), fontsize=11)
    fig.tight_layout()
    return fig
