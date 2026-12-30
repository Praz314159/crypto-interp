"""Figures for :mod:`crypto_interp.measures.vernier`."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def helix_profile(vh, title: str = ""):
    """Three-panel diagnostic from a :class:`~crypto_interp.measures.VernierHelix` result."""
    fig, (ax_p, ax_rns, ax_res) = plt.subplots(1, 3, figsize=(16, 4.5))

    # 1. Continuous real-period spectrum
    ax_p.plot(vh.periods, vh.period_r2, color="#0f766e", lw=1.8)
    ax_p.axvline(
        vh.dominant_period,
        color="#dc2626",
        ls="--",
        lw=1.3,
        label=f"T* = {vh.dominant_period:.2f} (helix R²={vh.helix_r2:.3f})",
    )
    ax_p.set(
        xscale="log",
        xlabel="period T",
        ylabel="2-D harmonic R²(T)",
        ylim=(-0.02, 1.05),
        title="Vernier period spectrum",
    )
    ax_p.legend(fontsize=8, loc="upper right")
    ax_p.grid(True, alpha=0.3)

    # 2. Spontaneous RNS congruence R² vs random null
    xs = np.arange(len(vh.rns_moduli))
    colors = ["#d97706" if m == vh.top_rns_modulus else "#64748b" for m in vh.rns_moduli]
    ax_rns.bar(xs, vh.rns_r2, color=colors, edgecolor="black", linewidth=0.4)
    if len(vh.rns_moduli):
        null = np.array([(m - 1) / max(vh.n_values - 1, 1) for m in vh.rns_moduli])
        ax_rns.plot(xs, null, "k--", marker="o", ms=3, lw=1.0, label="random null (m−1)/(V−1)")
        ax_rns.legend(fontsize=8)
    ax_rns.set_xticks(xs)
    ax_rns.set_xticklabels([f"mod {m}" for m in vh.rns_moduli])
    ax_rns.set(
        ylabel="ANOVA R²",
        ylim=(0, 1.05),
        title=f"Spontaneous RNS (top: mod {vh.top_rns_modulus})",
    )
    ax_rns.grid(True, alpha=0.3, axis="y")

    # 3. Per-token off-helix residual norm
    toks = np.arange(vh.n_values)
    ax_res.bar(toks, vh.off_plane_norm, color="#7c3aed", alpha=0.85, edgecolor="none")
    ax_res.set(
        xlabel="token value x",
        ylabel="off-helix L2 norm",
        title=f"Off-helix residual (broadband={100 * vh.broadband_floor:.1f}%)",
    )
    ax_res.grid(True, alpha=0.3, axis="y")

    head = (
        f"{title} Vernier helix: T*={vh.dominant_period:.2f}, "
        f"helix R²={vh.helix_r2:.3f}, linear R²={vh.linear_r2:.3f}, "
        f"eff. rank={vh.effective_rank:.2f}"
    ).strip()
    fig.suptitle(head, fontsize=11)
    fig.tight_layout()
    return fig
