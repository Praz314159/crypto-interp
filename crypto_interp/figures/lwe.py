"""Figures for :mod:`crypto_interp.measures.lwe`."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def recovery(lwe, title: str = ""):
    """Three-panel SALSA secret-recovery and W_E alignment figure from :class:`LWERecovery`."""
    fig, (ax_h, ax_c, ax_s) = plt.subplots(1, 3, figsize=(16, 4.6))

    # 1. Differential vote histogram (dim x q)
    im = ax_h.imshow(lwe.diff_hist, aspect="auto", cmap="viridis", origin="upper", vmin=0.0)
    for j, (t, r) in enumerate(zip(lwe.true_secret, lwe.recovered_secret, strict=True)):
        ax_h.scatter(
            [t],
            [j],
            facecolors="none",
            edgecolors="#ef4444",
            s=95,
            linewidths=1.8,
            label="true s_j" if j == 0 else None,
        )
        ax_h.scatter(
            [r],
            [j],
            marker="*",
            color="#fde047",
            s=60,
            label="recovered" if j == 0 else None,
        )
    ax_h.set(
        xlabel="candidate delta (mod q)", ylabel="coordinate j", title="SALSA differential votes"
    )
    ax_h.legend(fontsize=7, loc="upper right")
    plt.colorbar(im, ax=ax_h, shrink=0.85)

    # 2. Per-coordinate confidence
    coords = np.arange(lwe.dim)
    bar_c = [
        "#16a34a" if r == t else "#dc2626"
        for r, t in zip(lwe.recovered_secret, lwe.true_secret, strict=True)
    ]
    ax_c.bar(coords, lwe.coord_confidence, color=bar_c, edgecolor="black", linewidth=0.4)
    ax_c.axhline(1.0 / lwe.q, color="black", ls="--", lw=1.0, label=f"chance 1/q={1 / lwe.q:.2f}")
    ax_c.set(
        xlabel="coordinate j",
        ylabel="peak vote share",
        ylim=(0, 1.05),
        title=f"Secret coord acc={100 * lwe.coord_accuracy:.0f}% (green=match)",
    )
    ax_c.legend(fontsize=8)
    ax_c.grid(True, alpha=0.3, axis="y")

    # 3. White-box W_E spectrum over Z_q frequencies
    ks = np.arange(1, len(lwe.we_spectrum) + 1)
    secret_freqs = {min(v % lwe.q, lwe.q - (v % lwe.q)) for v in lwe.true_secret if v % lwe.q != 0}
    spec_colors = ["#d97706" if int(k) in secret_freqs else "#3b82f6" for k in ks]
    ax_s.bar(ks, lwe.we_spectrum, color=spec_colors, edgecolor="black", linewidth=0.3)
    ax_s.set(
        xlabel="Z_q frequency k",
        ylabel="W_E energy share",
        title=f"W_E spectrum (secret freq share={100 * lwe.we_secret_freq_share:.1f}%)",
    )
    ax_s.grid(True, alpha=0.3, axis="y")

    status = "RECOVERED" if lwe.secret_recovered else "NOT RECOVERED"
    head = (
        f"{title} LWE (q={lwe.q}, n={lwe.dim}, σ={lwe.sigma:g}) — {status} | "
        f"noiseless={100 * lwe.test_noiseless_acc:.1f}%, ±1={100 * lwe.test_within_1:.1f}%"
    ).strip()
    fig.suptitle(head, fontsize=11)
    fig.tight_layout()
    return fig
