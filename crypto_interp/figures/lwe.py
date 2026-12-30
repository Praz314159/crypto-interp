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


def phase_diagram(df, title: str = ""):
    """Four-panel ``(hamming_weight × sigma)`` LWE phase diagram from ``lwe_recovery.over(pop)``.

    Panels:
      1. Hard-argmax SALSA differential secret recovery (``k/n`` seeds).
      2. Soft circular-phasor differential secret recovery (unbiased under blur).
      3. Denoised ``<a, s> mod q`` test accuracy.
      4. Peak attention-head focus excess onto active secret coordinates
         (``max_head_secret_mass − h / dim``).
    """
    hs = sorted(df["hamming_weight"].unique())
    sigs = sorted(df["sigma"].unique())
    nh, ns = len(hs), len(sigs)

    rec_grid = np.full((nh, ns), np.nan)
    soft_grid = np.full((nh, ns), np.nan)
    acc_grid = np.full((nh, ns), np.nan)
    attn_grid = np.full((nh, ns), np.nan)
    counts = np.zeros((nh, ns), dtype=int)
    hits = np.zeros((nh, ns), dtype=int)
    soft_hits = np.zeros((nh, ns), dtype=int)

    for i, h in enumerate(hs):
        for j, s in enumerate(sigs):
            sub = df[(df["hamming_weight"] == h) & (df["sigma"] == s)]
            if sub.empty:
                continue
            counts[i, j] = len(sub)
            hits[i, j] = int(sub["secret_recovered"].astype(bool).sum())
            rec_grid[i, j] = hits[i, j] / counts[i, j]
            if "soft_secret_recovered" in sub.columns:
                soft_hits[i, j] = int(sub["soft_secret_recovered"].astype(bool).sum())
                soft_grid[i, j] = soft_hits[i, j] / counts[i, j]
            else:
                soft_hits[i, j] = hits[i, j]
                soft_grid[i, j] = rec_grid[i, j]
            acc_grid[i, j] = float(sub["test_noiseless_acc"].mean())
            if "max_head_secret_mass" in sub.columns and sub["max_head_secret_mass"].notna().any():
                chance = float(h) / float(sub["dim"].iloc[0])
                attn_grid[i, j] = float(sub["max_head_secret_mass"].mean()) - chance

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    panels = [
        (axes[0], rec_grid, "RdYlGn", 0.0, 1.0, "Hard-argmax recovery"),
        (axes[1], soft_grid, "RdYlGn", 0.0, 1.0, "Soft circular-phasor recovery"),
        (axes[2], acc_grid, "viridis", 0.0, 1.0, "Denoised <a, s> test acc"),
        (axes[3], attn_grid, "coolwarm", -0.2, 0.6, "Peak head attn excess (vs h/n)"),
    ]
    for idx, (ax, grid, cmap, vmin, vmax, sub_title) in enumerate(panels):
        im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        ax.set_xticks(np.arange(ns))
        ax.set_xticklabels([f"{s:g}" for s in sigs])
        ax.set_yticks(np.arange(nh))
        ax.set_yticklabels([str(int(h)) for h in hs])
        ax.set(xlabel="noise std σ", ylabel="secret Hamming weight h", title=sub_title)
        for i in range(nh):
            for j in range(ns):
                if counts[i, j] == 0:
                    continue
                if idx == 0:
                    txt = f"{hits[i, j]}/{counts[i, j]}"
                elif idx == 1:
                    txt = f"{soft_hits[i, j]}/{counts[i, j]}"
                elif idx == 2:
                    txt = f"{100 * acc_grid[i, j]:.0f}%"
                else:
                    val = attn_grid[i, j]
                    txt = "—" if np.isnan(val) else f"{val:+.2f}"
                mid = 0.5 * (vmin + vmax)
                if idx in (0, 1):
                    tcol = "black" if (not np.isnan(grid[i, j]) and grid[i, j] >= 0.35) else "white"
                elif idx == 2:
                    tcol = "black" if (not np.isnan(grid[i, j]) and grid[i, j] > mid) else "white"
                else:
                    tcol = "black"
                ax.text(
                    j, i, txt, ha="center", va="center", fontsize=9, fontweight="bold", color=tcol
                )
        plt.colorbar(im, ax=ax, shrink=0.85)

    q_val = int(df["q"].iloc[0]) if len(df) else 0
    n_val = int(df["dim"].iloc[0]) if len(df) else 0
    head = f"{title} LWE phase boundary (q={q_val}, dim={n_val})".strip()
    fig.suptitle(head, fontsize=11)
    fig.tight_layout()
    return fig
