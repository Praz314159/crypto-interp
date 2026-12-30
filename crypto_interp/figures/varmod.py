"""Figures for :mod:`crypto_interp.measures.varmod`."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def accuracy_by_modulus(vm, title: str = ""):
    """Per-modulus exact and ±1/±2 accuracy from a :class:`VarModAccuracy` result."""
    fig, ax = plt.subplots(figsize=(12, 4.8))
    moduli = np.asarray(vm.moduli)
    colors = ["#d97706" if h else "#0f766e" for h in vm.is_holdout]

    ax.bar(
        moduli,
        vm.acc_by_modulus,
        color=colors,
        alpha=0.85,
        edgecolor="black",
        linewidth=0.4,
        label="exact (teal=seen, amber=holdout)",
    )
    ax.plot(moduli, vm.within1_by_modulus, "o--", color="#2563eb", ms=4, lw=1.3, label="within ±1")
    ax.plot(moduli, vm.within2_by_modulus, "s:", color="#7c3aed", ms=3.5, lw=1.2, label="within ±2")

    seen_s = "—" if vm.seen_test_acc is None else f"{100 * vm.seen_test_acc:.1f}%"
    hold_s = "—" if vm.holdout_acc is None else f"{100 * vm.holdout_acc:.1f}%"
    ax.set(
        xlabel="modulus m",
        ylabel="accuracy",
        ylim=(0, 1.05),
        title=(
            f"{title} Per-modulus generalization — train={100 * vm.train_acc:.1f}%, "
            f"seen test={seen_s}, holdout={hold_s}"
        ).strip(),
    )
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig
