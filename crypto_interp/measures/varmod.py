"""Per-modulus accuracy and zero-shot held-out modulus generalization for variable-modulus tasks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..data import VariableModulusStructure
from .core import measure


@dataclass
class VarModAccuracy:
    train_acc: float
    seen_test_acc: float | None
    holdout_acc: float | None
    holdout_within_1: float | None
    holdout_within_2: float | None
    moduli: tuple[int, ...]
    holdout_moduli: tuple[int, ...]
    acc_by_modulus: np.ndarray  # (len(moduli),)
    within1_by_modulus: np.ndarray  # (len(moduli),)
    within2_by_modulus: np.ndarray  # (len(moduli),)
    is_holdout: np.ndarray  # (len(moduli),) bool


@torch.no_grad()
def _predict_all(
    model, inputs: torch.Tensor, n_answer_tokens: int, batch_size: int
) -> torch.Tensor:
    device = next(model.parameters()).device
    preds = []
    for i in range(0, len(inputs), batch_size):
        xb = inputs[i : i + batch_size].to(device)
        lg = model(xb, last_token_only=True)[:, -1, :n_answer_tokens]
        preds.append(lg.argmax(dim=-1).cpu())
    return torch.cat(preds, dim=0)


@measure(
    "varmod_accuracy",
    version=1,
    require_basis=False,
    structure_kinds=("variable_modulus",),
)
def varmod_accuracy(S, batch_size: int = 4096) -> VarModAccuracy:
    """Evaluate exact and ±1/±2 accuracy per modulus, separating seen vs. held-out moduli."""
    struct = S.ds.structure
    if not isinstance(struct, VariableModulusStructure):
        raise ValueError(
            f"varmod_accuracy requires VariableModulusStructure, got {type(struct).__name__}"
        )
    ds = S.ds
    preds = _predict_all(S.model, ds.inputs, ds.n_answer_tokens, max(int(batch_size), 1))
    labels = ds.labels.cpu()
    m_vec = ds.metadata["moduli"].cpu()
    train_mask = ds.train_mask.cpu()
    test_mask = ds.test_mask.cpu()

    exact = preds == labels
    diff = (preds - labels) % m_vec
    circ = torch.minimum(diff, m_vec - diff)
    within1 = circ <= 1
    within2 = circ <= 2

    hold_set = set(struct.holdout_moduli)
    hold_mask = torch.zeros(len(labels), dtype=torch.bool)
    for hm in hold_set:
        hold_mask |= m_vec == hm

    train_acc = float(exact[train_mask].float().mean()) if train_mask.any() else 0.0
    seen_test = test_mask & (~hold_mask)
    seen_test_acc = float(exact[seen_test].float().mean()) if seen_test.any() else None

    if hold_mask.any():
        holdout_acc: float | None = float(exact[hold_mask].float().mean())
        holdout_w1: float | None = float(within1[hold_mask].float().mean())
        holdout_w2: float | None = float(within2[hold_mask].float().mean())
    else:
        holdout_acc = holdout_w1 = holdout_w2 = None

    n_m = len(struct.moduli)
    acc_by_m = np.zeros(n_m, dtype=np.float64)
    w1_by_m = np.zeros(n_m, dtype=np.float64)
    w2_by_m = np.zeros(n_m, dtype=np.float64)
    is_hold = np.array([m in hold_set for m in struct.moduli], dtype=bool)

    for idx, m in enumerate(struct.moduli):
        sel = (m_vec == m) & test_mask
        if not sel.any():
            sel = m_vec == m
        acc_by_m[idx] = float(exact[sel].float().mean())
        w1_by_m[idx] = float(within1[sel].float().mean())
        w2_by_m[idx] = float(within2[sel].float().mean())

    return VarModAccuracy(
        train_acc=train_acc,
        seen_test_acc=seen_test_acc,
        holdout_acc=holdout_acc,
        holdout_within_1=holdout_w1,
        holdout_within_2=holdout_w2,
        moduli=struct.moduli,
        holdout_moduli=struct.holdout_moduli,
        acc_by_modulus=acc_by_m,
        within1_by_modulus=w1_by_m,
        within2_by_modulus=w2_by_m,
        is_holdout=is_hold,
    )
