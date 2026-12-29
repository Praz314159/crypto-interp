"""Variable-modulus arithmetic: ``(a, b, m) -> (a + b) mod m`` and ``(a * b) mod m``.

The modulus ``m`` is passed directly in the input sequence so a single model
must generalize arithmetic across multiple moduli rather than specializing to
one fixed group:

  - Tokens ``0..M`` (``M = modulus``, the maximum modulus) represent both
    residues ``a, b in 0..m-1`` and the modulus token ``m``.
  - Token ``M + 1`` is the ``'='`` separator.
  - Input sequences have length 4: ``[a, b, m, =]``.
  - ``vocab_size = M + 2``, ``n_answer_tokens = M``.

Passing ``holdout_moduli`` holds those moduli completely out of ``train_mask``
for zero-shot generalization testing (e.g., held-out primes or composites).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .base import Dataset, assemble_sequences
from .structure import VariableModulusStructure


def _resolve_moduli(
    max_modulus: int,
    *,
    min_modulus: int = 5,
    moduli: Sequence[int] | None = None,
    holdout_moduli: Sequence[int] = (),
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if max_modulus < 2:
        raise ValueError(f"modulus (max_modulus) must be >= 2, got {max_modulus}")
    if moduli is None:
        if not (2 <= min_modulus <= max_modulus):
            raise ValueError(f"min_modulus must be in 2..{max_modulus}, got {min_modulus}")
        all_moduli = tuple(range(min_modulus, max_modulus + 1))
    else:
        all_moduli = tuple(sorted({int(m) for m in moduli}))
        if not all_moduli or min(all_moduli) < 2 or max(all_moduli) > max_modulus:
            raise ValueError(f"moduli must be non-empty ints in 2..{max_modulus}, got {all_moduli}")
    holdout = tuple(sorted({int(m) for m in holdout_moduli}))
    bad = set(holdout) - set(all_moduli)
    if bad:
        raise ValueError(f"holdout_moduli {sorted(bad)} not in moduli {all_moduli}")
    if len(holdout) == len(all_moduli):
        raise ValueError("holdout_moduli cannot hold out every modulus")
    return all_moduli, holdout


def make_structure(
    op: str,
    modulus: int,
    *,
    min_modulus: int = 5,
    moduli: Sequence[int] | None = None,
    holdout_moduli: Sequence[int] = (),
    frac_train: float = 0.3,
    **_ignored,
) -> VariableModulusStructure:
    all_moduli, holdout = _resolve_moduli(
        modulus, min_modulus=min_modulus, moduli=moduli, holdout_moduli=holdout_moduli
    )
    hold_set = set(holdout)
    train_moduli = tuple(m for m in all_moduli if m not in hold_set)
    test_moduli = all_moduli if frac_train < 1.0 else holdout
    return VariableModulusStructure(
        moduli=all_moduli,
        train_moduli=train_moduli,
        test_moduli=test_moduli,
        max_modulus=modulus,
        op=op,
    )


def _build(
    op: str,
    task: str,
    modulus: int,
    frac_train: float = 0.3,
    seed: int = 0,
    *,
    min_modulus: int = 5,
    moduli: Sequence[int] | None = None,
    holdout_moduli: Sequence[int] = (),
    n_samples: int = 0,
) -> Dataset:
    if n_samples < 0:
        raise ValueError(f"n_samples must be >= 0, got {n_samples}")
    struct = make_structure(
        op,
        modulus,
        min_modulus=min_modulus,
        moduli=moduli,
        holdout_moduli=holdout_moduli,
        frac_train=frac_train,
    )
    eq_token = modulus + 1
    gen = torch.Generator(device="cpu").manual_seed(seed + 1_000_003)

    a_parts: list[torch.Tensor] = []
    b_parts: list[torch.Tensor] = []
    m_parts: list[torch.Tensor] = []
    per_m = max(1, n_samples // len(struct.moduli)) if n_samples > 0 else 0

    for m in struct.moduli:
        total_m = m * m
        if per_m == 0 or per_m >= total_m:
            vals = torch.arange(m, dtype=torch.long)
            aa, bb = torch.meshgrid(vals, vals, indexing="ij")
            a_m, b_m = aa.reshape(-1), bb.reshape(-1)
        else:
            idx = torch.randperm(total_m, generator=gen)[:per_m]
            a_m, b_m = idx // m, idx % m
        a_parts.append(a_m)
        b_parts.append(b_m)
        m_parts.append(torch.full_like(a_m, m))

    a = torch.cat(a_parts)
    b = torch.cat(b_parts)
    m_vec = torch.cat(m_parts)
    eq = torch.full_like(a, eq_token)
    inputs = torch.stack([a, b, m_vec, eq], dim=1)
    labels = ((a + b) % m_vec) if op == "+" else ((a * b) % m_vec)

    hold_set = set(struct.holdout_moduli)
    if hold_set:
        eligible = torch.ones(len(inputs), dtype=torch.bool)
        for hm in hold_set:
            eligible &= m_vec != hm
        elig_idx = torch.nonzero(eligible, as_tuple=False).squeeze(1)
        split_gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(len(elig_idx), generator=split_gen)
        n_train = int(frac_train * len(elig_idx))
        train_mask = torch.zeros(len(inputs), dtype=torch.bool)
        train_mask[elig_idx[perm[:n_train]]] = True
    else:
        train_mask = None

    return assemble_sequences(
        modulus=modulus,
        task=task,
        inputs=inputs,
        labels=labels,
        vocab_size=modulus + 2,
        n_answer_tokens=modulus,
        eq_token=eq_token,
        frac_train=frac_train,
        seed=seed,
        structure=struct,
        train_mask=train_mask,
        metadata={"moduli": m_vec},
    )


def build_add(
    modulus: int,
    frac_train: float = 0.3,
    seed: int = 0,
    *,
    min_modulus: int = 5,
    moduli: Sequence[int] | None = None,
    holdout_moduli: Sequence[int] = (),
    n_samples: int = 0,
) -> Dataset:
    return _build(
        "+",
        "var_add",
        modulus,
        frac_train=frac_train,
        seed=seed,
        min_modulus=min_modulus,
        moduli=moduli,
        holdout_moduli=holdout_moduli,
        n_samples=n_samples,
    )


def build_mul(
    modulus: int,
    frac_train: float = 0.3,
    seed: int = 0,
    *,
    min_modulus: int = 5,
    moduli: Sequence[int] | None = None,
    holdout_moduli: Sequence[int] = (),
    n_samples: int = 0,
) -> Dataset:
    return _build(
        "×",
        "var_mul",
        modulus,
        frac_train=frac_train,
        seed=seed,
        min_modulus=min_modulus,
        moduli=moduli,
        holdout_moduli=holdout_moduli,
        n_samples=n_samples,
    )
