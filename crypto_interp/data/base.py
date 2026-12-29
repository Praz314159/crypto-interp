"""Shared dataset dataclass and split logic for all modular-arithmetic tasks.

Each per-task module (e.g. data/mul.py) implements `build(modulus, frac_train, seed)`
returning a `Dataset`. The model and training loop are task-agnostic and use
the `Dataset` interface uniformly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

import torch

from .structure import AlgebraicStructure, CyclicStructure


@dataclass
class Dataset:
    modulus: int  # prime p for mul/fma; n for add; max modulus for varmod; q for lwe
    task: str
    inputs: torch.Tensor  # (N, seq_len) long
    labels: torch.Tensor  # (N,) long
    train_mask: torch.Tensor  # (N,) bool
    test_mask: torch.Tensor  # (N,) bool
    vocab_size: int
    n_answer_tokens: int  # how many indices logits[:, -1, :n_answer_tokens] covers
    eq_token: int
    structure: AlgebraicStructure | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def seq_len(self) -> int:
        return int(self.inputs.shape[1])

    @property
    def n_train(self) -> int:
        return int(self.train_mask.sum())

    @property
    def n_test(self) -> int:
        return int(self.test_mask.sum())


def assemble(
    modulus: int,
    task: str,
    pairs: list[tuple[int, int]],
    labels: list[int],
    vocab_size: int,
    n_answer_tokens: int,
    eq_token: int,
    frac_train: float,
    seed: int,
    structure: CyclicStructure | None = None,
) -> Dataset:
    """Common assembly: tokenize [a, b, =], make a random train/test split."""
    n = len(pairs)
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    train_idx = set(indices[: int(frac_train * n)])

    inputs = torch.zeros(n, 3, dtype=torch.long)
    labels_t = torch.zeros(n, dtype=torch.long)
    train_mask = torch.zeros(n, dtype=torch.bool)
    for i, ((a, b), y) in enumerate(zip(pairs, labels, strict=True)):
        inputs[i, 0] = a
        inputs[i, 1] = b
        inputs[i, 2] = eq_token
        labels_t[i] = y
        if i in train_idx:
            train_mask[i] = True
    test_mask = ~train_mask

    return Dataset(
        modulus=modulus,
        task=task,
        inputs=inputs,
        labels=labels_t,
        train_mask=train_mask,
        test_mask=test_mask,
        vocab_size=vocab_size,
        n_answer_tokens=n_answer_tokens,
        eq_token=eq_token,
        structure=structure,
    )


def assemble_sequences(
    *,
    modulus: int,
    task: str,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    n_answer_tokens: int,
    eq_token: int,
    frac_train: float,
    seed: int,
    structure: AlgebraicStructure | None = None,
    train_mask: torch.Tensor | None = None,
    metadata: dict[str, Any] | None = None,
) -> Dataset:
    """Vectorized assembly for arbitrary-length token sequences ``(N, seq_len)``.

    If ``train_mask`` is omitted, creates a deterministic ``frac_train`` random
    split using a CPU ``torch.Generator`` seeded with ``seed``.
    """
    inputs = inputs.to(dtype=torch.long).contiguous()
    labels = labels.to(dtype=torch.long).contiguous()
    n = len(inputs)
    if inputs.ndim != 2 or labels.shape != (n,):
        raise ValueError(
            f"inputs must be (N, seq_len) and labels (N,), got {tuple(inputs.shape)} and "
            f"{tuple(labels.shape)}"
        )
    if train_mask is None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        perm = torch.randperm(n, generator=gen)
        train_mask = torch.zeros(n, dtype=torch.bool)
        train_mask[perm[: int(frac_train * n)]] = True
    else:
        train_mask = train_mask.to(dtype=torch.bool).contiguous()
    return Dataset(
        modulus=modulus,
        task=task,
        inputs=inputs,
        labels=labels,
        train_mask=train_mask,
        test_mask=~train_mask,
        vocab_size=vocab_size,
        n_answer_tokens=n_answer_tokens,
        eq_token=eq_token,
        structure=structure,
        metadata={} if metadata is None else dict(metadata),
    )
