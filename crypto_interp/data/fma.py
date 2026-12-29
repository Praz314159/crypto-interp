"""Fixed-field fused multiply-add: (a, b, c) -> (a * b + c) mod p over F_p.

Tokenization mirrors ``add`` and ``mul``:
  - Tokens ``0..p-1`` are elements of F_p.
  - Token ``p`` is the ``'='`` separator.
  - Input sequences have length 4: ``[a, b, c, =]``.
  - ``vocab_size = p + 1``, ``n_answer_tokens = p``.

Because multiplication wants the multiplicative character basis of (F_p*, ×)
while addition wants the additive Fourier basis of (F_p, +), this is the
minimal ring-composition primitive exhibiting basis clash.
"""

from __future__ import annotations

import torch

from .base import Dataset, assemble_sequences
from .structure import FieldStructure


def build(
    modulus: int,
    frac_train: float = 0.3,
    seed: int = 0,
    *,
    units_only: bool = False,
    n_samples: int = 0,
) -> Dataset:
    p = modulus
    struct = FieldStructure.of(p)
    start_ab = 1 if units_only else 0
    n_ab = p - start_ab
    total = n_ab * n_ab * p

    if n_samples < 0:
        raise ValueError(f"n_samples must be >= 0, got {n_samples}")

    if n_samples == 0 or n_samples >= total:
        vals_ab = torch.arange(start_ab, p, dtype=torch.long)
        vals_c = torch.arange(p, dtype=torch.long)
        aa, bb, cc = torch.meshgrid(vals_ab, vals_ab, vals_c, indexing="ij")
        a, b, c = aa.reshape(-1), bb.reshape(-1), cc.reshape(-1)
    else:
        gen = torch.Generator(device="cpu").manual_seed(seed + 1_000_003)
        if total <= 2_000_000:
            idx = torch.randperm(total, generator=gen)[:n_samples]
            c = idx % p
            rem = idx // p
            b = (rem % n_ab) + start_ab
            a = (rem // n_ab) + start_ab
        else:
            a = torch.randint(start_ab, p, (n_samples,), generator=gen, dtype=torch.long)
            b = torch.randint(start_ab, p, (n_samples,), generator=gen, dtype=torch.long)
            c = torch.randint(0, p, (n_samples,), generator=gen, dtype=torch.long)

    eq = torch.full_like(a, p)
    inputs = torch.stack([a, b, c, eq], dim=1)
    labels = (a * b + c) % p

    return assemble_sequences(
        modulus=p,
        task="fma",
        inputs=inputs,
        labels=labels,
        vocab_size=p + 1,
        n_answer_tokens=p,
        eq_token=p,
        frac_train=frac_train,
        seed=seed,
        structure=struct,
        metadata={"units_only": units_only},
    )
