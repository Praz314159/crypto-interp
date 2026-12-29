"""Pluggable input encoders mapping discrete tokens to residual-stream vectors.

Every encoder exposes ``d_vocab``, ``d_model``, and an effective ``W_E`` tensor
of shape ``(d_model, d_vocab)`` so downstream harmonic/spectral analyses work
uniformly across opaque token tables and structured encodings (e.g., SALSA's
fixed angular embeddings).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F


@runtime_checkable
class InputEncoder(Protocol):
    d_vocab: int
    d_model: int

    def embedding_matrix(self) -> torch.Tensor: ...

    def forward(self, x: torch.Tensor) -> torch.Tensor: ...


class Embed(nn.Module):
    """Unconstrained per-token lookup table ``W_E`` of shape ``(d_model, d_vocab)``."""

    def __init__(self, d_vocab: int, d_model: int) -> None:
        super().__init__()
        self.d_vocab = d_vocab
        self.d_model = d_model
        self.W_E = nn.Parameter(torch.randn(d_model, d_vocab) / math.sqrt(d_model))

    def embedding_matrix(self) -> torch.Tensor:
        return self.W_E

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.W_E.T)


class AngularEmbed(nn.Module):
    """Fixed harmonic circle input encoding (SALSA-FRESCA style).

    Value tokens ``0 .. modulus - 1`` are encoded by fixed Fourier features
    ``[cos(2*pi*k*t/modulus), sin(2*pi*k*t/modulus)]`` for each ``k`` in
    ``harmonics``, while special tokens ``modulus .. d_vocab - 1`` receive
    dedicated indicator columns. A single learned linear projection maps the
    fixed basis into ``d_model``.
    """

    def __init__(
        self,
        d_vocab: int,
        d_model: int,
        *,
        modulus: int | None = None,
        harmonics: Sequence[int] = (1,),
    ) -> None:
        super().__init__()
        m = (d_vocab - 1) if modulus is None else modulus
        if m <= 0 or m > d_vocab:
            raise ValueError(f"modulus must be in 1..d_vocab ({d_vocab}), got {m}")
        if not harmonics or any(k <= 0 for k in harmonics):
            raise ValueError(f"harmonics must be non-empty positive ints, got {harmonics}")

        self.d_vocab = d_vocab
        self.d_model = d_model
        self.modulus = m
        self.harmonics = tuple(int(k) for k in harmonics)

        n_special = d_vocab - m
        n_feats = 2 * len(self.harmonics) + n_special
        feats = torch.zeros(d_vocab, n_feats, dtype=torch.float32)
        vals = torch.arange(m, dtype=torch.float32)
        for idx, k in enumerate(self.harmonics):
            ang = 2.0 * math.pi * k * vals / m
            feats[:m, 2 * idx] = torch.cos(ang)
            feats[:m, 2 * idx + 1] = torch.sin(ang)
        for s in range(n_special):
            feats[m + s, 2 * len(self.harmonics) + s] = 1.0

        self.register_buffer("basis", feats)
        self.W_in = nn.Linear(n_feats, d_model, bias=False)

    @property
    def W_E(self) -> torch.Tensor:
        """Effective ``(d_model, d_vocab)`` embedding matrix implied by ``W_in @ basis.T``."""
        return self.W_in(self.basis).T

    def embedding_matrix(self) -> torch.Tensor:
        return self.W_E

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W_in(F.embedding(x, self.basis))


ENCODERS: dict[str, type[nn.Module]] = {
    "token": Embed,
    "angular": AngularEmbed,
}


def available_encoders() -> list[str]:
    return sorted(ENCODERS)


def build_encoder(
    embed_type: str,
    d_vocab: int,
    d_model: int,
    *,
    modulus: int | None = None,
    harmonics: tuple[int, ...] = (1,),
) -> nn.Module:
    if embed_type == "token":
        return Embed(d_vocab, d_model)
    if embed_type == "angular":
        return AngularEmbed(d_vocab, d_model, modulus=modulus, harmonics=harmonics)
    raise ValueError(f"Unknown embed_type {embed_type!r}; expected one of {available_encoders()}")
