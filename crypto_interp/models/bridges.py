"""Pluggable residual-stream bridge layers for translating between incompatible bases.

Bridges sit between transformer blocks and expose named :class:`HookPoint`s so
routing weights and translated activations are captured automatically by
``run_with_cache``.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hooks import HookPoint


@runtime_checkable
class Bridge(Protocol):
    d_model: int

    def forward(self, x: torch.Tensor) -> torch.Tensor: ...


class SoftmaxKVBridge(nn.Module):
    """Differentiable Key–Value memory bridge: ``softmax(h K^T / tau) V``.

    When ``replace=True`` (the default), replaces the residual stream instead of
    adding to it, preventing an upstream harmonic basis from leaking into the
    downstream block.
    """

    is_positionwise: bool = True

    def __init__(
        self,
        d_model: int,
        n_slots: int = 64,
        *,
        temperature: float = 0.5,
        replace: bool = True,
    ) -> None:
        super().__init__()
        if n_slots <= 0:
            raise ValueError(f"n_slots must be positive, got {n_slots}")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        self.d_model = d_model
        self.n_slots = n_slots
        self.temperature = temperature
        self.replace = replace
        self._inv_temp = 1.0 / temperature

        self.K = nn.Parameter(torch.randn(n_slots, d_model) / math.sqrt(d_model))
        self.V = nn.Parameter(torch.randn(n_slots, d_model) / math.sqrt(d_model))
        self.hook_scores = HookPoint()
        self.hook_weights = HookPoint()
        self.hook_out = HookPoint()

    @property
    def has_hooks(self) -> bool:
        return self.hook_scores.has_hooks or self.hook_weights.has_hooks or self.hook_out.has_hooks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = self.hook_scores(F.linear(x, self.K) * self._inv_temp)
        weights = self.hook_weights(F.softmax(scores, dim=-1))
        out = self.hook_out(torch.matmul(weights, self.V))
        return out if self.replace else x + out


BRIDGES: dict[str, type[nn.Module]] = {
    "softmax_kv": SoftmaxKVBridge,
}


def available_bridges() -> list[str]:
    return sorted(BRIDGES)


def build_bridge(
    bridge_type: str | None,
    d_model: int,
    *,
    n_slots: int = 64,
    temperature: float = 0.5,
    replace: bool = True,
) -> nn.Module | None:
    if bridge_type is None:
        return None
    if bridge_type == "softmax_kv":
        return SoftmaxKVBridge(d_model, n_slots=n_slots, temperature=temperature, replace=replace)
    raise ValueError(f"Unknown bridge_type {bridge_type!r}; expected None or {available_bridges()}")
