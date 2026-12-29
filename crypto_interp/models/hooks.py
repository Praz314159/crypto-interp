"""Lightweight TransformerLens-compatible hook points for caching and patching."""

from __future__ import annotations

import torch.nn as nn


class HookPoint(nn.Module):
    """Identity module that exposes a named slot for caching/hooking activations."""

    def __init__(self) -> None:
        super().__init__()
        self.name: str = ""
        self._handles: list = []

    def give_name(self, name: str) -> None:
        self.name = name

    def add_hook(self, hook) -> None:
        """Hook signature: ``hook(activation, name) -> activation or None``."""

        def wrapper(module, inputs, output):
            return hook(output, self.name)

        h = self.register_forward_hook(wrapper)
        self._handles.append(h)

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    @property
    def has_hooks(self) -> bool:
        """True if any forward hook is currently attached (via ``add_hook`` or PyTorch directly)."""
        return bool(self._forward_hooks or self._forward_pre_hooks)

    def forward(self, x):
        return x
