"""Fast, BLAS-backed minimal transformer mirroring Nanda et al.'s grokking setup.

Architecture choices follow the paper by default:
  - 1+ transformer blocks, no LayerNorm (cleaner linear-algebra picture for interp)
  - ReLU MLP, hidden dim 4 * d_model
  - Hook points at every internal activation for caching & patching
  - Pluggable input encoders (``token``, ``angular``) and optional inter-block
    basis bridges (``softmax_kv``)

All matrix operations use BLAS-backed ``F.linear`` / ``torch.matmul`` /
``F.embedding`` (no ``torch.einsum``) while preserving 100% parameter-name,
shape, and ``HookPoint`` compatibility with Schema 1 and Schema 2 checkpoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bridges import available_bridges, build_bridge
from .encoders import Embed, available_encoders, build_encoder
from .hooks import HookPoint


class Unembed(nn.Module):
    def __init__(self, d_vocab: int, d_model: int) -> None:
        super().__init__()
        self.W_U = nn.Parameter(torch.randn(d_model, d_vocab) / math.sqrt(d_vocab))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.W_U)


class PosEmbed(nn.Module):
    def __init__(self, n_ctx: int, d_model: int) -> None:
        super().__init__()
        self.W_pos = nn.Parameter(torch.randn(n_ctx, d_model) / math.sqrt(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.W_pos[: x.shape[-2]]


class Attention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_head: int, n_ctx: int) -> None:
        super().__init__()
        sqrt_d = math.sqrt(d_model)
        self.W_K = nn.Parameter(torch.randn(num_heads, d_head, d_model) / sqrt_d)
        self.W_Q = nn.Parameter(torch.randn(num_heads, d_head, d_model) / sqrt_d)
        self.W_V = nn.Parameter(torch.randn(num_heads, d_head, d_model) / sqrt_d)
        self.W_O = nn.Parameter(torch.randn(d_model, d_head * num_heads) / sqrt_d)
        self.register_buffer("mask", torch.tril(torch.ones(n_ctx, n_ctx)))
        self.num_heads = num_heads
        self.d_head = d_head
        self._inv_sqrt_d_head = 1.0 / math.sqrt(d_head)
        self.hook_k = HookPoint()
        self.hook_q = HookPoint()
        self.hook_v = HookPoint()
        self.hook_z = HookPoint()
        self.hook_attn = HookPoint()
        self.hook_attn_pre = HookPoint()

    @property
    def has_hooks(self) -> bool:
        return (
            self.hook_k.has_hooks
            or self.hook_q.has_hooks
            or self.hook_v.has_hooks
            or self.hook_z.has_hooks
            or self.hook_attn.has_hooks
            or self.hook_attn_pre.has_hooks
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq, d_model)
        bsz, seq, d_model = x.shape
        h, dh = self.num_heads, self.d_head
        hd = h * dh

        k = self.hook_k(
            F.linear(x, self.W_K.reshape(hd, d_model)).view(bsz, seq, h, dh).permute(0, 2, 1, 3)
        )
        q = self.hook_q(
            F.linear(x, self.W_Q.reshape(hd, d_model)).view(bsz, seq, h, dh).permute(0, 2, 1, 3)
        )
        v = self.hook_v(
            F.linear(x, self.W_V.reshape(hd, d_model)).view(bsz, seq, h, dh).permute(0, 2, 1, 3)
        )

        # Fast fused SDPA path when unhooked on GPU or on CPU for seq >= 5 (avoids
        # PyTorch's CPU batched-matmul OpenMP cliff for seq >= 5 and enables
        # FlashAttention on CUDA, while keeping seq <= 4 CPU bit-identical between
        # train/eval and hooked/unhooked paths).
        use_sdpa = (
            not self.hook_attn_pre.has_hooks
            and not self.hook_attn.has_hooks
            and (seq >= 5 or x.device.type != "cpu")
        )
        if use_sdpa:
            z = self.hook_z(F.scaled_dot_product_attention(q, k, v, is_causal=True))
        else:
            # scores_pre[b, head, query_pos, key_pos]
            scores_pre = torch.matmul(q, k.transpose(-2, -1))
            scores_masked = scores_pre - 1e10 * (1.0 - self.mask[:seq, :seq])
            attn = self.hook_attn(
                F.softmax(self.hook_attn_pre(scores_masked * self._inv_sqrt_d_head), dim=-1)
            )
            # z[b, head, query_pos, d_head]
            z = self.hook_z(torch.matmul(attn, v))
        z_flat = z.permute(0, 2, 1, 3).reshape(bsz, seq, hd)
        return F.linear(z_flat, self.W_O)

    def forward_last_query(self, x: torch.Tensor) -> torch.Tensor:
        """Exact causal attention output at the final sequence position only.

        The last query position attends causally to all ``seq`` keys, so
        ``is_causal=False`` with ``q_last`` (length 1) and full ``k, v`` (length
        ``seq``) is mathematically identical to causal attention at ``seq - 1``.
        """
        bsz, seq, d_model = x.shape
        h, dh = self.num_heads, self.d_head
        hd = h * dh

        k = F.linear(x, self.W_K.reshape(hd, d_model)).view(bsz, seq, h, dh).permute(0, 2, 1, 3)
        v = F.linear(x, self.W_V.reshape(hd, d_model)).view(bsz, seq, h, dh).permute(0, 2, 1, 3)
        q_last = (
            F.linear(x[:, -1:, :], self.W_Q.reshape(hd, d_model))
            .view(bsz, 1, h, dh)
            .permute(0, 2, 1, 3)
        )
        if seq >= 5 or x.device.type != "cpu":
            z_last = F.scaled_dot_product_attention(q_last, k, v, is_causal=False)
        else:
            attn = F.softmax(
                torch.matmul(q_last, k.transpose(-2, -1)) * self._inv_sqrt_d_head, dim=-1
            )
            z_last = torch.matmul(attn, v)
        z_flat = z_last.permute(0, 2, 1, 3).reshape(bsz, 1, hd)
        return F.linear(z_flat, self.W_O)


def _square(x: torch.Tensor) -> torch.Tensor:
    return x * x


_ACTIVATIONS = {
    "relu": F.relu,
    "gelu": F.gelu,
    "silu": F.silu,
    "sq": _square,
    "tanh": torch.tanh,
}


def available_activations() -> tuple[str, ...]:
    """Registered MLP activation names accepted by :class:`TransformerConfig`."""
    return tuple(_ACTIVATIONS)


class MLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int, act_fn: str = "relu") -> None:
        super().__init__()
        if act_fn not in _ACTIVATIONS:
            raise ValueError(
                f"Unknown act_fn {act_fn!r}; expected one of {available_activations()}"
            )
        sqrt_d = math.sqrt(d_model)
        self.W_in = nn.Parameter(torch.randn(d_mlp, d_model) / sqrt_d)
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.randn(d_model, d_mlp) / sqrt_d)
        self.b_out = nn.Parameter(torch.zeros(d_model))
        self.act_fn = act_fn
        self._act = _ACTIVATIONS[act_fn]
        self.hook_pre = HookPoint()
        self.hook_post = HookPoint()

    @property
    def has_hooks(self) -> bool:
        return self.hook_pre.has_hooks or self.hook_post.has_hooks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.hook_pre(F.linear(x, self.W_in, self.b_in))
        post = self.hook_post(self._act(pre))
        return F.linear(post, self.W_out, self.b_out)


class Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_mlp: int,
        d_head: int,
        num_heads: int,
        n_ctx: int,
        act_fn: str = "relu",
    ) -> None:
        super().__init__()
        self.attn = Attention(d_model, num_heads, d_head, n_ctx)
        self.mlp = MLP(d_model, d_mlp, act_fn=act_fn)
        self.hook_attn_out = HookPoint()
        self.hook_mlp_out = HookPoint()
        self.hook_resid_pre = HookPoint()
        self.hook_resid_mid = HookPoint()
        self.hook_resid_post = HookPoint()

    @property
    def has_hooks(self) -> bool:
        return (
            self.hook_attn_out.has_hooks
            or self.hook_mlp_out.has_hooks
            or self.hook_resid_pre.has_hooks
            or self.hook_resid_mid.has_hooks
            or self.hook_resid_post.has_hooks
            or self.attn.has_hooks
            or self.mlp.has_hooks
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hook_resid_mid(x + self.hook_attn_out(self.attn(self.hook_resid_pre(x))))
        x = self.hook_resid_post(x + self.hook_mlp_out(self.mlp(x)))
        return x

    def forward_last_token(self, x: torch.Tensor) -> torch.Tensor:
        """Exact block output at the final position only (shape ``(b, 1, d_model)``)."""
        x_last = x[:, -1:, :] + self.attn.forward_last_query(x)
        return x_last + self.mlp(x_last)


@dataclass
class TransformerConfig:
    d_vocab: int
    d_model: int = 128
    d_mlp: int = 512
    num_heads: int = 4
    d_head: int = 32
    n_ctx: int = 3
    num_layers: int = 1
    act_fn: str = "relu"

    # Pluggable input encoder (defaults preserve standard token lookup W_E).
    embed_type: str = "token"
    embed_modulus: int | None = None
    embed_harmonics: list[int] = field(default_factory=lambda: [1])

    # Optional inter-block basis bridge (None disables with zero overhead).
    bridge_type: str | None = None
    bridge_after_layer: int = 0
    bridge_slots: int = 64
    bridge_temp: float = 0.5
    bridge_replace: bool = True

    def __post_init__(self) -> None:
        self.embed_harmonics = [int(k) for k in self.embed_harmonics]
        if self.act_fn not in _ACTIVATIONS:
            raise ValueError(f"Unknown act_fn {self.act_fn!r}; expected {available_activations()}")
        if self.embed_type not in available_encoders():
            raise ValueError(
                f"Unknown embed_type {self.embed_type!r}; expected {available_encoders()}"
            )
        if self.bridge_type is not None:
            if self.bridge_type not in available_bridges():
                raise ValueError(
                    f"Unknown bridge_type {self.bridge_type!r}; expected None or "
                    f"{available_bridges()}"
                )
            if not (0 <= self.bridge_after_layer < self.num_layers):
                raise ValueError(
                    f"bridge_after_layer={self.bridge_after_layer} out of range for "
                    f"num_layers={self.num_layers}"
                )

    @classmethod
    def from_dict(cls, d: dict) -> TransformerConfig:
        """Build from a dict that may carry other keys (e.g. a training config).

        Architecture fields the dict lacks take their defaults; ``d_vocab`` is required.
        """
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


class Transformer(nn.Module):
    @classmethod
    def from_config(cls, cfg: TransformerConfig | dict) -> Transformer:
        if isinstance(cfg, dict):
            cfg = TransformerConfig.from_dict(cfg)
        return cls(cfg)

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = build_encoder(
            cfg.embed_type,
            cfg.d_vocab,
            cfg.d_model,
            modulus=cfg.embed_modulus,
            harmonics=cfg.embed_harmonics,
        )
        self.pos_embed = PosEmbed(cfg.n_ctx, cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                Block(
                    cfg.d_model,
                    cfg.d_mlp,
                    cfg.d_head,
                    cfg.num_heads,
                    cfg.n_ctx,
                    act_fn=cfg.act_fn,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.unembed = Unembed(cfg.d_vocab, cfg.d_model)
        self.bridge = build_bridge(
            cfg.bridge_type,
            cfg.d_model,
            n_slots=cfg.bridge_slots,
            temperature=cfg.bridge_temp,
            replace=cfg.bridge_replace,
        )
        for name, module in self.named_modules():
            if isinstance(module, HookPoint):
                module.give_name(name)

    def forward(self, x: torch.Tensor, *, last_token_only: bool = False) -> torch.Tensor:
        x = self.embed(x)
        x = self.pos_embed(x)
        last_idx = len(self.blocks) - 1
        for i, block in enumerate(self.blocks):
            bridge_here = self.bridge is not None and i == self.cfg.bridge_after_layer
            can_slice_last = (
                last_token_only
                and i == last_idx
                and not block.has_hooks
                and (
                    not bridge_here
                    or (
                        getattr(self.bridge, "is_positionwise", False)
                        and not getattr(self.bridge, "has_hooks", False)
                    )
                )
            )
            if can_slice_last:
                x = block.forward_last_token(x)
            else:
                x = block(x)
            if bridge_here:
                x = self.bridge(x)
        if last_token_only and x.shape[-2] != 1:
            x = x[:, -1:, :]
        return self.unembed(x)

    def hook_points(self) -> list[HookPoint]:
        return [m for _, m in self.named_modules() if isinstance(m, HookPoint)]

    def remove_all_hooks(self) -> None:
        for hp in self.hook_points():
            hp.remove_hooks()

    def cache_all(self, cache: dict) -> None:
        def save(t, name):
            cache[name] = t.detach()

        for hp in self.hook_points():
            hp.add_hook(save)


__all__ = [
    "Attention",
    "Block",
    "Embed",
    "HookPoint",
    "MLP",
    "PosEmbed",
    "Transformer",
    "TransformerConfig",
    "Unembed",
    "available_activations",
]
