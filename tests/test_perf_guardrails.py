"""Architectural and performance guardrails for crypto_interp.

These tests fail fast if a future change accidentally reintroduces slow einsum
kernels, per-step boolean-mask allocations, wasted full-sequence computation in
training, or divergence between fast (SDPA / last-token) and hooked paths.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from crypto_interp.models import Transformer, TransformerConfig

PKG = Path(__file__).resolve().parents[1] / "crypto_interp"


def test_no_einsum_in_models_package():
    """Every model kernel must stay BLAS-backed (F.linear / matmul / SDPA)."""
    offenders: list[str] = []
    for path in sorted((PKG / "models").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "einops" or alias.name.startswith("einops."):
                        offenders.append(f"{path.name}:{node.lineno} imports einops")
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").startswith("einops"):
                    offenders.append(f"{path.name}:{node.lineno} imports from einops")
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "einsum":
                    offenders.append(f"{path.name}:{node.lineno} calls .{fn.attr}()")
                elif isinstance(fn, ast.Name) and fn.id == "einsum":
                    offenders.append(f"{path.name}:{node.lineno} calls einsum()")
    assert not offenders, "Forbidden einsum/einops in models/: " + "; ".join(offenders)


def test_train_step_uses_presliced_tensors_not_mask_indexing():
    """train_step must use TrainingData.train_tensors/test_tensors, not mask slicing."""
    loop_src = (PKG / "training" / "loop.py").read_text()
    tree = ast.parse(loop_src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train_step")
    bad: list[int] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
            if (
                isinstance(node.value.value, ast.Name)
                and node.value.value.id == "data"
                and node.value.attr in ("inputs", "labels")
            ):
                bad.append(node.lineno)
    assert not bad, f"train_step still indexes data.inputs/labels per step at lines {bad}"


_VARIANTS = [
    pytest.param(
        dict(d_vocab=19, d_model=32, d_mlp=64, num_heads=4, d_head=8, n_ctx=3, num_layers=1),
        id="1L_token",
    ),
    pytest.param(
        dict(d_vocab=19, d_model=32, d_mlp=64, num_heads=4, d_head=8, n_ctx=8, num_layers=2),
        id="2L_token_ctx8",
    ),
    pytest.param(
        dict(
            d_vocab=19,
            d_model=32,
            d_mlp=64,
            num_heads=4,
            d_head=8,
            n_ctx=5,
            num_layers=1,
            bridge_type="softmax_kv",
            bridge_after_layer=0,
            bridge_slots=16,
        ),
        id="1L_softkv",
    ),
    pytest.param(
        dict(
            d_vocab=19,
            d_model=32,
            d_mlp=64,
            num_heads=4,
            d_head=8,
            n_ctx=5,
            num_layers=2,
            bridge_type="softmax_kv",
            bridge_after_layer=0,
            bridge_slots=16,
        ),
        id="2L_softkv",
    ),
    pytest.param(
        dict(
            d_vocab=19,
            d_model=32,
            d_mlp=64,
            num_heads=4,
            d_head=8,
            n_ctx=6,
            num_layers=2,
            embed_type="angular",
            embed_modulus=18,
            embed_harmonics=(1, 2),
        ),
        id="2L_angular",
    ),
]


@pytest.mark.parametrize("cfg_kw", _VARIANTS)
def test_last_token_only_skips_earlier_positions_in_final_block_and_unembed(cfg_kw):
    torch.manual_seed(0)
    cfg = TransformerConfig(**cfg_kw)
    model = Transformer(cfg)
    x = torch.randint(0, cfg.d_vocab, (12, cfg.n_ctx))

    seen_seq_lens: dict[str, int] = {}
    h1 = model.blocks[-1].mlp.register_forward_pre_hook(
        lambda _m, args: seen_seq_lens.__setitem__("last_mlp", args[0].shape[1])
    )
    h2 = model.unembed.register_forward_pre_hook(
        lambda _m, args: seen_seq_lens.__setitem__("unembed", args[0].shape[1])
    )
    try:
        out = model(x, last_token_only=True)
    finally:
        h1.remove()
        h2.remove()

    assert out.shape == (12, 1, cfg.d_vocab)
    assert seen_seq_lens == {"last_mlp": 1, "unembed": 1}


@pytest.mark.parametrize("cfg_kw", _VARIANTS)
def test_last_token_only_exact_logits_and_gradients(cfg_kw):
    torch.manual_seed(1)
    cfg = TransformerConfig(**cfg_kw)
    m_full = Transformer(cfg)
    m_fast = Transformer(cfg)
    m_fast.load_state_dict(m_full.state_dict())

    x = torch.randint(0, cfg.d_vocab, (16, cfg.n_ctx))
    y = torch.randint(0, cfg.d_vocab - 1, (16,))

    logits_full = m_full(x)[:, -1:, :]
    logits_fast = m_fast(x, last_token_only=True)
    assert torch.allclose(logits_fast, logits_full, atol=1e-5, rtol=1e-5)

    F.cross_entropy(logits_full[:, -1, :-1].double(), y).backward()
    F.cross_entropy(logits_fast[:, -1, :-1].double(), y).backward()
    for (name, p_full), (_, p_fast) in zip(
        m_full.named_parameters(), m_fast.named_parameters(), strict=True
    ):
        assert torch.allclose(p_fast.grad, p_full.grad, atol=1e-5, rtol=1e-5), name


def test_last_token_only_respects_active_hooks():
    torch.manual_seed(2)
    cfg = TransformerConfig(
        d_vocab=15,
        d_model=16,
        d_mlp=32,
        num_heads=2,
        d_head=8,
        n_ctx=5,
        num_layers=1,
        bridge_type="softmax_kv",
        bridge_after_layer=0,
        bridge_slots=8,
    )
    model = Transformer(cfg)
    x = torch.randint(0, cfg.d_vocab, (8, cfg.n_ctx))
    ref = model(x)[:, -1:, :]

    # Hook on final block MLP preserves full sequence for the hook.
    captured: dict[str, tuple[int, ...]] = {}
    model.blocks[0].mlp.hook_post.add_hook(
        lambda t, name: captured.__setitem__(name, tuple(t.shape))
    )
    out = model(x, last_token_only=True)
    model.remove_all_hooks()
    assert out.shape == (8, 1, cfg.d_vocab)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert captured["blocks.0.mlp.hook_post"][1] == cfg.n_ctx

    # Hook on final-layer bridge also preserves full sequence for the bridge hook.
    captured.clear()
    model.bridge.hook_weights.add_hook(lambda t, name: captured.__setitem__(name, tuple(t.shape)))
    out = model(x, last_token_only=True)
    model.remove_all_hooks()
    assert out.shape == (8, 1, cfg.d_vocab)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    assert captured["bridge.hook_weights"][1] == cfg.n_ctx


@pytest.mark.parametrize("n_ctx", [3, 8])
def test_sdpa_unhooked_matches_materialized_hooked_forward_and_backward(n_ctx):
    torch.manual_seed(3)
    cfg = TransformerConfig(
        d_vocab=19, d_model=32, d_mlp=64, num_heads=4, d_head=8, n_ctx=n_ctx, num_layers=2
    )
    m_sdpa = Transformer(cfg)
    m_hook = Transformer(cfg)
    m_hook.load_state_dict(m_sdpa.state_dict())

    cache: dict[str, torch.Tensor] = {}
    m_hook.cache_all(cache)

    x = torch.randint(0, cfg.d_vocab, (20, n_ctx))
    y = torch.randint(0, cfg.d_vocab - 1, (20,))

    out_sdpa = m_sdpa(x)
    out_hook = m_hook(x)
    assert torch.allclose(out_sdpa, out_hook, atol=1e-5, rtol=1e-5)

    F.cross_entropy(out_sdpa[:, -1, :-1].double(), y).backward()
    F.cross_entropy(out_hook[:, -1, :-1].double(), y).backward()
    for (name, p_s), (_, p_h) in zip(
        m_sdpa.named_parameters(), m_hook.named_parameters(), strict=True
    ):
        assert torch.allclose(p_s.grad, p_h.grad, atol=1e-5, rtol=1e-5), name
