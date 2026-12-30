from __future__ import annotations

import dataclasses
import json
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from crypto_interp.data import TaskSpec
from crypto_interp.interp import run_with_cache
from crypto_interp.models import (
    Bridge,
    InputEncoder,
    Transformer,
    TransformerConfig,
    available_activations,
    available_bridges,
    available_encoders,
    build_bridge,
    build_encoder,
)
from crypto_interp.runs import Checkpoint, load_checkpoint, save_checkpoint


def test_config_from_dict_ignores_other_keys_and_defaults_missing():
    cfg = TransformerConfig.from_dict({"d_vocab": 8, "d_model": 16, "lr": 1e-3, "task": "mul"})
    assert cfg == TransformerConfig(d_vocab=8, d_model=16)


def test_from_config_accepts_dict_or_config():
    d = {"d_vocab": 8, "d_model": 16, "d_mlp": 32, "num_heads": 2, "d_head": 8, "num_layers": 2}
    a = Transformer.from_config(d)
    b = Transformer.from_config(TransformerConfig.from_dict(d))
    assert a.cfg == b.cfg and len(a.blocks) == 2


def test_config_json_round_trip_coerces_harmonics():
    cfg = TransformerConfig(
        d_vocab=30,
        d_model=16,
        d_mlp=32,
        num_heads=2,
        d_head=8,
        n_ctx=6,
        num_layers=2,
        embed_type="angular",
        embed_modulus=29,
        embed_harmonics=(1, 3, 5),
        bridge_type="softmax_kv",
        bridge_after_layer=0,
        bridge_slots=16,
        bridge_temp=0.25,
        bridge_replace=False,
    )
    assert cfg.embed_harmonics == [1, 3, 5]
    raw = json.loads(json.dumps(dataclasses.asdict(cfg)))
    assert raw["embed_harmonics"] == [1, 3, 5]
    assert TransformerConfig.from_dict(raw) == cfg


def test_config_validation_rejects_bad_values():
    with pytest.raises(ValueError, match="embed_type"):
        TransformerConfig(d_vocab=8, embed_type="nope")
    with pytest.raises(ValueError, match="bridge_type"):
        TransformerConfig(d_vocab=8, bridge_type="nope")
    with pytest.raises(ValueError, match="bridge_after_layer"):
        TransformerConfig(d_vocab=8, num_layers=1, bridge_type="softmax_kv", bridge_after_layer=1)
    with pytest.raises(ValueError, match="n_slots"):
        build_bridge("softmax_kv", 8, n_slots=0)
    with pytest.raises(ValueError, match="temperature"):
        build_bridge("softmax_kv", 8, temperature=0.0)
    with pytest.raises(ValueError, match="modulus"):
        build_encoder("angular", 8, 16, modulus=0)
    with pytest.raises(ValueError, match="harmonics"):
        build_encoder("angular", 8, 16, harmonics=())


# ---------- exact BLAS vs einsum reference equivalence ----------


class _EinsumReference(nn.Module):
    """Exact pre-refactor einsum Transformer kept inline for regression testing."""

    def __init__(self, src: Transformer) -> None:
        super().__init__()
        self.cfg = src.cfg
        self.W_E = nn.Parameter(src.embed.W_E.detach().clone())
        self.W_pos = nn.Parameter(src.pos_embed.W_pos.detach().clone())
        self.W_U = nn.Parameter(src.unembed.W_U.detach().clone())
        self.blocks = nn.ModuleList()
        for blk in src.blocks:
            layer = nn.ParameterDict()
            for name in ("W_K", "W_Q", "W_V", "W_O"):
                layer[name] = nn.Parameter(getattr(blk.attn, name).detach().clone())
            for name in ("W_in", "b_in", "W_out", "b_out"):
                layer[name] = nn.Parameter(getattr(blk.mlp, name).detach().clone())
            self.blocks.append(layer)
        self.register_buffer("mask", torch.tril(torch.ones(src.cfg.n_ctx, src.cfg.n_ctx)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        h = self.W_E[:, x].permute(1, 2, 0) + self.W_pos[: x.shape[-1]]
        acts: dict[str, torch.Tensor] = {}
        seq = x.shape[-1]
        for idx, blk in enumerate(self.blocks):
            p = f"blocks.{idx}"
            acts[f"{p}.hook_resid_pre"] = h.detach()
            k = torch.einsum("ihd,bsd->bish", blk["W_K"], h)
            q = torch.einsum("ihd,bsd->bish", blk["W_Q"], h)
            v = torch.einsum("ihd,bsd->bish", blk["W_V"], h)
            acts[f"{p}.attn.hook_k"] = k.detach()
            acts[f"{p}.attn.hook_q"] = q.detach()
            acts[f"{p}.attn.hook_v"] = v.detach()
            scores_pre = torch.einsum("bisd,bitd->bits", k, q)
            scores_masked = scores_pre - 1e10 * (1 - self.mask[:seq, :seq])
            attn_pre = scores_masked / math.sqrt(self.cfg.d_head)
            attn = F.softmax(attn_pre, dim=-1)
            acts[f"{p}.attn.hook_attn_pre"] = attn_pre.detach()
            acts[f"{p}.attn.hook_attn"] = attn.detach()
            z = torch.einsum("bisd,bits->bitd", v, attn)
            acts[f"{p}.attn.hook_z"] = z.detach()
            b, nh, s, dh = z.shape
            z_flat = z.permute(0, 2, 1, 3).reshape(b, s, nh * dh)
            attn_out = torch.einsum("df,bsf->bsd", blk["W_O"], z_flat)
            acts[f"{p}.hook_attn_out"] = attn_out.detach()
            h = h + attn_out
            acts[f"{p}.hook_resid_mid"] = h.detach()
            pre = torch.einsum("md,bsd->bsm", blk["W_in"], h) + blk["b_in"]
            post = F.relu(pre)
            mlp_out = torch.einsum("dm,bsm->bsd", blk["W_out"], post) + blk["b_out"]
            acts[f"{p}.mlp.hook_pre"] = pre.detach()
            acts[f"{p}.mlp.hook_post"] = post.detach()
            acts[f"{p}.hook_mlp_out"] = mlp_out.detach()
            h = h + mlp_out
            acts[f"{p}.hook_resid_post"] = h.detach()
        return h @ self.W_U, acts


@pytest.mark.parametrize(("num_layers", "n_ctx"), [(1, 3), (2, 6)])
def test_blas_matches_einsum_reference_logits_grads_and_all_hooks(num_layers, n_ctx):
    torch.manual_seed(10 + num_layers)
    cfg = TransformerConfig(
        d_vocab=17,
        d_model=24,
        d_mlp=48,
        num_heads=3,
        d_head=8,
        n_ctx=n_ctx,
        num_layers=num_layers,
    )
    model = Transformer(cfg)
    ref = _EinsumReference(model)
    x = torch.randint(0, cfg.d_vocab, (16, n_ctx))
    y = torch.randint(0, cfg.d_vocab - 1, (16,))

    cache: dict[str, torch.Tensor] = {}
    model.cache_all(cache)
    logits = model(x)
    model.remove_all_hooks()
    ref_logits, ref_acts = ref(x)

    assert torch.allclose(logits, ref_logits, atol=1e-5, rtol=1e-5)
    assert set(cache.keys()) == set(ref_acts.keys())
    for name, expected in ref_acts.items():
        assert torch.allclose(cache[name], expected, atol=1e-5, rtol=1e-5), name

    F.cross_entropy(logits[:, -1, :-1].double(), y).backward()
    F.cross_entropy(ref_logits[:, -1, :-1].double(), y).backward()
    assert torch.allclose(model.embed.W_E.grad, ref.W_E.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(model.pos_embed.W_pos.grad, ref.W_pos.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(model.unembed.W_U.grad, ref.W_U.grad, atol=1e-5, rtol=1e-5)
    for idx, (blk, ref_blk) in enumerate(zip(model.blocks, ref.blocks, strict=True)):
        for k in ("W_K", "W_Q", "W_V", "W_O"):
            assert torch.allclose(
                getattr(blk.attn, k).grad, ref_blk[k].grad, atol=1e-5, rtol=1e-5
            ), f"blocks.{idx}.attn.{k}"
        for k in ("W_in", "b_in", "W_out", "b_out"):
            assert torch.allclose(
                getattr(blk.mlp, k).grad, ref_blk[k].grad, atol=1e-5, rtol=1e-5
            ), f"blocks.{idx}.mlp.{k}"


# ---------- pluggable InputEncoder & Bridge contracts ----------


@pytest.mark.parametrize("embed_type", available_encoders())
def test_encoder_contract(embed_type, tmp_path):
    torch.manual_seed(0)
    d_vocab, d_model = 12, 16
    enc = build_encoder(embed_type, d_vocab, d_model, modulus=11, harmonics=(1, 2))
    assert isinstance(enc, InputEncoder)
    assert (enc.d_vocab, enc.d_model) == (d_vocab, d_model)
    assert enc.W_E.shape == (d_model, d_vocab)
    assert torch.equal(enc.embedding_matrix(), enc.W_E)

    x = torch.randint(0, d_vocab, (10, 4))
    out = enc(x)
    assert out.shape == (10, 4, d_model)
    assert torch.allclose(out, F.embedding(x, enc.W_E.T), atol=1e-5, rtol=1e-5)

    out.pow(2).mean().backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    cfg = TransformerConfig(
        d_vocab=d_vocab,
        d_model=d_model,
        d_mlp=32,
        num_heads=2,
        d_head=8,
        n_ctx=4,
        embed_type=embed_type,
        embed_modulus=11 if embed_type == "angular" else None,
        embed_harmonics=(1, 2),
    )
    model = Transformer(cfg)
    ckpt = Checkpoint(
        epoch=0,
        task=TaskSpec("add", 11, 0.5, 0),
        model_config=model.cfg,
        train_config={"lr": 1e-3, "weight_decay": 1.0},
        model_state=model.state_dict(),
    )
    loaded = load_checkpoint(save_checkpoint(ckpt, tmp_path / f"{embed_type}.pt")).build_model()
    assert torch.equal(loaded(x), model(x))


@pytest.mark.parametrize("bridge_type", available_bridges())
@pytest.mark.parametrize("replace", [True, False])
def test_bridge_contract(bridge_type, replace, tmp_path):
    torch.manual_seed(0)
    d_model = 16
    br = build_bridge(bridge_type, d_model, n_slots=12, temperature=0.5, replace=replace)
    assert br is not None and isinstance(br, Bridge)
    assert br.d_model == d_model

    h = torch.randn(6, 5, d_model)
    out = br(h)
    assert out.shape == h.shape
    out.pow(2).mean().backward()
    for name, p in br.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name

    cfg = TransformerConfig(
        d_vocab=12,
        d_model=d_model,
        d_mlp=32,
        num_heads=2,
        d_head=8,
        n_ctx=5,
        num_layers=2,
        bridge_type=bridge_type,
        bridge_after_layer=0,
        bridge_slots=12,
        bridge_temp=0.5,
        bridge_replace=replace,
    )
    model = Transformer(cfg)
    x = torch.randint(0, cfg.d_vocab, (6, cfg.n_ctx))
    logits, cache = run_with_cache(model, x)
    assert logits.shape == (6, cfg.n_ctx, cfg.d_vocab)
    assert "bridge.hook_scores" in cache
    assert "bridge.hook_weights" in cache
    assert "bridge.hook_out" in cache
    weights = cache["bridge.hook_weights"]
    assert weights.shape == (6, cfg.n_ctx, 12)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(6, cfg.n_ctx), atol=1e-5)

    ckpt = Checkpoint(
        epoch=0,
        task=TaskSpec("add", 11, 0.5, 0),
        model_config=model.cfg,
        train_config={"lr": 1e-3, "weight_decay": 1.0},
        model_state=model.state_dict(),
    )
    loaded = load_checkpoint(save_checkpoint(ckpt, tmp_path / f"{bridge_type}.pt")).build_model()
    assert torch.equal(loaded(x), model(x))


@pytest.mark.parametrize("act_fn", available_activations())
def test_activation_contract_and_checkpoint_roundtrip(act_fn, tmp_path):
    torch.manual_seed(0)
    cfg = TransformerConfig(
        d_vocab=14, d_model=16, d_mlp=24, num_heads=2, d_head=8, n_ctx=3, act_fn=act_fn
    )
    model = Transformer(cfg)
    x = torch.randint(0, cfg.d_vocab, (8, cfg.n_ctx))
    full = model(x)
    last = model(x, last_token_only=True)
    assert torch.allclose(full[:, -1:, :], last, atol=1e-5, rtol=1e-5)

    full.pow(2).mean().backward()
    assert model.blocks[0].mlp.W_in.grad is not None
    assert torch.isfinite(model.blocks[0].mlp.W_in.grad).all()

    ckpt = Checkpoint(
        epoch=0,
        task=TaskSpec("mul", 13, 0.5, 0),
        model_config=model.cfg,
        train_config={"lr": 1e-3, "weight_decay": 1.0},
        model_state=model.state_dict(),
    )
    loaded = load_checkpoint(save_checkpoint(ckpt, tmp_path / f"act_{act_fn}.pt")).build_model()
    assert loaded.cfg.act_fn == act_fn
    assert torch.equal(loaded(x), model(x))


def test_unknown_activation_raises():
    with pytest.raises(ValueError, match="Unknown act_fn"):
        TransformerConfig(d_vocab=12, act_fn="not_a_real_act")
