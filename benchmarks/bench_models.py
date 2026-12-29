"""Repeatable microbenchmark for crypto_interp models & training steps.

Measures ms/step and tokens/sec across canonical workloads on CPU (or chosen device),
comparing the current BLAS Transformer against the original einsum reference and optionally
comparing against a saved JSON baseline.

Usage:
    python benchmarks/bench_models.py
    python benchmarks/bench_models.py --save benchmarks/baseline.json
    python benchmarks/bench_models.py --compare benchmarks/baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from crypto_interp.models import Transformer, TransformerConfig


class _EinsumAttention(nn.Module):
    """Exact pre-refactor einsum attention kernel kept strictly for benchmarking."""

    def __init__(self, d_model: int, num_heads: int, d_head: int, n_ctx: int):
        super().__init__()
        self.W_K = nn.Parameter(torch.randn(num_heads, d_head, d_model) / math.sqrt(d_model))
        self.W_Q = nn.Parameter(torch.randn(num_heads, d_head, d_model) / math.sqrt(d_model))
        self.W_V = nn.Parameter(torch.randn(num_heads, d_head, d_model) / math.sqrt(d_model))
        self.W_O = nn.Parameter(torch.randn(d_model, d_head * num_heads) / math.sqrt(d_model))
        self.register_buffer("mask", torch.tril(torch.ones(n_ctx, n_ctx)))
        self.d_head = d_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = torch.einsum("ihd,bsd->bish", self.W_K, x)
        q = torch.einsum("ihd,bsd->bish", self.W_Q, x)
        v = torch.einsum("ihd,bsd->bish", self.W_V, x)
        scores_pre = torch.einsum("bisd,bitd->bits", k, q)
        seq = x.shape[-2]
        scores_masked = scores_pre - 1e10 * (1 - self.mask[:seq, :seq])
        attn = F.softmax(scores_masked / math.sqrt(self.d_head), dim=-1)
        z = torch.einsum("bisd,bits->bitd", v, attn)
        b, i, s, d = z.shape
        z_flat = z.permute(0, 2, 1, 3).reshape(b, s, i * d)
        return torch.einsum("df,bsf->bsd", self.W_O, z_flat)


class _EinsumMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.W_in = nn.Parameter(torch.randn(d_mlp, d_model) / math.sqrt(d_model))
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.randn(d_model, d_mlp) / math.sqrt(d_model))
        self.b_out = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre = torch.einsum("md,bsd->bsm", self.W_in, x) + self.b_in
        return torch.einsum("dm,bsm->bsd", self.W_out, F.relu(pre)) + self.b_out


class _EinsumTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.W_E = nn.Parameter(torch.randn(cfg.d_model, cfg.d_vocab) / math.sqrt(cfg.d_model))
        self.W_pos = nn.Parameter(torch.randn(cfg.n_ctx, cfg.d_model) / math.sqrt(cfg.d_model))
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "attn": _EinsumAttention(cfg.d_model, cfg.num_heads, cfg.d_head, cfg.n_ctx),
                        "mlp": _EinsumMLP(cfg.d_model, cfg.d_mlp),
                    }
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.W_U = nn.Parameter(torch.randn(cfg.d_model, cfg.d_vocab) / math.sqrt(cfg.d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.W_E[:, x].permute(1, 2, 0) + self.W_pos[: x.shape[1]]
        for blk in self.blocks:
            h = h + blk["attn"](h)
            h = h + blk["mlp"](h)
        return h @ self.W_U


def _time_train_steps(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    n_ans: int,
    *,
    last_token_only: bool = False,
    warmup: int = 5,
    iters: int = 30,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0)
    for i in range(warmup + iters):
        if i == warmup:
            t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        if last_token_only:
            logits = model(x, last_token_only=True)[:, -1, :n_ans].double()
        else:
            logits = model(x)[:, -1, :n_ans].double()
        loss = F.cross_entropy(logits, y)
        loss.backward()
        opt.step()
    return (time.perf_counter() - t0) * 1000.0 / iters


WORKLOADS = [
    (
        "1L_p113_fullbatch",
        dict(d_vocab=114, d_model=128, d_mlp=512, num_heads=4, d_head=32, n_ctx=3, num_layers=1),
        3830,
        113,
        15,
    ),
    (
        "2L_varmod_B512",
        dict(d_vocab=37, d_model=64, d_mlp=256, num_heads=4, d_head=16, n_ctx=4, num_layers=2),
        512,
        35,
        40,
    ),
    (
        "2L_lwe_n7_B256",
        dict(d_vocab=30, d_model=64, d_mlp=256, num_heads=4, d_head=16, n_ctx=8, num_layers=2),
        256,
        29,
        40,
    ),
    (
        "2L_softkv_p23_B512",
        dict(
            d_vocab=25,
            d_model=64,
            d_mlp=256,
            num_heads=4,
            d_head=16,
            n_ctx=5,
            num_layers=2,
            bridge_type="softmax_kv",
            bridge_after_layer=0,
            bridge_slots=64,
        ),
        512,
        23,
        40,
    ),
    (
        "2L_angular_lwe_B256",
        dict(
            d_vocab=30,
            d_model=64,
            d_mlp=256,
            num_heads=4,
            d_head=16,
            n_ctx=8,
            num_layers=2,
            embed_type="angular",
            embed_modulus=29,
        ),
        256,
        29,
        40,
    ),
]


def run_benchmarks(threads: int = 4) -> dict[str, dict[str, float]]:
    torch.set_num_threads(threads)
    results: dict[str, dict[str, float]] = {}
    header = (
        f"{'Workload':22s} | {'Einsum ms':>10s} | {'BLAS ms':>10s} | "
        f"{'Speedup':>8s} | {'tok/s':>10s}"
    )
    print(header)
    print("-" * 74)
    for name, cfg_kw, batch, n_ans, iters in WORKLOADS:
        torch.manual_seed(0)
        cfg = TransformerConfig(**cfg_kw)
        x = torch.randint(0, n_ans, (batch, cfg.n_ctx))
        x[:, -1] = n_ans
        y = torch.randint(0, n_ans, (batch,))

        model = Transformer(cfg)
        blas_ms = _time_train_steps(model, x, y, n_ans, last_token_only=True, iters=iters)
        tok_s = (batch * cfg.n_ctx) / (blas_ms / 1000.0)

        # Only compare against einsum reference on standard token/no-bridge models
        if cfg.embed_type == "token" and cfg.bridge_type is None:
            ref = _EinsumTransformer(cfg)
            ein_ms = _time_train_steps(ref, x, y, n_ans, last_token_only=False, iters=iters)
            sp = ein_ms / blas_ms
            ein_s, sp_s = f"{ein_ms:8.2f}ms", f"{sp:7.2f}x"
        else:
            ein_ms, sp = None, None
            ein_s, sp_s = "       —  ", "      — "

        print(f"{name:22s} | {ein_s:>10s} | {blas_ms:8.2f}ms | {sp_s:>8s} | {tok_s:10,.0f}")
        results[name] = {
            "blas_ms": round(blas_ms, 3),
            "einsum_ms": round(ein_ms, 3) if ein_ms is not None else None,
            "speedup": round(sp, 2) if sp is not None else None,
            "tokens_per_sec": round(tok_s, 1),
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--compare", type=Path, default=None)
    args = ap.parse_args()

    res = run_benchmarks(threads=args.threads)
    if args.compare is not None:
        base = json.loads(args.compare.read_text())
        print(f"\nComparison vs {args.compare}:")
        for name, cur in res.items():
            if name in base:
                old = base[name]["blas_ms"]
                new = cur["blas_ms"]
                print(f"  {name:22s}: {old:7.2f}ms -> {new:7.2f}ms ({old / new:.2f}x)")
    if args.save is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved baseline to {args.save}")


if __name__ == "__main__":
    main()
