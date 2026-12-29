"""Voronoi routing and basis-translation diagnostics for inter-block Bridge layers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..data import FieldStructure
from ..interp import run_with_cache
from .core import measure


@dataclass
class VoronoiBridge:
    n_slots: int
    active_slots: int
    active_fraction: float
    mean_entropy: float
    normalized_entropy: float  # 0 = hard Voronoi partition, 1 = uniform diffuse routing
    mean_max_weight: float
    effective_slots: float  # exp(H(mean_slot_weight))
    product_purity: float | None  # on FMA: slot purity w.r.t. intermediate product (a*b mod p)
    product_nmi: float | None  # on FMA: I(slot; a*b mod p) / H(a*b mod p)
    slot_usage: np.ndarray  # (n_slots,) argmax winner fraction per slot
    mean_slot_weight: np.ndarray  # (n_slots,) mean routing weight per slot


@measure("voronoi_bridge", version=1, require_basis=False, requires_bridge=True)
def voronoi_bridge(S, max_samples: int = 4096, seed: int = 0) -> VoronoiBridge:
    """Measure slot utilization, Voronoi sharpness, and (on FMA) product translation purity."""
    bridge = getattr(S.model, "bridge", None)
    if bridge is None or not hasattr(bridge, "hook_weights"):
        raise ValueError("voronoi_bridge requires a model with a bridge exposing hook_weights")

    device = next(S.model.parameters()).device
    inputs = S.ds.inputs
    n = len(inputs)
    if max_samples > 0 and n > max_samples:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(n, generator=gen)[:max_samples]
        inputs = inputs[idx]

    _, cache = run_with_cache(S.model, inputs.to(device))
    weights = cache["bridge.hook_weights"][:, -1, :].detach().double().cpu().numpy()  # (N, M)
    n_eval, n_slots = weights.shape

    winners = np.argmax(weights, axis=1)
    counts = np.bincount(winners, minlength=n_slots)
    slot_usage = counts.astype(np.float64) / n_eval
    active_slots = int(np.sum(counts > 0))
    active_fraction = float(active_slots / n_slots)
    mean_slot_weight = weights.mean(axis=0)

    ent = -np.sum(weights * np.log(np.clip(weights, 1e-30, 1.0)), axis=1)
    mean_entropy = float(ent.mean())
    norm_entropy = float(mean_entropy / math.log(n_slots)) if n_slots > 1 else 0.0
    mean_max = float(weights.max(axis=1).mean())
    eff_slots = float(
        math.exp(-np.sum(mean_slot_weight * np.log(np.clip(mean_slot_weight, 1e-30, 1.0))))
    )

    product_purity: float | None = None
    product_nmi: float | None = None
    if isinstance(S.ds.structure, FieldStructure) and S.ds.task == "fma":
        p = S.ds.structure.p
        inp_cpu = inputs.cpu()
        prod = ((inp_cpu[:, 0] * inp_cpu[:, 1]) % p).numpy()
        joint = np.zeros((n_slots, p), dtype=np.float64)
        np.add.at(joint, (winners, prod), 1.0)
        product_purity = float(joint.max(axis=1).sum() / n_eval)

        P = joint / n_eval
        p_s = P.sum(axis=1, keepdims=True)
        p_p = P.sum(axis=0, keepdims=True)
        nz = P > 0
        mi = float(np.sum(P[nz] * np.log(P[nz] / (p_s * p_p)[nz])))
        p_prod = p_p[p_p > 0]
        h_prod = float(-np.sum(p_prod * np.log(p_prod)))
        product_nmi = float(mi / h_prod) if h_prod > 1e-12 else 0.0

    return VoronoiBridge(
        n_slots=n_slots,
        active_slots=active_slots,
        active_fraction=active_fraction,
        mean_entropy=mean_entropy,
        normalized_entropy=norm_entropy,
        mean_max_weight=mean_max,
        effective_slots=eff_slots,
        product_purity=product_purity,
        product_nmi=product_nmi,
        slot_usage=slot_usage,
        mean_slot_weight=mean_slot_weight,
    )
