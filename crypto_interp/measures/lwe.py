"""LWE accuracy decomposition, SALSA differential secret recovery, and spectral alignment."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..data import ModuleStructure
from ..interp import run_with_cache
from ..interp.metrics import char_energy
from .core import measure


@dataclass
class LWERecovery:
    q: int
    dim: int
    hamming_weight: int
    sigma: float
    train_acc: float
    test_acc: float
    test_noiseless_acc: float
    test_within_1: float
    test_within_2: float
    secret_recovered: bool  # hard-argmax differential recovery
    coord_accuracy: float
    support_recall: float
    mean_confidence: float
    true_secret: tuple[int, ...]
    recovered_secret: tuple[int, ...]
    soft_secret_recovered: bool  # circular-phasor softmax differential recovery
    soft_coord_accuracy: float
    soft_support_recall: float
    soft_recovered_secret: tuple[int, ...]
    we_top_freq: int
    we_top_freq_share: float
    we_secret_freq_share: float
    attn_secret_mass: float | None  # mean head attention from '=' onto nonzero secret coords
    max_head_secret_mass: float | None  # peak single head's attention onto nonzero secret coords
    coord_confidence: np.ndarray  # (dim,)
    diff_hist: np.ndarray  # (dim, q) differential vote fraction per coordinate
    we_spectrum: np.ndarray  # (q // 2,) normalized W_E energy across Z_q frequencies
    attn_coord_profile: np.ndarray  # (dim,) mean normalized attention from '=' to each coord


@torch.no_grad()
def _attention_secret_focus(
    model, probe_in: torch.Tensor, dim: int, nz_idx: list[int]
) -> tuple[float | None, float | None, np.ndarray]:
    """Attention mass placed by '=' onto active secret coordinates across all heads."""
    if not hasattr(model, "cache_all") or not hasattr(model, "blocks"):
        return None, None, np.zeros(dim, dtype=np.float64)
    device = next(model.parameters()).device
    _, cache = run_with_cache(model, probe_in.to(device))
    head_profiles: list[np.ndarray] = []
    for layer in range(len(model.blocks)):
        key = f"blocks.{layer}.attn.hook_attn"
        if key not in cache:
            continue
        # (N, n_heads, seq, seq) -> mean over probes at query '=' and keys 0..dim-1
        attn = cache[key][:, :, -1, :dim].detach().double().cpu().mean(dim=0).numpy()
        for h in range(attn.shape[0]):
            w = attn[h]
            head_profiles.append(w / (float(w.sum()) + 1e-12))
    if not head_profiles:
        return None, None, np.zeros(dim, dtype=np.float64)
    prof = np.stack(head_profiles, axis=0)  # (n_total_heads, dim)
    mean_profile = prof.mean(axis=0)
    if not nz_idx:
        return 0.0, 0.0, mean_profile
    masses = prof[:, nz_idx].sum(axis=1)
    return float(masses.mean()), float(masses.max()), mean_profile


@torch.no_grad()
def _logits_all(model, inputs: torch.Tensor, n_answer_tokens: int, batch_size: int) -> torch.Tensor:
    device = next(model.parameters()).device
    chunks = []
    for i in range(0, len(inputs), batch_size):
        xb = inputs[i : i + batch_size].to(device)
        chunks.append(model(xb, last_token_only=True)[:, -1, :n_answer_tokens].cpu())
    return torch.cat(chunks, dim=0)


@measure("lwe_recovery", version=3, require_basis=False, structure_kinds=("module",))
def lwe_recovery(
    S,
    n_probes: int = 256,
    seed: int = 0,
    batch_size: int = 4096,
) -> LWERecovery:
    """Evaluate LWE noiseless/noisy accuracy, SALSA secret recovery, and W_E alignment."""
    struct = S.ds.structure
    if not isinstance(struct, ModuleStructure):
        raise ValueError(f"lwe_recovery requires ModuleStructure, got {type(struct).__name__}")
    if n_probes <= 0:
        raise ValueError(f"n_probes must be positive, got {n_probes}")

    ds = S.ds
    q, dim = struct.q, struct.dim
    bsz = max(int(batch_size), 1)

    # 1. Dataset accuracy decomposition (noisy vs. noiseless vs. modular ±1/±2)
    preds = _logits_all(S.model, ds.inputs, ds.n_answer_tokens, bsz).argmax(dim=-1)
    labels = ds.labels.cpu()
    noiseless = ds.metadata["noiseless_labels"].cpu()
    tr = ds.train_mask.cpu()
    te = ds.test_mask.cpu()

    train_acc = float((preds[tr] == labels[tr]).float().mean()) if tr.any() else 0.0
    test_acc = float((preds[te] == labels[te]).float().mean()) if te.any() else 0.0
    if te.any():
        te_preds, te_clean = preds[te], noiseless[te]
        test_noiseless_acc = float((te_preds == te_clean).float().mean())
        diff = (te_preds - te_clean) % q
        circ = torch.minimum(diff, q - diff)
        test_w1 = float((circ <= 1).float().mean())
        test_w2 = float((circ <= 2).float().mean())
    else:
        test_noiseless_acc = test_w1 = test_w2 = 0.0

    # 2. Batched SALSA differential secret-recovery attack: hard argmax + soft circular phasor
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base_a = torch.randint(0, q, (n_probes, dim), generator=gen, dtype=torch.long)
    blocks = [base_a]
    for j in range(dim):
        pert = base_a.clone()
        pert[:, j] = (pert[:, j] + 1) % q
        blocks.append(pert)
    probe_a = torch.cat(blocks, dim=0)
    probe_eq = torch.full((len(probe_a), 1), ds.eq_token, dtype=torch.long)
    probe_in = torch.cat([probe_a, probe_eq], dim=1)

    probe_logits = _logits_all(S.model, probe_in, ds.n_answer_tokens, bsz).double()
    probe_out = probe_logits.argmax(dim=-1).view(dim + 1, n_probes)
    y0 = probe_out[0]
    deltas = ((probe_out[1:] - y0[None, :]) % q).numpy()  # (dim, n_probes)

    diff_hist = np.zeros((dim, q), dtype=np.float64)
    recovered_list: list[int] = []
    coord_conf = np.zeros(dim, dtype=np.float64)
    for j in range(dim):
        counts = np.bincount(deltas[j], minlength=q).astype(np.float64)
        hist = counts / n_probes
        diff_hist[j] = hist
        best = int(np.argmax(hist))
        recovered_list.append(best)
        coord_conf[j] = float(hist[best])

    # Soft circular-phasor differential estimator: E_a[z(a + e_j) * conj(z(a))]
    # Remains unbiased even when noise blur sigma > 1 swallows hard-rounded +-1 argmax shifts.
    probs = F.softmax(probe_logits, dim=-1).view(dim + 1, n_probes, q)
    angs = 2.0 * math.pi * torch.arange(q, dtype=torch.float64) / q
    z = (probs * torch.cos(angs)).sum(dim=-1) + 1j * (probs * torch.sin(angs)).sum(dim=-1)
    dz = (z[1:] * z[0:1].conj()).mean(dim=-1)
    soft_recovered = tuple(
        int(round((torch.angle(dz[j]).item() % (2.0 * math.pi)) * q / (2.0 * math.pi))) % q
        for j in range(dim)
    )

    true_secret = struct.secret
    recovered = tuple(recovered_list)
    secret_recovered = recovered == true_secret
    coord_accuracy = float(sum(r == t for r, t in zip(recovered, true_secret, strict=True)) / dim)
    nz_idx = [j for j, t in enumerate(true_secret) if t != 0]
    support_recall = (
        float(sum(recovered[j] == true_secret[j] for j in nz_idx) / len(nz_idx)) if nz_idx else 1.0
    )
    soft_secret_recovered = soft_recovered == true_secret
    soft_coord_accuracy = float(
        sum(r == t for r, t in zip(soft_recovered, true_secret, strict=True)) / dim
    )
    soft_support_recall = (
        float(sum(soft_recovered[j] == true_secret[j] for j in nz_idx) / len(nz_idx))
        if nz_idx
        else 1.0
    )

    # 3. White-box W_E spectral alignment with folded nonzero secret frequencies
    basis, ci = struct.scalar_group().char_basis(device="cpu")
    W_val = S.model.embed.W_E.detach().cpu()[:, :q]
    ce = char_energy(W_val, basis, ci)
    we_spec = ce / (float(ce.sum()) + 1e-30)
    we_top_freq = int(np.argmax(we_spec) + 1)
    we_top_share = float(we_spec[we_top_freq - 1])
    secret_freqs = {min(v % q, q - (v % q)) for v in true_secret if v % q != 0}
    we_secret_share = float(sum(we_spec[k - 1] for k in secret_freqs if 1 <= k <= len(we_spec)))

    # 4. White-box attention focus from '=' onto active secret coordinates
    attn_mean, attn_max, attn_prof = _attention_secret_focus(
        S.model, probe_in[:n_probes], dim, nz_idx
    )

    return LWERecovery(
        q=q,
        dim=dim,
        hamming_weight=struct.hamming_weight,
        sigma=struct.sigma,
        train_acc=train_acc,
        test_acc=test_acc,
        test_noiseless_acc=test_noiseless_acc,
        test_within_1=test_w1,
        test_within_2=test_w2,
        secret_recovered=secret_recovered,
        coord_accuracy=coord_accuracy,
        support_recall=support_recall,
        mean_confidence=float(coord_conf.mean()),
        true_secret=true_secret,
        recovered_secret=recovered,
        soft_secret_recovered=soft_secret_recovered,
        soft_coord_accuracy=soft_coord_accuracy,
        soft_support_recall=soft_support_recall,
        soft_recovered_secret=soft_recovered,
        we_top_freq=we_top_freq,
        we_top_freq_share=we_top_share,
        we_secret_freq_share=we_secret_share,
        attn_secret_mass=attn_mean,
        max_head_secret_mass=attn_max,
        coord_confidence=coord_conf,
        diff_hist=diff_hist,
        we_spectrum=we_spec,
        attn_coord_profile=attn_prof,
    )
