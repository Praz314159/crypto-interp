"""LWE accuracy decomposition, SALSA differential secret recovery, and spectral alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..data import ModuleStructure
from ..interp.metrics import char_energy
from .core import measure


@dataclass
class LWERecovery:
    q: int
    dim: int
    sigma: float
    train_acc: float
    test_acc: float
    test_noiseless_acc: float
    test_within_1: float
    test_within_2: float
    secret_recovered: bool
    coord_accuracy: float
    support_recall: float
    mean_confidence: float
    true_secret: tuple[int, ...]
    recovered_secret: tuple[int, ...]
    we_top_freq: int
    we_top_freq_share: float
    we_secret_freq_share: float
    coord_confidence: np.ndarray  # (dim,)
    diff_hist: np.ndarray  # (dim, q) differential vote fraction per coordinate
    we_spectrum: np.ndarray  # (q // 2,) normalized W_E energy across Z_q frequencies


@torch.no_grad()
def _predict_all(
    model, inputs: torch.Tensor, n_answer_tokens: int, batch_size: int
) -> torch.Tensor:
    device = next(model.parameters()).device
    preds = []
    for i in range(0, len(inputs), batch_size):
        xb = inputs[i : i + batch_size].to(device)
        lg = model(xb, last_token_only=True)[:, -1, :n_answer_tokens]
        preds.append(lg.argmax(dim=-1).cpu())
    return torch.cat(preds, dim=0)


@measure("lwe_recovery", version=1, require_basis=False, structure_kinds=("module",))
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
    preds = _predict_all(S.model, ds.inputs, ds.n_answer_tokens, bsz)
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

    # 2. Batched SALSA differential secret-recovery attack: f(a + e_j) - f(a) mod q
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

    probe_out = _predict_all(S.model, probe_in, ds.n_answer_tokens, bsz).view(dim + 1, n_probes)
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

    true_secret = struct.secret
    recovered = tuple(recovered_list)
    secret_recovered = recovered == true_secret
    coord_accuracy = float(sum(r == t for r, t in zip(recovered, true_secret, strict=True)) / dim)
    nz_idx = [j for j, t in enumerate(true_secret) if t != 0]
    support_recall = (
        float(sum(recovered[j] == true_secret[j] for j in nz_idx) / len(nz_idx)) if nz_idx else 1.0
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

    return LWERecovery(
        q=q,
        dim=dim,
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
        we_top_freq=we_top_freq,
        we_top_freq_share=we_top_share,
        we_secret_freq_share=we_secret_share,
        coord_confidence=coord_conf,
        diff_hist=diff_hist,
        we_spectrum=we_spec,
    )
