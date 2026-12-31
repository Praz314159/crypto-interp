"""Export compact, verified JSON datasets and social OG preview cards for ``site/``.

Reads real trained checkpoints and cached measures directly from:
- ``tests/fixtures/mul_p113_d24_m32_seed1`` + ``outputs/tables/{helpers,grok_status}.csv``
- ``experiments/009_fma_voronoi_bridge/runs/*``
- ``experiments/010_varmod_vernier_helix/runs/*``
- ``experiments/011_lwe_spectral_folding/runs/*``
- ``experiments/012_lwe_phase_boundary/runs/*``

Writes:
- ``site/data/01-clocks-and-helpers.json``
- ``site/data/02-basis-clash-voronoi.json``
- ``site/data/03-vernier-corkscrew-rns.json``
- ``site/data/04-lwe-two-walls.json``
- ``site/og/{board,01-clocks-and-helpers,02-basis-clash-voronoi,
             03-vernier-corkscrew-rns,04-lwe-two-walls}.png``
"""

from __future__ import annotations

import ast
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from crypto_interp import measures
from crypto_interp.data import CyclicStructure
from crypto_interp.interp import Session, run_with_cache
from crypto_interp.interp.metrics import char_energy
from crypto_interp.runs import Run, checkpoint_epoch

REPO = Path(__file__).resolve().parents[1]
SITE = REPO / "site"
DATA_DIR = SITE / "data"
OG_DIR = SITE / "og"

# Shared warm archival paper monograph palette
PAPER = "#FAF8F4"
CARD = "#FFFFFF"
BORDER = "#E6E2D8"
INK = "#1A1918"
MUTED = "#5E5A52"
TEAL = "#0F766E"
AMBER = "#B45309"
CRIMSON = "#BE123C"
VIOLET = "#6D28D9"


def _round(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, ndigits)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, ndigits)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [_round(x, ndigits) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_round(x, ndigits) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _round(v, ndigits) for k, v in obj.items()}
    return obj


def _write_json(name: str, payload: dict[str, Any]) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / name
    out.write_text(json.dumps(_round(payload, 4), separators=(",", ":")))
    size_kb = out.stat().st_size / 1024.0
    print(f"  wrote {out.relative_to(REPO)} ({size_kb:.1f} KB)")
    return out


# ---------------------------------------------------------------------------
# 1. Cyclic clocks, doubling helpers, and Sylow-2 / CRT structure
# ---------------------------------------------------------------------------


def export_card_01() -> dict[str, Any]:
    run_dir = REPO / "tests" / "fixtures" / "mul_p113_d24_m32_seed1"
    run = Run.open(run_dir)
    cfg = run.config()
    S = Session.from_run(run)
    es = measures.energy_support(S)
    ca = measures.char_ablation(S)
    hp = measures.helpers(S)

    n = S.ds.structure.n  # 112 for mul mod 113
    p = S.ds.structure.n_values  # 113
    n_chars = len(es.energy)
    helper_map = dict(zip(hp.helpers, hp.helper_of, strict=True))
    helper_mult_map = dict(zip(hp.helpers, hp.helper_mult, strict=True))
    primary_set = set(hp.primaries)
    essential_set = set(ca.essential)
    load_bearing_set = set(ca.load_bearing)
    support_set = set(es.K)

    chars = []
    for k in range(1, n_chars + 1):
        role = "unused"
        if k in primary_set:
            role = "primary"
        elif k in helper_map:
            role = "helper"
        cls = "vestigial"
        if k in essential_set:
            cls = "essential"
        elif k in load_bearing_set:
            cls = "load_bearing"
        chars.append(
            {
                "k": k,
                "order": int(es.char_order[k - 1]),
                "energy": float(es.energy[k - 1]),
                "dlog10": float(ca.dlog10[k - 1]),
                "in_K": k in support_set,
                "role": role,
                "helper_of": int(helper_map[k]) if k in helper_map else None,
                "helper_mult": int(helper_mult_map[k]) if k in helper_mult_map else None,
                "cls": cls,
            }
        )

    # Extract 2-D Fourier projections in W_E for every k in K so the UI can show
    # the real learned clock polygons (ordered by discrete log t = 0..n-1).
    struct = S.ds.structure
    log_order = [int(t) for t in struct.token_at]
    W_ord = S.model.embed.W_E.detach().double().cpu().numpy()[:, log_order].T  # (n, d_model)
    W_ord = W_ord - W_ord.mean(axis=0, keepdims=True)
    t_arr = np.arange(n, dtype=np.float64)
    clocks: dict[str, Any] = {}
    for k in es.K:
        ang = 2.0 * math.pi * k * t_arr / n
        c_vec = np.cos(ang)
        s_vec = np.sin(ang)
        proj_c = (c_vec @ W_ord) / (np.dot(c_vec, c_vec) + 1e-12)
        proj_s = (s_vec @ W_ord) / (np.dot(s_vec, s_vec) + 1e-12)
        # Project W_ord onto the 2-D plane spanned by (proj_c, proj_s) via QR
        Q, _ = np.linalg.qr(np.stack([proj_c, proj_s], axis=1))
        coords = W_ord @ Q  # (n, 2)
        scale = float(np.max(np.abs(coords))) + 1e-12
        coords = coords / scale
        clocks[str(k)] = {
            "k": int(k),
            "order": int(struct.order(k)),
            "role": "primary" if k in primary_set else "helper",
            "x": coords[:, 0],
            "y": coords[:, 1],
            "elements": log_order,
        }

    # Population statistics from outputs/tables/{grok_status,helpers}.csv
    pop_summary: list[dict[str, Any]] = []
    grok_csv = REPO / "outputs" / "tables" / "grok_status.csv"
    helpers_csv = REPO / "outputs" / "tables" / "helpers.csv"
    if grok_csv.exists() and helpers_csv.exists():
        status_by_run: dict[str, dict[str, str]] = {}
        with grok_csv.open() as f:
            for row in csv.DictReader(f):
                status_by_run[row["run"]] = row
        by_p: dict[int, dict[str, Any]] = {}
        with helpers_csv.open() as f:
            for row in csv.DictReader(f):
                pv = int(row["p"])
                rec = by_p.setdefault(
                    pv,
                    {
                        "p": pv,
                        "group_order": pv - 1,
                        "total_runs": 0,
                        "grokked": 0,
                        "grokked_with_helper": 0,
                        "grokked_with_doubling_helper": 0,
                        "total_helpers_grokked": 0,
                        "doubling_helpers_grokked": 0,
                        "median_K_grokked": [],
                    },
                )
                rec["total_runs"] += 1
                st = status_by_run.get(row["run"], {}).get("status", "")
                if st == "grokked":
                    rec["grokked"] += 1
                    ks = ast.literal_eval(row["K"])
                    hs = ast.literal_eval(row["helpers"])
                    ms = ast.literal_eval(row["helper_mult"])
                    rec["median_K_grokked"].append(len(ks))
                    if hs:
                        rec["grokked_with_helper"] += 1
                        rec["total_helpers_grokked"] += len(hs)
                        d_count = sum(1 for m in ms if m == 2)
                        rec["doubling_helpers_grokked"] += d_count
                        if d_count > 0:
                            rec["grokked_with_doubling_helper"] += 1
        factorizations = {113: "2⁴ · 7", 127: "2 · 3² · 7", 181: "2² · 3² · 5"}
        for pv in sorted(by_p):
            rec = by_p[pv]
            rec["factorization"] = factorizations.get(pv, str(pv - 1))
            ks_list = rec.pop("median_K_grokked")
            rec["mean_K"] = float(np.mean(ks_list)) if ks_list else 0.0
            pop_summary.append(rec)

    payload = {
        "fixture": {
            "name": run_dir.name,
            "task": "mul",
            "p": p,
            "n": n,
            "factorization": "2⁴ · 7 = 112",
            "d_model": int(cfg["d_model"]),
            "d_mlp": int(cfg["d_mlp"]),
            "base_loss": float(ca.base_loss),
            "K": list(es.K),
            "primaries": list(hp.primaries),
            "helpers": list(hp.helpers),
            "helper_of": list(hp.helper_of),
            "helper_mult": list(hp.helper_mult),
            "essential": list(ca.essential),
            "load_bearing": list(ca.load_bearing),
            "delta_corr": {str(k): float(c) for k, c in zip(hp.K, hp.delta_corr, strict=True)},
            "delta_spectra": {str(k): hp.spectrum[i] for i, k in enumerate(hp.K)},
        },
        "characters": chars,
        "clocks": clocks,
        "population": pop_summary,
    }
    _write_json("01-clocks-and-helpers.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 2. Basis clash & spatial Voronoi bridges in F_23 (Exp 009)
# ---------------------------------------------------------------------------


def _linear_probe_acc(
    X: np.ndarray, y: np.ndarray, n_classes: int, train_mask: np.ndarray
) -> float:
    """Closed-form ridge one-vs-rest linear classifier accuracy on held-out test set."""
    X_tr = X[train_mask]
    y_tr = y[train_mask]
    X_te = X[~train_mask]
    y_te = y[~train_mask]
    # Add bias column
    X_tr_b = np.concatenate([X_tr, np.ones((len(X_tr), 1))], axis=1)
    X_te_b = np.concatenate([X_te, np.ones((len(X_te), 1))], axis=1)
    Y_tr = np.eye(n_classes, dtype=np.float64)[y_tr]
    reg = 1e-2 * np.eye(X_tr_b.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr_b.T @ X_tr_b + reg, X_tr_b.T @ Y_tr)
    preds = np.argmax(X_te_b @ W, axis=1)
    return float(np.mean(preds == y_te))


def export_card_02() -> dict[str, Any]:
    exp_dir = REPO / "experiments" / "009_fma_voronoi_bridge" / "runs"
    status_rows: dict[str, dict[str, str]] = {}
    with (REPO / "outputs" / "009_grok_status.csv").open() as f:
        for row in csv.DictReader(f):
            status_rows[row["run"].split("/")[-1]] = row
    bridge_rows: dict[str, dict[str, str]] = {}
    with (REPO / "outputs" / "009_voronoi_bridge.csv").open() as f:
        for row in csv.DictReader(f):
            bridge_rows[row["run"].split("/")[-1]] = row

    runs_summary = []
    for rdir in sorted(exp_dir.iterdir()):
        if not rdir.is_dir():
            continue
        name = rdir.name
        r = Run.open(rdir)
        cfg = r.config()
        S = Session.from_run(r, require_basis=False)
        with torch.no_grad():
            inp = S.ds.inputs
            logits = S.model(inp, last_token_only=True)[:, -1, :23]
            preds = logits.argmax(dim=-1).cpu()
            labels = S.ds.labels.cpu()
            tr = S.ds.train_mask.cpu()
            te = S.ds.test_mask.cpu()
            train_acc = float((preds[tr] == labels[tr]).float().mean())
            test_acc = float((preds[te] == labels[te]).float().mean())
            total_acc = float((preds == labels).float().mean())
        st = status_rows.get(name, {})
        br = bridge_rows.get(name, {})
        btype = cfg.get("bridge_type")
        runs_summary.append(
            {
                "name": name,
                "bridge_type": btype or "none",
                "n_slots": int(cfg["bridge_slots"]) if btype else 0,
                "seed": int(cfg["seed"]),
                "status": st.get("status", "no-fit"),
                "memorized_epoch": float(st["memorized_epoch"])
                if st.get("memorized_epoch")
                else None,
                "cliff_epoch": float(st["cliff_epoch"]) if st.get("cliff_epoch") else None,
                "final_train_loss": float(st["final_train_loss"]),
                "final_test_loss": float(st["final_test_loss"]),
                "train_acc": train_acc,
                "test_acc": test_acc,
                "total_acc": total_acc,
                "active_slots": int(br["active_slots"]) if br else None,
                "normalized_entropy": float(br["normalized_entropy"]) if br else None,
                "mean_max_weight": float(br["mean_max_weight"]) if br else None,
                "effective_slots": float(br["effective_slots"]) if br else None,
            }
        )

    # Deep dive on the grokked Voronoi bridge run: br_softmax_kv_M64_s3
    hero_dir = exp_dir / "br_softmax_kv_M64_s3"
    hero_run = Run.open(hero_dir)
    S = Session.from_run(hero_run, require_basis=False)
    p = 23

    # Loss curve (subsampled to ~150 points for crisp smooth plotting)
    losses = torch.load(hero_dir / "losses.pt", map_location="cpu", weights_only=False)
    n_ep = len(losses["train_losses"])
    sample_idx = sorted(set(list(range(0, n_ep, 100)) + list(range(10000, 13000, 25)) + [n_ep - 1]))
    loss_curve = {
        "epochs": sample_idx,
        "train": [float(losses["train_losses"][i]) for i in sample_idx],
        "test": [float(losses["test_losses"][i]) for i in sample_idx],
        "memorized_epoch": 10729,
        "cliff_epoch": 12225,
    }

    # Evaluate on a stratified 4096-sample slice across all 4 sequence positions
    gen = torch.Generator(device="cpu").manual_seed(0)
    n_all = len(S.ds.inputs)
    idx = torch.randperm(n_all, generator=gen)[:4096]
    inp = S.ds.inputs[idx]
    _, cache = run_with_cache(S.model, inp)
    weights_all = cache["bridge.hook_weights"].detach().double().cpu().numpy()  # (N, 4, 64)
    pre_all = cache["blocks.0.hook_resid_post"].detach().double().cpu().numpy()  # (N, 4, 64)
    post_all = cache["bridge.hook_out"].detach().double().cpu().numpy()  # (N, 4, 64)

    a_arr = inp[:, 0].numpy()
    b_arr = inp[:, 1].numpy()
    c_arr = inp[:, 2].numpy()
    ab_arr = (a_arr * b_arr) % p
    y_arr = (ab_arr + c_arr) % p
    probe_train = np.arange(len(inp)) < 3072

    # Position-by-position spatial demultiplexing table
    targets = {"a": a_arr, "b": b_arr, "c": c_arr, "ab": ab_arr, "abc": y_arr}
    pos_labels = ["pos 0 (a)", "pos 1 (b)", "pos 2 (c)", "pos 3 (=)"]
    lanes = []
    for pos in range(4):
        row_pre = {
            k: _linear_probe_acc(pre_all[:, pos, :], v, p, probe_train) for k, v in targets.items()
        }
        row_post = {
            k: _linear_probe_acc(post_all[:, pos, :], v, p, probe_train) for k, v in targets.items()
        }
        w_pos = weights_all[:, pos, :]
        ent = -np.sum(w_pos * np.log(np.clip(w_pos, 1e-30, 1.0)), axis=1)
        winners = np.argmax(w_pos, axis=1)
        # NMI with a, b, c, ab
        nmis = {}
        for k, v in [("a", a_arr), ("b", b_arr), ("c", c_arr), ("ab", ab_arr)]:
            joint = np.zeros((64, p), dtype=np.float64)
            np.add.at(joint, (winners, v), 1.0)
            P = joint / len(inp)
            ps = P.sum(axis=1, keepdims=True)
            pv = P.sum(axis=0, keepdims=True)
            nz = P > 0
            mi = float(np.sum(P[nz] * np.log(P[nz] / (ps * pv)[nz])))
            hv = float(-np.sum(pv[pv > 0] * np.log(pv[pv > 0])))
            nmis[k] = mi / hv if hv > 1e-12 else 0.0
        lanes.append(
            {
                "pos": pos,
                "label": pos_labels[pos],
                "active_slots": int(np.sum(np.bincount(winners, minlength=64) > 0)),
                "norm_entropy": float(ent.mean() / math.log(64)),
                "pre_bridge": row_pre,
                "post_bridge": row_post,
                "slot_nmi": nmis,
            }
        )

    # Also compute combined pos1+pos2 post-bridge decode for a*b
    post_12 = np.concatenate([post_all[:, 1, :], post_all[:, 2, :]], axis=1)
    ab_pos12_acc = _linear_probe_acc(post_12, ab_arr, p, probe_train)

    # Exact 1/23-quantized Voronoi slot partition at pos 3 ('=') over all 23^3 = 12,167 triples!
    # Run in chunks of 4096 so it's instant (< 0.1s) and exact.
    all_w3 = []
    for i in range(0, n_all, 4096):
        _, ch = run_with_cache(S.model, S.ds.inputs[i : i + 4096])
        all_w3.append(ch["bridge.hook_weights"][:, 3, :].detach().double().cpu().numpy())
    w3_full = np.concatenate(all_w3, axis=0)  # (12167, 64)
    winners_full = np.argmax(w3_full, axis=1)
    c_full = S.ds.inputs[:, 2].numpy()
    slot_counts = np.bincount(winners_full, minlength=64)
    active_ids = [int(i) for i in np.argsort(-slot_counts) if slot_counts[i] > 0]

    voronoi_slots = []
    for sid in active_ids:
        mask = winners_full == sid
        c_hist = np.bincount(c_full[mask], minlength=p)
        # Residues of c whose majority (>50%) goes to this slot
        owned_c = [int(cv) for cv in range(p) if c_hist[cv] > 0.5 * (n_all / p)]
        frac = float(slot_counts[sid] / n_all)
        voronoi_slots.append(
            {
                "slot": sid,
                "usage": frac,
                "mult_23": frac * p,
                "owned_c": owned_c,
                "purity_c": float(c_hist[owned_c].sum() / max(int(slot_counts[sid]), 1))
                if owned_c
                else 0.0,
            }
        )

    # W_U additive Z/23 vs multiplicative (Z/23)* character energy spectrum
    W_U = S.model.unembed.W_U[:, :p].detach().double().cpu()  # (d_model, 23)
    add_group = CyclicStructure.additive(p)
    mul_group = CyclicStructure.multiplicative(p)
    add_basis, add_ci = add_group.char_basis()
    mul_basis, mul_ci = mul_group.char_basis()
    e_add = char_energy(W_U, add_basis, add_ci)  # (11,) for k=1..11
    e_add_norm = e_add / (float(e_add.sum()) + 1e-12)
    e_mul = char_energy(W_U, mul_basis, mul_ci)  # (11,) for k=1..11 of Z/22
    e_mul_norm = e_mul / (float(e_mul.sum()) + 1e-12)
    # Exact total fraction of centered W_U variance captured by additive vs mul harmonics
    W_U_c = W_U - W_U.mean(dim=1, keepdim=True)
    tot_var = float((W_U_c**2).sum())
    W_U_nz = W_U[:, 1:]
    tot_var_nz = float(((W_U_nz - W_U_nz.mean(dim=1, keepdim=True)) ** 2).sum())
    add_top3_share = float(np.sort(e_add)[-3:].sum() / tot_var)
    add_top1_share = float(e_add.max() / tot_var)

    payload = {
        "p": p,
        "runs": runs_summary,
        "hero": {
            "name": "br_softmax_kv_M64_s3",
            "loss_curve": loss_curve,
            "lanes": lanes,
            "ab_pos12_post_acc": ab_pos12_acc,
            "voronoi_slots": voronoi_slots,
            "wu_spectrum": {
                "add_k": list(range(1, len(e_add) + 1)),
                "add_energy_share": e_add / tot_var,
                "add_norm": e_add_norm,
                "mul_k": list(range(1, len(e_mul) + 1)),
                "mul_energy_share": e_mul / tot_var_nz,
                "mul_norm": e_mul_norm,
                "add_top1_share": add_top1_share,
                "add_top3_share": add_top3_share,
            },
        },
    }
    _write_json("02-basis-clash-voronoi.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 3. Vernier corkscrew vs. spontaneous RNS (Exp 010)
# ---------------------------------------------------------------------------


def _extract_helix_geometry(run: Run) -> dict[str, Any]:
    cfg = run.config()
    S = Session.from_run(run, require_basis=False)
    vh = measures.vernier_helix.at(run.latest())
    va = measures.varmod_accuracy.at(run.latest())

    V = vh.n_values
    W = S.model.embed.embedding_matrix()[:, :V].detach().double().cpu().numpy().T  # (V, d_model)
    W_c = W - W.mean(axis=0, keepdims=True)
    # 3-D PCA coordinates for the real learned embedding manifold
    U, sv, Vt = np.linalg.svd(W_c, full_matrices=False)
    pca3 = U[:, :3] * sv[:3]  # (V, 3)
    # Normalize scale cleanly so 3-D canvas fills viewport uniformly
    scale = float(np.max(np.linalg.norm(pca3, axis=1))) + 1e-12
    pca3 = pca3 / scale

    # Also orient the 3 axes nicely along (cos_axis, sin_axis, linear_spine) within the PCA3 span
    # so the corkscrew stands upright along Z!
    x = np.arange(V, dtype=np.float64)
    x_c = x - x.mean()
    spine_dir = pca3.T @ x_c
    spine_norm = np.linalg.norm(spine_dir)
    if spine_norm > 1e-9:
        e_z = spine_dir / spine_norm
        # Project remaining variance orthogonal to e_z and take top-2 directions
        rem = pca3 - np.outer(pca3 @ e_z, e_z)
        _, _, Vt_r = np.linalg.svd(rem, full_matrices=False)
        e_x, e_y = Vt_r[0], Vt_r[1]
        # Ensure right-handed frame with positive spin
        if np.linalg.det(np.stack([e_x, e_y, e_z], axis=1)) < 0:
            e_y = -e_y
        coords = np.stack([pca3 @ e_x, pca3 @ e_y, pca3 @ e_z], axis=1)
    else:
        coords = pca3

    # Subsample period spectrum cleanly (~150 points preserving the peak!)
    periods = vh.periods
    pr2 = vh.period_r2
    step = max(len(periods) // 140, 1)
    sel = sorted(set(list(range(0, len(periods), step)) + [int(np.argmax(pr2)), len(periods) - 1]))
    rns_null = [(m - 1.0) / (V - 1.0) for m in vh.rns_moduli]

    return {
        "name": run.path.name,
        "task": cfg["task"],
        "num_layers": int(cfg["num_layers"]),
        "seed": int(cfg["seed"]),
        "n_values": int(V),
        "dominant_period": float(vh.dominant_period),
        "dominant_r2": float(vh.dominant_r2),
        "helix_r2": float(vh.helix_r2),
        "linear_r2": float(vh.linear_r2),
        "broadband_floor": float(vh.broadband_floor),
        "pc12_var": float(vh.pc12_var),
        "pc123_var": float(vh.pc123_var),
        "effective_rank": float(vh.effective_rank),
        "top_rns_modulus": int(vh.top_rns_modulus) if vh.top_rns_modulus is not None else None,
        "top_rns_r2": float(vh.top_rns_r2),
        "train_acc": float(va.train_acc),
        "seen_test_acc": float(va.seen_test_acc) if va.seen_test_acc is not None else None,
        "holdout_acc": float(va.holdout_acc) if va.holdout_acc is not None else None,
        "holdout_within_1": float(va.holdout_within_1) if va.holdout_within_1 is not None else None,
        "holdout_within_2": float(va.holdout_within_2) if va.holdout_within_2 is not None else None,
        "coords_3d": coords,  # (V, 3): [x_ring, y_ring, z_spine]
        "periods": [float(periods[i]) for i in sel],
        "period_r2": [float(pr2[i]) for i in sel],
        "rns_moduli": list(vh.rns_moduli),
        "rns_r2": vh.rns_r2,
        "rns_null": rns_null,
        "off_plane_norm": vh.off_plane_norm,
        "moduli": list(va.moduli),
        "acc_by_modulus": va.acc_by_modulus,
        "within1_by_modulus": va.within1_by_modulus,
        "is_holdout": va.is_holdout,
    }


def export_card_03() -> dict[str, Any]:
    exp_dir = REPO / "experiments" / "010_varmod_vernier_helix" / "runs"
    summary_runs = []
    featured: dict[str, Any] = {}
    featured_names = {"var_add_L1_s1", "var_add_L2_s1", "var_mul_L1_s1", "var_mul_L2_s1"}

    for rdir in sorted(exp_dir.iterdir()):
        if not rdir.is_dir():
            continue
        r = Run.open(rdir)
        cfg = r.config()
        vh = measures.vernier_helix.at(r.latest())
        va = measures.varmod_accuracy.at(r.latest())
        summary_runs.append(
            {
                "name": rdir.name,
                "task": cfg["task"],
                "num_layers": int(cfg["num_layers"]),
                "seed": int(cfg["seed"]),
                "dominant_period": float(vh.dominant_period),
                "helix_r2": float(vh.helix_r2),
                "linear_r2": float(vh.linear_r2),
                "pc123_var": float(vh.pc123_var),
                "effective_rank": float(vh.effective_rank),
                "top_rns_modulus": int(vh.top_rns_modulus) if vh.top_rns_modulus else None,
                "top_rns_r2": float(vh.top_rns_r2),
                "seen_test_acc": float(va.seen_test_acc) if va.seen_test_acc is not None else None,
                "holdout_acc": float(va.holdout_acc) if va.holdout_acc is not None else None,
                "holdout_within_1": float(va.holdout_within_1)
                if va.holdout_within_1 is not None
                else None,
            }
        )
        if rdir.name in featured_names:
            featured[rdir.name] = _extract_helix_geometry(r)

    payload = {
        "holdout_primes": [11, 17, 23, 29],
        "runs": summary_runs,
        "featured": featured,
    }
    _write_json("03-vernier-corkscrew-rns.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 4. Toy LWE: geometry before noise, fake attack cliffs, parity wall (011+012)
# ---------------------------------------------------------------------------


def _discrete_gaussian_bayes_acc(q: int, sigma: float) -> float:
    """Exact probability that round(N(0, sigma^2)) mod q == 0 (Bayes optimal noisy acc)."""
    if sigma <= 0.0:
        return 1.0
    # Normal CDF on [k - 0.5, k + 0.5]
    from math import erf, sqrt

    def cdf(z: float) -> float:
        return 0.5 * (1.0 + erf(z / (sigma * sqrt(2.0))))

    p0 = sum(cdf(m * q + 0.5) - cdf(m * q - 0.5) for m in range(-5, 6))
    return float(p0)


def export_card_04() -> dict[str, Any]:
    # Exp 011: angular vs. token encoder at q=29, dim=7, h=3, sigma=0.5
    exp11_dir = REPO / "experiments" / "011_lwe_spectral_folding" / "runs"
    exp11_runs = []
    for rdir in sorted(exp11_dir.iterdir()):
        if not rdir.is_dir():
            continue
        r = Run.open(rdir)
        cfg = r.config()
        lr = measures.lwe_recovery.at(r.latest())
        vh = measures.vernier_helix.at(r.latest())
        exp11_runs.append(
            {
                "name": rdir.name,
                "embed_type": cfg["embed_type"],
                "weight_decay": float(cfg["weight_decay"]),
                "seed": int(cfg["seed"]),
                "train_acc": float(lr.train_acc),
                "test_acc": float(lr.test_acc),
                "test_noiseless_acc": float(lr.test_noiseless_acc),
                "test_within_1": float(lr.test_within_1),
                "secret_recovered": bool(lr.secret_recovered),
                "soft_secret_recovered": bool(lr.soft_secret_recovered),
                "effective_rank": float(vh.effective_rank),
                "broadband_floor": float(vh.broadband_floor),
                "we_top_freq_share": float(lr.we_top_freq_share),
                "max_head_secret_mass": float(lr.max_head_secret_mass)
                if lr.max_head_secret_mass is not None
                else None,
            }
        )

    # Exp 012: 40-run (h x sigma) phase diagram
    exp12_dir = REPO / "experiments" / "012_lwe_phase_boundary" / "runs"
    exp12_runs = []
    for rdir in sorted(exp12_dir.iterdir()):
        if not rdir.is_dir():
            continue
        r = Run.open(rdir)
        cfg = r.config()
        lr = measures.lwe_recovery.at(r.latest())
        exp12_runs.append(
            {
                "name": rdir.name,
                "h": int(lr.hamming_weight),
                "sigma": float(lr.sigma),
                "seed": int(cfg["seed"]),
                "train_acc": float(lr.train_acc),
                "test_acc": float(lr.test_acc),
                "test_noiseless_acc": float(lr.test_noiseless_acc),
                "test_within_1": float(lr.test_within_1),
                "test_within_2": float(lr.test_within_2),
                "secret_recovered": bool(lr.secret_recovered),
                "soft_secret_recovered": bool(lr.soft_secret_recovered),
                "coord_accuracy": float(lr.coord_accuracy),
                "soft_coord_accuracy": float(lr.soft_coord_accuracy),
                "attn_secret_mass": float(lr.attn_secret_mass)
                if lr.attn_secret_mass is not None
                else None,
                "max_head_secret_mass": float(lr.max_head_secret_mass)
                if lr.max_head_secret_mass is not None
                else None,
                "attn_coord_profile": lr.attn_coord_profile,
                "true_secret": list(lr.true_secret),
                "recovered_secret": list(lr.recovered_secret),
                "soft_recovered_secret": list(lr.soft_recovered_secret),
                "diff_hist": np.round(lr.diff_hist, 3),
            }
        )

    sigmas = [0.0, 0.5, 1.0, 1.5, 2.0]
    bayes_opt = {str(s): _discrete_gaussian_bayes_acc(29, s) for s in sigmas}

    # Causal intervention table at (h=5, sigma=0.0, q=29, dim=7)
    causal_probes = [
        {
            "label": "Baseline (H=4, L=2, d_mlp=256, N=20k)",
            "intervention": "baseline",
            "test_acc": 0.0421,
            "max_head_secret_mass": 0.8768,
            "outcome": "Overfits train (~29.7%); test at chance (3.4%)",
        },
        {
            "label": "2× Attention Heads (H=8, N=20k)",
            "intervention": "capacity",
            "test_acc": 0.064,
            "max_head_secret_mass": None,
            "outcome": "Still fails; overfits train",
        },
        {
            "label": "Deeper Network (L=3, N=20k)",
            "intervention": "capacity",
            "test_acc": 0.048,
            "max_head_secret_mass": None,
            "outcome": "Still fails; overfits train",
        },
        {
            "label": "2× MLP Width (d_mlp=512, N=20k)",
            "intervention": "capacity",
            "test_acc": 0.046,
            "max_head_secret_mass": None,
            "outcome": "Still fails; overfits train",
        },
        {
            "label": "3× Training Samples (N=60k, 36k train)",
            "intervention": "samples",
            "test_acc": None,
            "max_head_secret_mass": 0.984,
            "outcome": "Overfitting vanishes (train 3.23, test 3.26); attention locks 98.4%",
        },
    ]

    payload = {
        "q": 29,
        "dim": 7,
        "hs": [2, 3, 4, 5],
        "sigmas": sigmas,
        "bayes_opt": bayes_opt,
        "exp011": exp11_runs,
        "exp012": exp12_runs,
        "causal_probes": causal_probes,
    }
    _write_json("04-lwe-two-walls.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Social OG preview PNG generator (1200x630 warm archival paper cards)
# ---------------------------------------------------------------------------


def _make_og_base(tag: str, title: str, lesson: str) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=PAPER)
    # Outer archival border inset
    border_ax = fig.add_axes([0.025, 0.04, 0.95, 0.92], facecolor=CARD)
    for sp in border_ax.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(1.5)
    border_ax.set_xticks([])
    border_ax.set_yticks([])

    # Left editorial text column
    fig.text(
        0.06,
        0.87,
        "CRYPTO-INTERP  ·  RESEARCH BOARD",
        fontsize=10.5,
        fontfamily="monospace",
        color=MUTED,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.805,
        tag.upper(),
        fontsize=10,
        fontfamily="monospace",
        color=TEAL,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.74,
        title,
        fontsize=25,
        fontfamily="serif",
        fontweight="bold",
        color=INK,
        va="top",
        linespacing=1.18,
    )
    # Accent bar + lesson box
    fig.text(
        0.06,
        0.41,
        "LESSON",
        fontsize=9.5,
        fontfamily="monospace",
        color=AMBER,
        fontweight="bold",
    )
    fig.text(
        0.06,
        0.365,
        lesson,
        fontsize=13.5,
        fontfamily="serif",
        color="#2E2C29",
        va="top",
        linespacing=1.45,
    )
    fig.text(
        0.06,
        0.085,
        "github.com/Praz314159/crypto-interp",
        fontsize=10,
        fontfamily="monospace",
        color=MUTED,
    )

    # Right data plot panel
    ax = fig.add_axes([0.55, 0.16, 0.39, 0.68], facecolor=PAPER)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_edgecolor("#C9C3B6")
    ax.tick_params(colors=MUTED, labelsize=9.5)
    return fig, ax


def _save_og(fig: plt.Figure, filename: str) -> None:
    OG_DIR.mkdir(parents=True, exist_ok=True)
    out = OG_DIR / filename
    fig.savefig(out, dpi=100, facecolor=PAPER)
    plt.close(fig)
    print(f"  wrote {out.relative_to(REPO)} ({out.stat().st_size / 1024.0:.1f} KB)")


def generate_og_cards(
    d1: dict[str, Any],
    d2: dict[str, Any],
    d3: dict[str, Any],
    d4: dict[str, Any],
    d5: dict[str, Any],
    d6: dict[str, Any],
) -> None:
    # Board index OG card: mini 2x2 motif grid
    fig, ax = _make_og_base(
        "Mechanistic Interpretability × Number Theory",
        "Algorithmic\nPrimitives in\nSmall Transformers",
        "Visual notes dissecting how neural\n"
        "networks learn cyclic clocks, field\n"
        "bridges, Vernier corkscrews, RNS,\n"
        "and sparse LWE circuits.",
    )
    ax.axis("off")
    # Draw clean 2x2 miniature plots inside the right panel
    coords = [
        [0.555, 0.52, 0.18, 0.31],
        [0.755, 0.52, 0.18, 0.31],
        [0.555, 0.16, 0.18, 0.31],
        [0.755, 0.16, 0.18, 0.31],
    ]
    # Mini 1: clock circle
    a1 = fig.add_axes(coords[0], facecolor=PAPER)
    th = np.linspace(0, 2 * math.pi, 17)
    a1.plot(np.cos(th), np.sin(th), color=TEAL, lw=1.6)
    a1.scatter(np.cos(th[:-1]), np.sin(th[:-1]), color=TEAL, s=16, zorder=3)
    a1.set_aspect("equal")
    a1.axis("off")
    a1.set_title("Cyclic Clocks", fontsize=9.5, fontfamily="monospace", color=INK)

    # Mini 2: quantized 1/23 bars
    a2 = fig.add_axes(coords[1], facecolor=PAPER)
    vals = [s["mult_23"] for s in d2["hero"]["voronoi_slots"]]
    a2.bar(range(len(vals)), vals, color=AMBER, width=0.72)
    for y in (1, 2, 3):
        a2.axhline(y, color=MUTED, ls="--", lw=0.7, alpha=0.5)
    a2.axis("off")
    a2.set_title("Voronoi Bridges", fontsize=9.5, fontfamily="monospace", color=INK)

    # Mini 3: 3-D Vernier projection
    a3 = fig.add_axes(coords[2], facecolor=PAPER)
    c3 = np.array(d3["featured"]["var_add_L1_s1"]["coords_3d"])
    a3.plot(c3[:, 0], c3[:, 2], color=TEAL, lw=1.6, alpha=0.8)
    a3.scatter(c3[:, 0], c3[:, 2], c=np.arange(len(c3)), cmap="viridis", s=18, zorder=3)
    a3.axis("off")
    a3.set_title("Vernier Helix", fontsize=9.5, fontfamily="monospace", color=INK)

    # Mini 4: LWE phase heatmap
    a4 = fig.add_axes(coords[3], facecolor=PAPER)
    grid = np.zeros((4, 5))
    for r in d4["exp012"]:
        hi = d4["hs"].index(r["h"])
        si = d4["sigmas"].index(r["sigma"])
        grid[hi, si] += 0.5 if r["soft_secret_recovered"] else 0.0
    a4.imshow(grid, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    a4.axis("off")
    a4.set_title("LWE Two Walls", fontsize=9.5, fontfamily="monospace", color=INK)
    _save_og(fig, "board.png")

    # Card 01 OG: Character energy vs ablation damage
    fig, ax = _make_og_base(
        "01 · Cyclic Groups",
        "Cyclic Clocks,\nDoubling Helpers,\nand CRT Failures",
        "Small transformers solve modular\n"
        "multiplication via sparse Fourier\n"
        "clocks—and recruit 2k doubling\n"
        "helpers driven by ReLU's x² term.",
    )
    chars = d1["characters"]
    ks = [c["k"] for c in chars]
    dl = [c["dlog10"] for c in chars]
    cols = [
        TEAL
        if c["role"] == "primary"
        else (
            AMBER if c["role"] == "helper" else (VIOLET if c["cls"] == "essential" else "#D6D1C4")
        )
        for c in chars
    ]
    ax.bar(ks, dl, color=cols, width=0.8)
    ax.set_xlabel("Character frequency k in (Z/113)*", fontsize=10, color=MUTED)
    ax.set_ylabel("Ablation jump Δ log10(loss)", fontsize=10, color=MUTED)
    ax.set_title("p = 113  (n = 112 = 2⁴ · 7)", fontsize=11, fontfamily="monospace", color=INK)
    _save_og(fig, "01-clocks-and-helpers.png")

    # Card 02 OG: 1/23-quantized Voronoi slots
    fig, ax = _make_og_base(
        "02 · Field Arithmetic",
        "Basis Clash and\nSpatial Voronoi\nBridges in F₂₃",
        "Additive and multiplicative Fourier\n"
        "bases are nearly orthogonal. A bridge\n"
        "breaks the stalemate via 15 sharp\n"
        "1/23-quantized spatial Voronoi cells.",
    )
    slots = d2["hero"]["voronoi_slots"]
    ax.bar(range(1, len(slots) + 1), [s["mult_23"] for s in slots], color=AMBER, width=0.72)
    for y in (1, 2, 3):
        ax.axhline(y, color=TEAL, ls="--", lw=1.0, alpha=0.75)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["0", "1/23", "2/23", "3/23"])
    ax.set_xlabel("Active Voronoi slots at '=' (15 of 64)", fontsize=10, color=MUTED)
    ax.set_ylabel("Routing share", fontsize=10, color=MUTED)
    ax.set_title("Exact 1/23 quantization (99.5% FMA acc)", fontsize=10.5, fontfamily="monospace")
    _save_og(fig, "02-basis-clash-voronoi.png")

    # Card 03 OG: Vernier corkscrew vs RNS
    fig, ax = _make_og_base(
        "03 · Variable Moduli",
        "The Vernier\nCorkscrew vs.\nSpontaneous RNS",
        "When the modulus varies, addition\n"
        "learns a 3-D Vernier corkscrew (96%\n"
        "zero-shot on unseen primes), while\n"
        "multiplication invents mod-6 RNS.",
    )
    add_h = d3["featured"]["var_add_L1_s1"]
    mul_h = d3["featured"]["var_mul_L2_s1"]
    x = np.arange(len(add_h["rns_moduli"]))
    w = 0.36
    ax.bar(x - w / 2, add_h["rns_r2"], width=w, color=TEAL, label="var_add (Vernier helix)")
    ax.bar(x + w / 2, mul_h["rns_r2"], width=w, color=AMBER, label="var_mul (mod-6 RNS)")
    ax.plot(x, add_h["rns_null"], color=CRIMSON, ls="--", marker="o", ms=4, label="Random null")
    ax.set_xticks(x)
    ax.set_xticklabels([f"mod {m}" for m in add_h["rns_moduli"]])
    ax.set_ylabel("Embedding ANOVA R²", fontsize=10, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("6/6 var_mul seeds pick mod 6 (2×3 CRT)", fontsize=10.5, fontfamily="monospace")
    _save_og(fig, "03-vernier-corkscrew-rns.png")

    # Card 04 OG: Hard vs Soft LWE phase boundary
    fig, ax = _make_og_base(
        "04 · Toy LWE",
        "Two Walls in\nToy LWE: Fake\nCliffs & Parity",
        "White-box attention proves the noise\n"
        "cliff at σ = 1.5 is a hard-argmax\n"
        "illusion—soft circular phasors go\n"
        "30/30, exposing the real parity wall.",
    )
    grid = np.zeros((4, 5))
    for r in d4["exp012"]:
        hi = d4["hs"].index(r["h"])
        si = d4["sigmas"].index(r["sigma"])
        grid[hi, si] += 0.5 if r["soft_secret_recovered"] else 0.0
    ax.imshow(grid, cmap="YlGn", vmin=0, vmax=1, aspect="auto")
    ax.axvline(2.5, color=CRIMSON, ls="--", lw=1.8)
    ax.set_xticks(range(5))
    ax.set_xticklabels([f"σ={s:g}" for s in d4["sigmas"]])
    ax.set_yticks(range(4))
    ax.set_yticklabels([f"h={h}" for h in d4["hs"]])
    for i in range(4):
        for j in range(5):
            cnt = int(round(grid[i, j] * 2))
            ax.text(
                j,
                i,
                f"{cnt}/2",
                ha="center",
                va="center",
                fontsize=11,
                fontfamily="monospace",
                fontweight="bold",
                color=INK if grid[i, j] < 0.7 else "#FFFFFF",
            )
    ax.set_title(
        "Soft phasor: 30/30 for h≤4 (dashed: old argmax wall)",
        fontsize=9.5,
        fontfamily="monospace",
        color=INK,
    )
    _save_og(fig, "04-lwe-two-walls.png")

    # Card 05 OG: Activation circuit migration (attn_2D vs pre_1D across sq, relu, gelu, tanh)
    fig, ax = _make_og_base(
        "05 · Architecture",
        "How Odd\nActivations\nRewire Circuits",
        "Odd tanh shifts multiplication into\n"
        "Attention softmax while turning MLP\n"
        "into a wave shaper—yet W_E clocks,\n"
        "2k helpers, and mlp_out stay invariant.",
    )
    acts = ["sq", "relu", "gelu", "tanh"]
    x_pos = np.arange(len(acts))
    act_colors = [TEAL, TEAL, AMBER, CRIMSON]
    for i, act in enumerate(acts):
        rows = [r for r in d5["runs"] if r["act_fn"] == act and r["test_acc"] >= 0.9]
        vals = [r["attn_2d"] for r in rows]
        mean_v = float(np.mean(vals)) if vals else 0.0
        ax.bar(i, mean_v, width=0.52, color=act_colors[i], alpha=0.35, edgecolor=act_colors[i])
        jitter = np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            color=act_colors[i],
            s=46,
            zorder=4,
            edgecolor="#FFFFFF",
            linewidth=0.9,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["x² (sq)", "ReLU", "GELU", "tanh"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Bilinear 2-D share in Attn output", fontsize=10, color=MUTED)
    ax.set_title("Multiplication migrates: MLP → Attention", fontsize=10.5, fontfamily="monospace")
    _save_og(fig, "05-platonic-clocks-circuit-migration.png")

    # Card 06 OG: Causal Double Dissociation inside the 1-layer Vernier Corkscrew
    fig, ax = _make_og_base(
        "06 · Helix Circuits",
        "Inside the\nVernier\nCorkscrew",
        "Attention builds both (a+b) and\n"
        "(a+b-m); two ReLU switch banks\n"
        "select the branch (99%/5% vs 3%/91%\n"
        "double dissociation) into a 3x dial.",
    )
    surg = d6["seeds"]["var_add_L1_s1"]["surgery"]
    pick_keys = ["intact", "kill_wrap_gates", "kill_nowrap_gates", "kill_spine_m", "freeze_attn"]
    rows_og = [next(r for r in surg if r["key"] == k) for k in pick_keys]
    y_pos = np.arange(len(rows_og))
    h = 0.34
    ax.barh(
        y_pos - h / 2,
        [r["exact_q0"] * 100 for r in rows_og],
        height=h,
        color=TEAL,
        label="No-wrap (a+b < m)",
    )
    ax.barh(
        y_pos + h / 2,
        [r["exact_q1"] * 100 for r in rows_og],
        height=h,
        color=VIOLET,
        label="Wrap (a+b ≥ m)",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r["short"] for r in rows_og], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Unseen-prime exact accuracy (%)", fontsize=10, color=MUTED)
    ax.legend(frameon=False, fontsize=8.8, loc="lower right")
    ax.set_title("Double dissociation on unseen primes", fontsize=10, fontfamily="monospace")
    _save_og(fig, "06-inside-the-vernier-corkscrew.png")


# ---------------------------------------------------------------------------
# 5. Platonic clocks vs. migrating circuits across activations (Exp 013)
# ---------------------------------------------------------------------------


def export_card_05() -> dict[str, Any]:
    exp_dir = REPO / "experiments" / "013_activation_platonic" / "runs"
    runs_out = []
    for rdir in sorted(exp_dir.iterdir()):
        if not rdir.is_dir():
            continue
        r = Run.open(rdir)
        cfg = r.config()
        ep = checkpoint_epoch(r.latest())
        S = Session.from_run(r)
        es = measures.energy_support(S)
        hp = measures.helpers(S)
        n = S.ds.structure.n
        order = S.ds.structure.coord_order

        with torch.no_grad():
            te_mask = S.ds.test_mask.cpu()
            y_te = S.ds.labels.cpu()[te_mask]
            lg = S.model(S.ds.inputs[te_mask], last_token_only=True)[:, -1, :113]
            te_acc = float((lg.argmax(-1).cpu() == y_te).float().mean())
            te_loss = float(torch.nn.functional.cross_entropy(lg.double(), y_te).item())

            ao = (
                S.cache.grid("blocks.0.hook_attn_out", group=True)[:, :, -1, :]
                .detach()
                .double()
                .cpu()
                .numpy()[np.ix_(order, order)]
            )
            pre = (
                S.cache.grid("blocks.0.mlp.hook_pre", group=True)[:, :, -1, :]
                .detach()
                .double()
                .cpu()
                .numpy()[np.ix_(order, order)]
            )
            post = (
                S.cache.grid("blocks.0.mlp.hook_post", group=True)[:, :, -1, :]
                .detach()
                .double()
                .cpu()
                .numpy()[np.ix_(order, order)]
            )
            mo = (
                S.cache.grid("blocks.0.hook_mlp_out", group=True)[:, :, -1, :]
                .detach()
                .double()
                .cpu()
                .numpy()[np.ix_(order, order)]
            )

            # Causal attention freeze: replace data-dependent attn weights with dataset mean
            aw = S.cache["blocks.0.attn.hook_attn"]
            mean_w = aw.mean(dim=0, keepdim=True)
            S.model.blocks[0].attn.hook_attn.add_hook(lambda t, _nm, mw=mean_w: mw.expand_as(t))
            try:
                lg_frz = S.model(S.ds.inputs[te_mask], last_token_only=False)[:, -1, :113]
            finally:
                S.model.remove_all_hooks()
            const_attn_acc = float((lg_frz.argmax(-1).cpu() == y_te).float().mean())

            def _split_2d(arr: np.ndarray, n_grp: int = n) -> tuple[float, float]:
                E = (np.abs(np.fft.fft2(arr, axes=(0, 1))) ** 2).sum(axis=-1)
                E[0, 0] = 0.0
                tot = float(E.sum()) + 1e-12
                e1d = float((E[0, 1:].sum() + E[1:, 0].sum()) / tot)
                idx = np.arange(1, n_grp)
                diag = float(
                    E[idx, idx].sum() + E[idx, n_grp - idx].sum() - E[n_grp // 2, n_grp // 2]
                )
                return e1d, diag / tot

            attn_1d, attn_2d = _split_2d(ao)
            pre_1d, pre_2d = _split_2d(pre)
            mlp_1d, mlp_2d = _split_2d(mo)

            # Exact (|K|+1) x (|K|+1) 2-D Fourier matrix on {0} U K for circuit autopsy
            freqs = [0] + sorted(set(hp.K))

            def _subgrid(arr: np.ndarray, f_list: list[int] = freqs, n_grp: int = n) -> np.ndarray:
                E = (np.abs(np.fft.fft2(arr, axes=(0, 1))) ** 2).sum(axis=-1)
                E[0, 0] = 0.0
                tot = float(E.sum()) + 1e-12
                M = np.zeros((len(f_list), len(f_list)), dtype=np.float64)
                for ii, ka in enumerate(f_list):
                    for jj, kb in enumerate(f_list):
                        if ka == 0 and kb == 0:
                            continue
                        sa = {ka, (n_grp - ka) % n_grp}
                        sb = {kb, (n_grp - kb) % n_grp}
                        M[ii, jj] = sum(E[a_i, b_i] for a_i in sa for b_i in sb) / tot
                return M

            attn_fourier_grid = _subgrid(ao)
            mlp_fourier_grid = _subgrid(mo)

            # Linear R^2 for decoding primary product clocks cos/sin(k(a+b)) from attn_out & mlp_out
            a_g, b_g = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            ab = (a_g + b_g).ravel()

            def _r2_lin(X: np.ndarray, y_vec: np.ndarray) -> float:
                Xc = X - X.mean(axis=0, keepdims=True)
                yc = y_vec - y_vec.mean()
                w, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
                pred = Xc @ w
                return float(1.0 - np.sum((yc - pred) ** 2) / (np.sum(yc**2) + 1e-12))

            X_ao = ao.reshape(-1, ao.shape[-1])
            X_mo = mo.reshape(-1, mo.shape[-1])
            r2_a, r2_m = [], []
            for k in hp.primaries:
                ang = 2.0 * math.pi * k * ab / n
                r2_a.append(_r2_lin(X_ao, np.cos(ang)))
                r2_m.append(_r2_lin(X_mo, np.cos(ang)))
                if 2 * k != n:
                    r2_a.append(_r2_lin(X_ao, np.sin(ang)))
                    r2_m.append(_r2_lin(X_mo, np.sin(ang)))

            # Active-neuron linearity |corr(pre, post)|
            wn = S.model.blocks[0].mlp.W_out.detach().double().cpu().norm(dim=0).numpy()
            imp = post.std(axis=(0, 1)) * wn
            top_n = np.argsort(-imp)[:16]
            mlp_lin = float(
                np.mean(
                    [
                        abs(np.corrcoef(pre[:, :, j].ravel(), post[:, :, j].ravel())[0, 1])
                        for j in top_n
                    ]
                )
            )

        k_share = float(es.energy[np.array(es.K) - 1].sum() / (es.energy.sum() + 1e-12))
        runs_out.append(
            {
                "name": rdir.name,
                "act_fn": cfg["act_fn"],
                "seed": int(cfg["seed"]),
                "epoch": int(ep),
                "test_acc": te_acc,
                "test_loss": te_loss,
                "n_K": len(es.K),
                "K": list(es.K),
                "K_share": k_share,
                "primaries": list(hp.primaries),
                "helpers": list(hp.helpers),
                "helper_mult": list(hp.helper_mult),
                "attn_1d": attn_1d,
                "attn_2d": attn_2d,
                "pre_1d": pre_1d,
                "pre_2d": pre_2d,
                "mlp_1d": mlp_1d,
                "mlp_2d": mlp_2d,
                "const_attn_acc": const_attn_acc,
                "r2_attn_prim": float(np.mean(r2_a)) if r2_a else 0.0,
                "r2_mlp_prim": float(np.mean(r2_m)) if r2_m else 0.0,
                "mlp_linearity": mlp_lin,
                "autopsy_freqs": freqs,
                "attn_fourier_grid": np.round(attn_fourier_grid, 4),
                "mlp_fourier_grid": np.round(mlp_fourier_grid, 4),
            }
        )

    payload = {
        "p": 113,
        "n": 112,
        "activations": ["sq", "relu", "gelu", "tanh"],
        "runs": runs_out,
    }
    _write_json("05-platonic-clocks-circuit-migration.json", payload)
    return payload


# ---------------------------------------------------------------------------
# 6. Inside the Vernier Corkscrew: exact branching circuit & surgery (Exp 010)
# ---------------------------------------------------------------------------


def _fit_multiharmonic(
    W: np.ndarray, period: float, max_k: int, include_spine: bool = True
) -> tuple[np.ndarray, np.ndarray, float]:
    V = W.shape[1]
    x = np.arange(V, dtype=np.float64)
    cols = [np.ones(V)]
    if include_spine:
        cols.append(x)
    for k in range(1, max_k + 1):
        cols.append(np.cos(2.0 * math.pi * k * x / period))
        cols.append(np.sin(2.0 * math.pi * k * x / period))
    B = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(B, W.T, rcond=None)
    W_hat = (B @ coef).T
    Xc = W - W.mean(axis=1, keepdims=True)
    r2 = float(1.0 - np.sum((W - W_hat) ** 2) / (np.sum(Xc**2) + 1e-30))
    return W_hat, coef, r2


def _eval_multiharmonic(
    coef: np.ndarray, xs: np.ndarray, period: float, max_k: int, include_spine: bool = True
) -> np.ndarray:
    cols = [np.ones_like(xs, dtype=np.float64)]
    if include_spine:
        cols.append(xs.astype(np.float64))
    for k in range(1, max_k + 1):
        cols.append(np.cos(2.0 * math.pi * k * xs / period))
        cols.append(np.sin(2.0 * math.pi * k * xs / period))
    B = np.stack(cols, axis=1)
    return (B @ coef).T


def _decompose_helix_3d(W: np.ndarray, period: float) -> tuple[np.ndarray, ...]:
    """Decompose W (d, V) into orthogonal (mu, spine, coil_perp, resid)."""
    V = W.shape[1]
    x = np.arange(V, dtype=np.float64)
    mu = W.mean(axis=1, keepdims=True)
    Xc = W - mu
    xc = x - x.mean()
    u_lin = xc / np.linalg.norm(xc)
    W_spine = (Xc @ u_lin)[:, None] * u_lin[None, :]
    ang = (2.0 * math.pi / period) * x
    c = np.cos(ang)
    s = np.sin(ang)
    c = c - c.mean() - (c @ u_lin) * u_lin
    s = s - s.mean() - (s @ u_lin) * u_lin
    u1 = c / np.linalg.norm(c)
    s = s - (s @ u1) * u1
    u2 = s / np.linalg.norm(s)
    W_coil = (Xc @ u1)[:, None] * u1[None, :] + (Xc @ u2)[:, None] * u2[None, :]
    W_resid = Xc - W_spine - W_coil
    return mu, W_spine, W_coil, W_resid


def _forward_custom_embed(
    model, x_emb: torch.Tensor, W_U_override: torch.Tensor | None = None
) -> torch.Tensor:
    with torch.no_grad():
        x = model.pos_embed(x_emb)
        for blk in model.blocks:
            x = blk(x)
        if W_U_override is None:
            logits = model.unembed(x)
        else:
            logits = torch.einsum("bpd,dv->bpv", x, W_U_override)
    return logits[:, -1, :]


def _r2_linear(X: np.ndarray, target: np.ndarray) -> float:
    A = np.column_stack([X, np.ones(len(X))])
    w, *_ = np.linalg.lstsq(A, target, rcond=None)
    pred = A @ w
    return float(
        1.0 - np.sum((target - pred) ** 2) / (np.sum((target - target.mean()) ** 2) + 1e-30)
    )


def _export_helix_seed(
    exp_dir: Path, rname: str, holdout_primes: list[int]
) -> tuple[dict[str, Any], list[dict[str, Any]] | None, dict[str, Any] | None]:
    r = Run.open(exp_dir / rname)
    S = Session.from_run(r, require_basis=False)
    model = S.model
    ds = S.ds
    vh = measures.vernier_helix.at(r.latest())
    T_E = float(vh.dominant_period)
    geom = _extract_helix_geometry(r)

    W_E = model.embed.W_E.detach().cpu().double().numpy()  # (d, 37)
    W_U = model.unembed.W_U.detach().cpu().double().numpy()  # (d, 35)
    W_pos = model.pos_embed.W_pos.detach().cpu().double().numpy()
    eq_col = W_E[:, 36:37]

    moduli = ds.metadata["moduli"].cpu().numpy()
    hold_mask = np.isin(moduli, holdout_primes)
    inp_h = ds.inputs[hold_mask]
    a_h = inp_h[:, 0].cpu().numpy()
    b_h = inp_h[:, 1].cpu().numpy()
    m_h = inp_h[:, 2].cpu().numpy()
    y_h = (a_h + b_h) % m_h
    q_h = ((a_h + b_h) >= m_h).astype(np.int64)
    ab_h = (a_h + b_h).astype(float)
    abm_h = (a_h + b_h - m_h).astype(float)

    logits_h, cache = run_with_cache(model, inp_h)
    attn_out = cache["blocks.0.hook_attn_out"][:, 3, :].cpu().double().numpy()
    mlp_out = cache["blocks.0.hook_mlp_out"][:, 3, :].cpu().double().numpy()
    post = cache["blocks.0.mlp.hook_post"][:, 3, :].cpu().double().numpy()
    pre = cache["blocks.0.mlp.hook_pre"][:, 3, :].cpu().double().numpy()
    mean_attn = cache["blocks.0.attn.hook_attn"].mean(dim=0, keepdim=True)

    # Identify sharp Wrap-Gate vs No-Wrap-Gate MLP neurons
    wrap_gates = []
    nowrap_gates = []
    for j in range(post.shape[1]):
        p0 = float((post[q_h == 0, j] > 0).mean())
        p1 = float((post[q_h == 1, j] > 0).mean())
        if p1 > 0.65 and p0 < 0.25:
            wrap_gates.append(j)
        elif p0 > 0.65 and p1 < 0.25:
            nowrap_gates.append(j)

    def _eval_lg(lg_t: torch.Tensor) -> dict[str, float]:
        pr = lg_t[:, :35].argmax(dim=-1).cpu().numpy()
        cd = np.minimum(np.abs(pr - y_h), np.abs(m_h - np.abs(pr - y_h)))
        return {
            "exact": float((pr == y_h).mean()),
            "exact_q0": float((pr[q_h == 0] == y_h[q_h == 0]).mean()),
            "exact_q1": float((pr[q_h == 1] == y_h[q_h == 1]).mean()),
            "pm1": float((cd <= 1).mean()),
            "pm2": float((cd <= 2).mean()),
            "mae": float(np.abs(pr - y_h).mean()),
        }

    mu, W_spine, W_coil, W_resid = _decompose_helix_3d(W_E[:, :36], T_E)
    W_E_base_t = torch.tensor(W_E, dtype=torch.float32)

    def _run_we_mod(W_val: np.ndarray, pos_only: list[int] | None = None) -> dict[str, float]:
        W_mod_t = torch.tensor(np.concatenate([W_val, eq_col], axis=1), dtype=torch.float32)
        if pos_only is None:
            xe = W_mod_t[:, inp_h].permute(1, 2, 0)
        else:
            xe = W_E_base_t[:, inp_h].permute(1, 2, 0).clone()
            for p_idx in pos_only:
                xe[:, p_idx, :] = W_mod_t[:, inp_h[:, p_idx]].T
        return _eval_lg(_forward_custom_embed(model, xe))

    def _run_neuron_zero(ids: list[int]) -> dict[str, float]:
        idx_t = torch.tensor(ids, dtype=torch.long)

        def _zhook(t, _nm):
            t2 = t.clone()
            t2[:, :, idx_t] = 0.0
            return t2

        model.blocks[0].mlp.hook_post.add_hook(_zhook)
        try:
            with torch.no_grad():
                lg = model(inp_h)[:, -1, :]
        finally:
            model.remove_all_hooks()
        return _eval_lg(lg)

    def _run_freeze_attn() -> dict[str, float]:
        model.blocks[0].attn.hook_attn.add_hook(lambda t, _nm: mean_attn.expand_as(t))
        try:
            with torch.no_grad():
                lg = model(inp_h)[:, -1, :]
        finally:
            model.remove_all_hooks()
        return _eval_lg(lg)

    WE_h2, _, _ = _fit_multiharmonic(W_E[:, :36], T_E, 2, True)
    surgery = [
        {"key": "intact", "short": "Intact circuit", **_eval_lg(logits_h[:, -1, :])},
        {
            "key": "kill_wrap_gates",
            "short": f"Kill {len(wrap_gates)} wrap gates",
            **_run_neuron_zero(wrap_gates),
        },
        {
            "key": "kill_nowrap_gates",
            "short": f"Kill {len(nowrap_gates)} no-wrap gates",
            **_run_neuron_zero(nowrap_gates),
        },
        {
            "key": "kill_spine_m",
            "short": "Kill spine on m only",
            **_run_we_mod(mu + W_coil + W_resid, pos_only=[2]),
        },
        {"key": "freeze_attn", "short": "Freeze Attention", **_run_freeze_attn()},
        {
            "key": "kill_spine",
            "short": "Kill spine (all tokens)",
            **_run_we_mod(mu + W_coil + W_resid),
        },
        {
            "key": "pure_h1",
            "short": "Pure 3-D helix (H1)",
            **_run_we_mod(mu + W_spine + W_coil),
        },
        {"key": "pure_h2", "short": "Pure 6-D helix (H1+H2)", **_run_we_mod(WE_h2)},
    ]

    harmonics_we = []
    harmonics_wu = []
    for k in (1, 2, 3, 4):
        _, _, r2e = _fit_multiharmonic(W_E[:, :36], T_E, k, True)
        _, _, r2u = _fit_multiharmonic(W_U[:, :35], T_E, k, True)
        harmonics_we.append(r2e)
        harmonics_wu.append(r2u)

    stage_probes = {
        "a_plus_b_lin": [_r2_linear(attn_out, ab_h), _r2_linear(mlp_out, ab_h)],
        "a_plus_b_minus_m_lin": [_r2_linear(attn_out, abm_h), _r2_linear(mlp_out, abm_h)],
        "wrap_bit_q": [
            _r2_linear(attn_out, q_h.astype(float)),
            _r2_linear(mlp_out, q_h.astype(float)),
        ],
        "y_lin": [
            _r2_linear(attn_out, y_h.astype(float)),
            _r2_linear(mlp_out, y_h.astype(float)),
        ],
        "y_h1": [
            0.5
            * (
                _r2_linear(attn_out, np.cos(2 * math.pi * y_h / T_E))
                + _r2_linear(attn_out, np.sin(2 * math.pi * y_h / T_E))
            ),
            0.5
            * (
                _r2_linear(mlp_out, np.cos(2 * math.pi * y_h / T_E))
                + _r2_linear(mlp_out, np.sin(2 * math.pi * y_h / T_E))
            ),
        ],
        "y_h2": [
            0.5
            * (
                _r2_linear(attn_out, np.cos(4 * math.pi * y_h / T_E))
                + _r2_linear(attn_out, np.sin(4 * math.pi * y_h / T_E))
            ),
            0.5
            * (
                _r2_linear(mlp_out, np.cos(4 * math.pi * y_h / T_E))
                + _r2_linear(mlp_out, np.sin(4 * math.pi * y_h / T_E))
            ),
        ],
        "y_h3": [
            0.5
            * (
                _r2_linear(attn_out, np.cos(6 * math.pi * y_h / T_E))
                + _r2_linear(attn_out, np.sin(6 * math.pi * y_h / T_E))
            ),
            0.5
            * (
                _r2_linear(mlp_out, np.cos(6 * math.pi * y_h / T_E))
                + _r2_linear(mlp_out, np.sin(6 * math.pi * y_h / T_E))
            ),
        ],
    }

    _, cE3, _ = _fit_multiharmonic(W_E[:, :36], T_E, 3, True)
    _, cU3, _ = _fit_multiharmonic(W_U[:, :35], T_E, 3, True)
    WE_ext = torch.tensor(
        np.concatenate([W_E[:, :36], _eval_multiharmonic(cE3, np.arange(36, 46), T_E, 3)], 1),
        dtype=torch.float32,
    )
    WU_ext = torch.tensor(
        np.concatenate([W_U[:, :35], _eval_multiharmonic(cU3, np.arange(35, 46), T_E, 3)], 1),
        dtype=torch.float32,
    )
    eq_t = torch.tensor(W_E[:, 36], dtype=torch.float32)
    oov_curve = []
    for tm in (35, 36, 37, 38, 39, 41, 43):
        vals = np.arange(tm)
        aa, bb = np.meshgrid(vals, vals, indexing="ij")
        am, bm = aa.reshape(-1), bb.reshape(-1)
        ym = (am + bm) % tm
        qm = (am + bm) >= tm
        xe = torch.zeros((len(am), 4, W_E.shape[0]), dtype=torch.float32)
        xe[:, 0] = WE_ext[:, am].T
        xe[:, 1] = WE_ext[:, bm].T
        xe[:, 2] = WE_ext[:, np.full_like(am, tm)].T
        xe[:, 3] = eq_t.unsqueeze(0)
        pr = _forward_custom_embed(model, xe, WU_ext[:, :tm]).argmax(dim=-1).numpy()
        cd = np.minimum(np.abs(pr - ym), np.abs(tm - np.abs(pr - ym)))
        oov_curve.append(
            {
                "m": tm,
                "exact": float((pr == ym).mean()),
                "pm1": float((cd <= 1).mean()),
                "exact_q1": float((pr[qm] == ym[qm]).mean()),
            }
        )

    attn_w = cache["blocks.0.attn.hook_attn"][:, :, 3, :].cpu().double().numpy()
    attn_mod = model.blocks[0].attn
    W_Q = attn_mod.W_Q.detach().cpu().double().numpy()
    W_K = attn_mod.W_K.detach().cpu().double().numpy()
    d_head = attn_mod.d_head
    x_eq = W_E[:, 36] + W_pos[3]
    xv = np.arange(36, dtype=np.float64)
    B_coil = np.stack([np.cos(2 * math.pi * xv / T_E), np.sin(2 * math.pi * xv / T_E)], axis=1)
    heads = []
    for h_i in range(W_Q.shape[0]):
        s0 = ((W_Q[h_i] @ x_eq) @ (W_K[h_i] @ (W_E[:, :36] + W_pos[0][:, None]))) / math.sqrt(
            d_head
        )
        heads.append(
            {
                "head": h_i,
                "mean_w": np.round(attn_w[:, h_i, :].mean(axis=0), 3),
                "key_r2_lin": _r2_linear(xv[:, None], s0),
                "key_r2_coil": _r2_linear(B_coil, s0),
            }
        )

    margin = a_h + b_h - m_h
    wg_r = [float(np.corrcoef(pre[:, j], margin)[0, 1]) for j in wrap_gates]
    nwg_r = [float(np.corrcoef(pre[:, j], margin)[0, 1]) for j in nowrap_gates]

    seed_dict = {
        "dominant_period": T_E,
        "helix_r2": float(vh.helix_r2),
        "n_wrap_gates": len(wrap_gates),
        "n_nowrap_gates": len(nowrap_gates),
        "wrap_gate_mean_r": float(np.mean(wg_r)) if wg_r else 0.0,
        "nowrap_gate_mean_r": float(np.mean(nwg_r)) if nwg_r else 0.0,
        "heads": heads,
        "harmonics_we": harmonics_we,
        "harmonics_wu": harmonics_wu,
        "stage_probes": stage_probes,
        "surgery": surgery,
        "oov_curve": oov_curve,
        "coords_3d": np.round(geom["coords_3d"], 4),
    }

    if rname != "var_add_L1_s1":
        return seed_dict, None, None

    wg_t = torch.tensor(wrap_gates, dtype=torch.long)
    nwg_t = torch.tensor(nowrap_gates, dtype=torch.long)
    WE_nospine_t = torch.tensor(
        np.concatenate([mu + W_coil + W_resid, eq_col], axis=1), dtype=torch.float32
    )

    sweeps: list[dict[str, Any]] = []
    for sw_m, sw_a in [(23, 10), (29, 14), (17, 7)]:
        inp_sw = torch.tensor([[sw_a, b, sw_m, 36] for b in range(sw_m)], dtype=torch.long)
        modes_data: dict[str, Any] = {}
        for mode_key in (
            "intact",
            "kill_wrap_gates",
            "kill_nowrap_gates",
            "kill_spine",
            "freeze_attn",
        ):
            model.remove_all_hooks()
            if mode_key == "kill_wrap_gates":
                model.blocks[0].mlp.hook_post.add_hook(
                    lambda t, _nm, idx=wg_t: t.index_fill(-1, idx, 0.0)
                )
            elif mode_key == "kill_nowrap_gates":
                model.blocks[0].mlp.hook_post.add_hook(
                    lambda t, _nm, idx=nwg_t: t.index_fill(-1, idx, 0.0)
                )
            elif mode_key == "freeze_attn":
                model.blocks[0].attn.hook_attn.add_hook(
                    lambda t, _nm, mw=mean_attn: mw.expand_as(t)
                )

            captured: dict[str, torch.Tensor] = {}

            def _cap(t, nm, store=captured):
                store[nm] = t.detach().cpu()

            model.blocks[0].attn.hook_attn.add_hook(_cap)
            model.blocks[0].mlp.hook_post.add_hook(_cap)
            try:
                with torch.no_grad():
                    if mode_key == "kill_spine":
                        xe_sw = WE_nospine_t[:, inp_sw].permute(1, 2, 0)
                        lg_sw = _forward_custom_embed(model, xe_sw)[:, :sw_m]
                    else:
                        lg_sw = model(inp_sw)[:, -1, :sw_m]
            finally:
                model.remove_all_hooks()

            pr_sw = torch.softmax(lg_sw, dim=-1).cpu().numpy()
            post_sw = captured["blocks.0.mlp.hook_post"][:, 3, :].numpy()
            attn_sw = captured["blocks.0.attn.hook_attn"][:, :, 3, :].numpy().mean(axis=1)

            frames = []
            c_q0 = [0, 0]
            c_q1 = [0, 0]
            for b in range(sw_m):
                true_y = (sw_a + b) % sw_m
                pred_y = int(np.argmax(pr_sw[b]))
                is_wrap = int(sw_a + b >= sw_m)
                if is_wrap:
                    c_q1[0] += int(pred_y == true_y)
                    c_q1[1] += 1
                else:
                    c_q0[0] += int(pred_y == true_y)
                    c_q0[1] += 1
                wg_val = (
                    0.0 if mode_key == "kill_wrap_gates" else float(post_sw[b, wrap_gates].mean())
                )
                nwg_val = (
                    0.0
                    if mode_key == "kill_nowrap_gates"
                    else float(post_sw[b, nowrap_gates].mean())
                )
                frames.append(
                    {
                        "b": b,
                        "y": true_y,
                        "q": is_wrap,
                        "pred": pred_y,
                        "p_max": round(float(pr_sw[b, pred_y]), 3),
                        "nw": round(nwg_val, 2),
                        "wr": round(wg_val, 2),
                        "aw": [round(float(x), 3) for x in attn_sw[b, :3]],
                        "probs": [round(float(x), 3) for x in pr_sw[b]],
                    }
                )
            modes_data[mode_key] = {
                "acc_q0": round(c_q0[0] / max(c_q0[1], 1), 3),
                "acc_q1": round(c_q1[0] / max(c_q1[1], 1), 3),
                "frames": frames,
            }
        sweeps.append({"m": sw_m, "a": sw_a, "modes": modes_data})

    bs_cont = np.linspace(0, 22, 89)
    x_cont = torch.zeros((len(bs_cont), 4, W_E.shape[0]), dtype=torch.float32)
    x_cont[:, 0, :] = torch.tensor(W_E[:, 10], dtype=torch.float32)
    for k_idx, bv in enumerate(bs_cont):
        lo = int(math.floor(bv))
        hi = min(35, lo + 1)
        frac = bv - lo
        x_cont[k_idx, 1, :] = torch.tensor(
            (1.0 - frac) * W_E[:, lo] + frac * W_E[:, hi], dtype=torch.float32
        )
    x_cont[:, 2, :] = torch.tensor(W_E[:, 23], dtype=torch.float32)
    x_cont[:, 3, :] = torch.tensor(W_E[:, 36], dtype=torch.float32)
    p_c = torch.softmax(_forward_custom_embed(model, x_cont)[:, :23], dim=-1).numpy()
    ang23 = 2.0 * math.pi * np.arange(23) / 23.0
    ey = (
        (np.angle((p_c * np.exp(1j * ang23)).sum(axis=1)) % (2.0 * math.pi))
        * 23.0
        / (2.0 * math.pi)
    )
    tc = (10.0 + bs_cont) % 23.0
    dc = np.minimum(np.abs(ey - tc), 23.0 - np.abs(ey - tc))
    half = np.isclose(bs_cont % 1.0, 0.5)
    analog_interp = {
        "m": 23,
        "a": 10,
        "b": [round(float(x), 2) for x in bs_cont],
        "true_y": [round(float(x), 2) for x in tc],
        "pred_y": [round(float(x), 2) for x in ey],
        "mae_all": round(float(dc.mean()), 3),
        "mae_half": round(float(dc[half].mean()), 3),
    }
    return seed_dict, sweeps, analog_interp


def export_card_06() -> dict[str, Any]:
    exp_dir = REPO / "experiments" / "010_varmod_vernier_helix" / "runs"
    holdout_primes = [11, 17, 23, 29]
    seeds_out: dict[str, Any] = {}
    sweeps: list[dict[str, Any]] = []
    analog_interp: dict[str, Any] = {}

    for rname in ("var_add_L1_s1", "var_add_L1_s2", "var_add_L1_s3"):
        sd, sw, ai = _export_helix_seed(exp_dir, rname, holdout_primes)
        seeds_out[rname] = sd
        if sw is not None:
            sweeps = sw
        if ai is not None:
            analog_interp = ai

    payload = {
        "hero": "var_add_L1_s1",
        "holdout_primes": holdout_primes,
        "coords_3d": seeds_out["var_add_L1_s1"]["coords_3d"],
        "sweeps": sweeps,
        "analog_interp": analog_interp,
        "seeds": seeds_out,
    }
    _write_json("06-inside-the-vernier-corkscrew.json", payload)
    return payload


def main() -> None:
    print("Exporting verified site data and OG preview cards...")
    d1 = export_card_01()
    d2 = export_card_02()
    d3 = export_card_03()
    d4 = export_card_04()
    d5 = export_card_05()
    d6 = export_card_06()
    generate_og_cards(d1, d2, d3, d4, d5, d6)
    print("Done.")


if __name__ == "__main__":
    main()
