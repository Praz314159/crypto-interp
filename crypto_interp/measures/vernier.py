"""Vernier corkscrew & spontaneous RNS geometry of the token embedding ``W_E``.

Fits a continuous real-period harmonic spectrum and 3-D cylindrical helix
``(cos(2πx/T), sin(2πx/T), x)`` to the centered value-token embedding matrix,
alongside small-modulus ANOVA R² for spontaneous Residue Number System (RNS)
periodicity (mod 2, 3, 4, 5, 6, 7). Works on any task and encoder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import measure


@dataclass
class VernierHelix:
    n_values: int
    dominant_period: float
    dominant_r2: float
    helix_r2: float  # joint R² of [cos(2πx/T*), sin(2πx/T*), x]
    linear_r2: float  # R² of the linear spine x alone
    broadband_floor: float  # 1 - helix_r2: off-helix variance share
    pc12_var: float
    pc123_var: float
    effective_rank: float
    rns_moduli: tuple[int, ...]
    top_rns_modulus: int | None
    top_rns_r2: float
    periods: np.ndarray  # (n_grid,)
    period_r2: np.ndarray  # (n_grid,)
    rns_r2: np.ndarray  # (len(rns_moduli),)
    off_plane_norm: np.ndarray  # (n_values,) per-token residual off the 3-D helix
    pca_var_ratio: np.ndarray  # (min(d_model, n_values),)


def _period_spectrum(X_c: np.ndarray, total_energy: float, periods: np.ndarray) -> np.ndarray:
    """Vectorized exact centered 2-D harmonic R² across all real ``periods``."""
    v = X_c.shape[1]
    x = np.arange(v, dtype=np.float64)[None, :]  # (1, V)
    ang = (2.0 * math.pi / periods[:, None]) * x  # (G, V)
    c = np.cos(ang)
    s = np.sin(ang)
    c -= c.mean(axis=1, keepdims=True)
    s -= s.mean(axis=1, keepdims=True)

    c_norm = np.linalg.norm(c, axis=1, keepdims=True)
    u1 = np.where(c_norm > 1e-10, c / np.where(c_norm > 1e-10, c_norm, 1.0), 0.0)
    proj_cs = np.sum(s * u1, axis=1, keepdims=True)
    s_perp = s - proj_cs * u1
    s_norm = np.linalg.norm(s_perp, axis=1, keepdims=True)
    u2 = np.where(s_norm > 1e-10, s_perp / np.where(s_norm > 1e-10, s_norm, 1.0), 0.0)

    e1 = np.sum((X_c @ u1.T) ** 2, axis=0)
    e2 = np.sum((X_c @ u2.T) ** 2, axis=0)
    return np.clip((e1 + e2) / total_energy, 0.0, 1.0)


def _helix_period_spectrum(
    X_c: np.ndarray, total_energy: float, linear_r2: float, x_unit: np.ndarray, periods: np.ndarray
) -> np.ndarray:
    """Vectorized exact 3-D helix R² for ``span(1, x, cos(2πx/T), sin(2πx/T))``.

    Projecting ``cos`` and ``sin`` orthogonal to both ``1`` and ``x`` prevents a
    linear spine from biasing the estimated period toward slower frequencies.
    """
    v = X_c.shape[1]
    x = np.arange(v, dtype=np.float64)[None, :]  # (1, V)
    ang = (2.0 * math.pi / periods[:, None]) * x  # (G, V)
    c = np.cos(ang)
    s = np.sin(ang)
    c -= c.mean(axis=1, keepdims=True)
    s -= s.mean(axis=1, keepdims=True)
    c -= (c @ x_unit)[:, None] * x_unit[None, :]
    s -= (s @ x_unit)[:, None] * x_unit[None, :]

    c_norm = np.linalg.norm(c, axis=1, keepdims=True)
    u1 = np.where(c_norm > 1e-10, c / np.where(c_norm > 1e-10, c_norm, 1.0), 0.0)
    proj_cs = np.sum(s * u1, axis=1, keepdims=True)
    s_perp = s - proj_cs * u1
    s_norm = np.linalg.norm(s_perp, axis=1, keepdims=True)
    u2 = np.where(s_norm > 1e-10, s_perp / np.where(s_norm > 1e-10, s_norm, 1.0), 0.0)

    e1 = np.sum((X_c @ u1.T) ** 2, axis=0)
    e2 = np.sum((X_c @ u2.T) ** 2, axis=0)
    return np.clip(linear_r2 + (e1 + e2) / total_energy, 0.0, 1.0)


def _helix_r2_single(
    X_c: np.ndarray, total_energy: float, linear_r2: float, x_unit: np.ndarray, period: float
) -> float:
    return float(
        _helix_period_spectrum(
            X_c, total_energy, linear_r2, x_unit, np.array([period], dtype=np.float64)
        )[0]
    )


def _refine_period(
    X_c: np.ndarray,
    total_energy: float,
    linear_r2: float,
    x_unit: np.ndarray,
    lo: float,
    hi: float,
    iters: int = 24,
) -> float:
    """Golden-section refinement of the dominant continuous helix period on ``[lo, hi]``."""
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _helix_r2_single(X_c, total_energy, linear_r2, x_unit, c)
    fd = _helix_r2_single(X_c, total_energy, linear_r2, x_unit, d)
    for _ in range(iters):
        if fc < fd:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _helix_r2_single(X_c, total_energy, linear_r2, x_unit, d)
        else:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _helix_r2_single(X_c, total_energy, linear_r2, x_unit, c)
    return 0.5 * (a + b)


def _rns_anova_r2(X_c: np.ndarray, total_energy: float, moduli: tuple[int, ...]) -> np.ndarray:
    """Between-class variance share of ``X_c`` grouped by ``x mod m`` for each ``m``."""
    v = X_c.shape[1]
    x = np.arange(v)
    out = np.zeros(len(moduli), dtype=np.float64)
    for idx, m in enumerate(moduli):
        between = 0.0
        for r in range(m):
            cols = X_c[:, (x % m) == r]
            if cols.shape[1] > 0:
                mu = cols.mean(axis=1)
                between += cols.shape[1] * float(np.dot(mu, mu))
        out[idx] = min(max(between / total_energy, 0.0), 1.0)
    return out


@measure("vernier_helix", version=1, require_basis=False)
def vernier_helix(
    S,
    period_min: float = 2.0,
    period_max: float | None = None,
    n_grid: int = 200,
    rns_moduli: tuple[int, ...] = (2, 3, 4, 5, 6, 7),
) -> VernierHelix:
    """Fit Vernier corkscrew period spectrum, 3-D helix R², and RNS congruence R² on ``W_E``."""
    v = S.ds.structure.n_values if S.ds.structure is not None else S.ds.modulus
    if v < 3:
        raise ValueError(f"vernier_helix needs at least 3 value tokens, got {v}")
    p_max = float(2 * v) if period_max is None else float(period_max)
    if period_min <= 0 or p_max <= period_min:
        raise ValueError(f"need 0 < period_min < period_max, got {period_min}, {p_max}")

    W = S.model.embed.W_E.detach().cpu().to(dtype=S.model.embed.W_E.dtype).double().numpy()[:, :v]
    X_c = W - W.mean(axis=1, keepdims=True)
    total_energy = float(np.sum(X_c**2))

    periods = np.geomspace(float(period_min), p_max, int(n_grid), dtype=np.float64)
    valid_rns = tuple(int(m) for m in rns_moduli if 2 <= int(m) < v)

    if total_energy <= 1e-30:
        return VernierHelix(
            n_values=v,
            dominant_period=float(periods[0]),
            dominant_r2=0.0,
            helix_r2=0.0,
            linear_r2=0.0,
            broadband_floor=1.0,
            pc12_var=0.0,
            pc123_var=0.0,
            effective_rank=0.0,
            rns_moduli=valid_rns,
            top_rns_modulus=valid_rns[0] if valid_rns else None,
            top_rns_r2=0.0,
            periods=periods,
            period_r2=np.zeros_like(periods),
            rns_r2=np.zeros(len(valid_rns), dtype=np.float64),
            off_plane_norm=np.zeros(v, dtype=np.float64),
            pca_var_ratio=np.zeros(min(W.shape), dtype=np.float64),
        )

    # PCA spectrum & participation ratio
    sv = np.linalg.svd(X_c, compute_uv=False)
    eig = sv**2
    pca_var = eig / eig.sum()
    pc12 = float(pca_var[:2].sum())
    pc123 = float(pca_var[:3].sum())
    eff_rank = float((eig.sum() ** 2) / (np.sum(eig**2) + 1e-30))

    # Linear spine and continuous real-period spectra
    x = np.arange(v, dtype=np.float64)
    x_c = x - x.mean()
    x_unit = x_c / np.linalg.norm(x_c)
    linear_r2 = float(np.clip(np.sum((X_c @ x_unit) ** 2) / total_energy, 0.0, 1.0))

    period_r2 = _period_spectrum(X_c, total_energy, periods)
    helix_grid_r2 = _helix_period_spectrum(X_c, total_energy, linear_r2, x_unit, periods)
    best_i = int(np.argmax(helix_grid_r2))
    lo = float(periods[max(best_i - 1, 0)])
    hi = float(periods[min(best_i + 1, len(periods) - 1)])
    dom_T = (
        _refine_period(X_c, total_energy, linear_r2, x_unit, lo, hi)
        if hi > lo
        else float(periods[best_i])
    )
    dom_r2 = float(_period_spectrum(X_c, total_energy, np.array([dom_T], dtype=np.float64))[0])

    # 3-D helix fit at dominant_period: [cos(2πx/T*), sin(2πx/T*), x]
    ang_star = 2.0 * math.pi * x / dom_T
    b3 = np.column_stack(
        [
            np.cos(ang_star) - np.cos(ang_star).mean(),
            np.sin(ang_star) - np.sin(ang_star).mean(),
            x_c,
        ]
    )
    u3, s3, _ = np.linalg.svd(b3, full_matrices=False)
    q3 = u3[:, s3 > 1e-10]
    X_helix = (X_c @ q3) @ q3.T
    helix_r2 = float(np.clip(np.sum(X_helix**2) / total_energy, 0.0, 1.0))
    off_plane = np.linalg.norm(X_c - X_helix, axis=0)
    broadband = float(max(0.0, 1.0 - helix_r2))

    # Spontaneous RNS congruence variance; rank by excess R² above random null (m-1)/(V-1)
    # so smaller fundamental moduli beat their multiples (e.g. mod 3 beats mod 6 on a triangle).
    rns_r2 = _rns_anova_r2(X_c, total_energy, valid_rns)
    if len(valid_rns):
        null_r2 = np.array([(m - 1) / (v - 1) for m in valid_rns], dtype=np.float64)
        top_i = int(np.argmax(rns_r2 - null_r2))
        top_m: int | None = valid_rns[top_i]
        top_r2 = float(rns_r2[top_i])
    else:
        top_m, top_r2 = None, 0.0

    return VernierHelix(
        n_values=v,
        dominant_period=dom_T,
        dominant_r2=dom_r2,
        helix_r2=helix_r2,
        linear_r2=linear_r2,
        broadband_floor=broadband,
        pc12_var=pc12,
        pc123_var=pc123,
        effective_rank=eff_rank,
        rns_moduli=valid_rns,
        top_rns_modulus=top_m,
        top_rns_r2=top_r2,
        periods=periods,
        period_r2=period_r2,
        rns_r2=rns_r2,
        off_plane_norm=off_plane,
        pca_var_ratio=pca_var,
    )
