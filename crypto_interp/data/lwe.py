"""Toy Learning With Errors (LWE): ``(a_0, ..., a_{n-1}) -> (<a, s> + e) mod q``.

Follows the SALSA / SALSA-FRESCA setup for studying sparse secret recovery and
noise absorption in small transformers:

  - Tokens ``0..q-1`` are elements of Z_q.
  - Token ``q`` is the ``'='`` separator.
  - Input sequences have length ``dim + 1``: ``[a_0, ..., a_{n-1}, =]``.
  - ``vocab_size = q + 1``, ``n_answer_tokens = q``.

``ds.metadata`` preserves ``noiseless_labels`` (``<a, s> mod q``), integer
``errors``, and the ground-truth ``secret`` vector so interpretability analyses
can separate clean linear recovery from quenched noise memorization.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from .base import Dataset, assemble_sequences
from .structure import ModuleStructure


def sample_secret(
    q: int,
    dim: int,
    *,
    hamming_weight: int = 2,
    secret_type: str = "ternary",
    secret: Sequence[int] | None = None,
    seed: int = 0,
) -> tuple[int, ...]:
    """Deterministically generate (or validate) a secret vector ``s in Z_q^dim``."""
    if q < 2:
        raise ValueError(f"modulus q must be >= 2, got {q}")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    if secret is not None:
        if len(secret) != dim:
            raise ValueError(f"explicit secret length {len(secret)} != dim {dim}")
        return tuple(int(v) % q for v in secret)
    if not (1 <= hamming_weight <= dim):
        raise ValueError(f"hamming_weight must be in 1..{dim}, got {hamming_weight}")
    if secret_type not in ("ternary", "binary", "uniform"):
        raise ValueError(
            f"Unknown secret_type {secret_type!r}; expected 'ternary', 'binary', or 'uniform'"
        )

    gen = torch.Generator(device="cpu").manual_seed(seed)
    positions = torch.randperm(dim, generator=gen)[:hamming_weight]
    vec = torch.zeros(dim, dtype=torch.long)
    if secret_type == "binary":
        vec[positions] = 1
    elif secret_type == "ternary":
        signs = torch.randint(0, 2, (hamming_weight,), generator=gen)
        vec[positions] = torch.where(
            signs == 0, torch.ones_like(signs), torch.full_like(signs, q - 1)
        )
    else:
        vec[positions] = torch.randint(1, q, (hamming_weight,), generator=gen)
    return tuple(int(v) for v in vec.tolist())


def make_structure(
    modulus: int,
    *,
    dim: int = 4,
    hamming_weight: int = 2,
    secret_type: str = "ternary",
    secret: Sequence[int] | None = None,
    sigma: float = 0.0,
    noise_mode: str = "quenched",
    seed: int = 0,
    **_ignored,
) -> ModuleStructure:
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if noise_mode not in ("quenched", "none"):
        raise ValueError(f"Unknown noise_mode {noise_mode!r}; expected 'quenched' or 'none'")
    sec = sample_secret(
        modulus,
        dim,
        hamming_weight=hamming_weight,
        secret_type=secret_type,
        secret=secret,
        seed=seed,
    )
    eff_mode = "none" if (noise_mode == "none" or sigma == 0.0) else "quenched"
    return ModuleStructure(
        q=modulus,
        dim=dim,
        secret=sec,
        sigma=0.0 if eff_mode == "none" else float(sigma),
        noise_mode=eff_mode,
    )


def build(
    modulus: int,
    frac_train: float = 0.3,
    seed: int = 0,
    *,
    dim: int = 4,
    hamming_weight: int = 2,
    secret_type: str = "ternary",
    secret: Sequence[int] | None = None,
    sigma: float = 0.0,
    noise_mode: str = "quenched",
    n_samples: int = 10_000,
) -> Dataset:
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")
    struct = make_structure(
        modulus,
        dim=dim,
        hamming_weight=hamming_weight,
        secret_type=secret_type,
        secret=secret,
        sigma=sigma,
        noise_mode=noise_mode,
        seed=seed,
    )
    q = struct.q
    gen = torch.Generator(device="cpu").manual_seed(seed + 1_000_003)
    a = torch.randint(0, q, (n_samples, dim), generator=gen, dtype=torch.long)
    s = torch.tensor(struct.secret, dtype=torch.long)
    noiseless = (a @ s) % q

    if struct.noise_mode == "quenched" and struct.sigma > 0.0:
        errors = torch.round(torch.randn(n_samples, generator=gen) * struct.sigma).to(torch.long)
        labels = (noiseless + errors) % q
    else:
        errors = torch.zeros(n_samples, dtype=torch.long)
        labels = noiseless.clone()

    eq = torch.full((n_samples, 1), q, dtype=torch.long)
    inputs = torch.cat([a, eq], dim=1)

    return assemble_sequences(
        modulus=q,
        task="lwe",
        inputs=inputs,
        labels=labels,
        vocab_size=q + 1,
        n_answer_tokens=q,
        eq_token=q,
        frac_train=frac_train,
        seed=seed,
        structure=struct,
        metadata={
            "noiseless_labels": noiseless,
            "errors": errors,
            "secret": s,
            "sigma": struct.sigma,
        },
    )
