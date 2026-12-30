"""Typed config for a training experiment.

Each ``experiments/<id>/config.py`` exports a top-level ``CONFIG`` of this type.
Scripts read it; the training loop consumes it. Adding a new knob means adding
one field here, not parsing a new CLI flag.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ExperimentConfig:
    # --- Task / data ---
    task: str  # see crypto_interp.data.available_tasks()
    modulus: int  # prime p for mul/fma; n for add; max modulus for varmod; q for lwe
    frac_train: float = 0.3
    seed: int = 0
    task_params: dict[str, Any] = field(default_factory=dict)

    # --- Architecture (Nanda 1L transformer; d_vocab is derived from dataset) ---
    d_model: int = 128
    d_mlp: int = 512
    num_heads: int = 4
    d_head: int = 32
    n_ctx: int = 3
    num_layers: int = 1
    act_fn: str = "relu"
    embed_type: str = "token"
    embed_modulus: int | None = None
    embed_harmonics: list[int] = field(default_factory=lambda: [1])
    bridge_type: str | None = None
    bridge_after_layer: int = 0
    bridge_slots: int = 64
    bridge_temp: float = 0.5
    bridge_replace: bool = True

    # --- Optimization ---
    lr: float = 1e-3
    weight_decay: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.98
    warmup_steps: int = 10
    num_epochs: int = 50_000
    batch_size: int = 0  # 0 = full-batch; >0 = minibatch size
    lr_schedule: str = "constant"  # "constant" | "cosine"
    lr_min_ratio: float = 0.1

    # Per-step W_E logging for the first N epochs (0 disables). Captures the
    # early basis-commitment dynamics in one pass -> run_dir/fine_grained.pt,
    # instead of reconstructing them with a separate fine-grained re-run.
    fine_grained_until: int = 0

    # --- Logging / checkpointing ---
    save_every: int = 500
    log_every: int = 100
    eval_every: int = 1  # evaluate test loss every N epochs (1 = every epoch)
    metrics_every: int = 0  # 0 disables per-frequency tracking

    # --- Device ---
    device: str = "auto"  # "auto" | "cpu" | "mps" | "cuda"

    # --- Early stopping ---
    early_stop_loss: float = 0.0  # 0 disables
    early_stop_patience: int = 500

    # --- Per-experiment metadata (free-form) ---
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        from ..models import available_activations

        self.embed_harmonics = [int(k) for k in self.embed_harmonics]
        if self.act_fn not in available_activations():
            raise ValueError(
                f"Unknown act_fn {self.act_fn!r}; expected one of {available_activations()}"
            )
        if self.batch_size < 0:
            raise ValueError(f"batch_size must be >= 0, got {self.batch_size}")
        if self.eval_every < 1:
            raise ValueError(f"eval_every must be >= 1, got {self.eval_every}")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(
                f"Unknown lr_schedule {self.lr_schedule!r}; expected 'constant' or 'cosine'"
            )
        if not (0.0 <= self.lr_min_ratio <= 1.0):
            raise ValueError(f"lr_min_ratio must be in [0, 1], got {self.lr_min_ratio}")

    def to_checkpoint_dict(self) -> dict:
        """Compact dict stamped onto each checkpoint for reproducibility."""
        d = asdict(self)
        d.pop("extra", None)
        return d
