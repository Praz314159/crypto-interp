"""Single-run training loop: Nanda's AdamW + linear warmup + full-batch steps +
float64 cross-entropy.

:func:`train` starts a run and :func:`resume` continues one; both drive the same
epoch loop. Its parts are public so a run can be driven step by step:
:func:`make_optimizer` builds the optimizer and schedule from a training config,
and :func:`train_step` takes one full-batch step on :class:`TrainingData`.
"""

from __future__ import annotations

import datetime
import math
import socket
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from ..data import TaskSpec
from ..models import Transformer, TransformerConfig
from ..runs.checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from ..runs.manifest import make_manifest, write_manifest
from .callbacks import TrainingCallback
from .config import ExperimentConfig

# ----------------------------- helpers -----------------------------


def _write_manifest(
    run_dir: Path, task: TaskSpec, model_cfg, cfg: ExperimentConfig, device
) -> None:
    """Record what the run is and where it ran, so neither is reconstructed later."""
    try:
        git_sha = (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
            or None
        )
    except Exception:
        git_sha = None
    provenance = {
        "device": str(device),
        "hostname": socket.gethostname(),
        "git_sha": git_sha,
        "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    write_manifest(
        run_dir, make_manifest(task, model_cfg, cfg.to_checkpoint_dict(), provenance=provenance)
    )


def cross_entropy_high_precision(
    logits: torch.Tensor,
    labels: torch.Tensor,
    use_float64: bool,
) -> torch.Tensor:
    """CE with optional float64 log-softmax.

    Float64 avoids float32 underflow on confident predictions which Nanda reports
    causes grokking-relevant loss spikes. MPS doesn't support float64, so we
    fall back to float32 there.
    """
    if use_float64:
        logits = logits.to(torch.float64)
    logprobs = F.log_softmax(logits, dim=-1)
    sel = torch.gather(logprobs, index=labels[:, None], dim=-1)
    return -sel.mean()


def _loss_fn(model, inputs, labels, n_answer_tokens, use_float64):
    logits = model(inputs, last_token_only=True)[:, -1, :n_answer_tokens]
    return cross_entropy_high_precision(logits, labels, use_float64)


def pick_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        # Default to CPU because MPS lacks float64. User can override with device="mps".
        return torch.device("cpu")
    return torch.device(arg)


# Fields a resume() invocation is permitted to override; everything else must
# carry over from the loaded checkpoint so the stamp keeps describing the model
# that is actually being trained.
_RESUME_OVERRIDE_KEYS = (
    "log_every",
    "save_every",
    "eval_every",
    "metrics_every",
    "early_stop_loss",
    "early_stop_patience",
    "device",
)


def _resumed_train_config(saved: dict, cfg: ExperimentConfig) -> dict:
    """Training config for resumed training.

    Architecture, optimizer, and dataset fields are locked-in by the loaded
    checkpoint. Only runtime knobs may be overridden by the resume
    invocation's cfg.
    """
    out = dict(saved)
    for k in _RESUME_OVERRIDE_KEYS:
        out[k] = getattr(cfg, k)
    return out


def _save_checkpoint(
    run_dir: Path,
    epoch: int,
    model,
    optimizer,
    scheduler,
    train_losses,
    test_losses,
    task: TaskSpec,
    train_config: dict,
    *,
    rng_state: torch.Tensor | None = None,
) -> None:
    ckpt = Checkpoint(
        epoch=epoch,
        task=task,
        model_config=model.cfg,
        train_config=train_config,
        model_state=model.state_dict(),
        optimizer_state=optimizer.state_dict(),
        scheduler_state=scheduler.state_dict(),
        rng_state=rng_state,
        train_losses=train_losses,
        test_losses=test_losses,
    )
    save_checkpoint(ckpt, run_dir / f"checkpoint_{epoch:06d}.pt")


# ----------------------------- the step -----------------------------


@dataclass
class TrainingData:
    """A dataset's tensors on the training device.

    Train/test splits are sliced lazily and cached by tensor identity and
    in-place version so repeated steps avoid per-step boolean-mask allocation
    while staying safe if a caller reassigns or mutates ``inputs`` / ``labels``.
    """

    inputs: torch.Tensor
    labels: torch.Tensor
    train_mask: torch.Tensor
    test_mask: torch.Tensor
    n_answer_tokens: int
    _cache_key: tuple[int, ...] | None = field(default=None, init=False, repr=False, compare=False)
    _train_split: tuple[torch.Tensor, torch.Tensor] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _test_split: tuple[torch.Tensor, torch.Tensor] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def _ensure_splits(self) -> None:
        key = (
            id(self.inputs),
            self.inputs._version,
            id(self.labels),
            self.labels._version,
            id(self.train_mask),
            self.train_mask._version,
            id(self.test_mask),
            self.test_mask._version,
        )
        if self._cache_key != key:
            self._train_split = (
                self.inputs[self.train_mask].contiguous(),
                self.labels[self.train_mask].contiguous(),
            )
            self._test_split = (
                self.inputs[self.test_mask].contiguous(),
                self.labels[self.test_mask].contiguous(),
            )
            self._cache_key = key

    def train_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-sliced ``(x_train, y_train)`` tensors on the training device."""
        self._ensure_splits()
        assert self._train_split is not None
        return self._train_split

    def test_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-sliced ``(x_test, y_test)`` tensors on the training device."""
        self._ensure_splits()
        assert self._test_split is not None
        return self._test_split

    @classmethod
    def of(cls, ds, device) -> TrainingData:
        return cls(
            ds.inputs.to(device),
            ds.labels.to(device),
            ds.train_mask.to(device),
            ds.test_mask.to(device),
            ds.n_answer_tokens,
        )


def make_optimizer(model, train_config: dict):
    """``(optimizer, scheduler)``: AdamW with linear warmup and optional cosine
    decay, from a training config (an :class:`ExperimentConfig` as a dict, or
    a checkpoint's ``train_config``)."""
    optimizer = optim.AdamW(
        model.parameters(),
        lr=train_config["lr"],
        weight_decay=train_config["weight_decay"],
        betas=(train_config.get("beta1", 0.9), train_config.get("beta2", 0.98)),
    )
    warmup = max(int(train_config.get("warmup_steps", 10)), 1)
    schedule = train_config.get("lr_schedule", "constant")
    if schedule == "constant":

        def lr_fn(s: int) -> float:
            return min(s / warmup, 1.0)

    elif schedule == "cosine":
        total = max(int(train_config.get("num_epochs", 1)), warmup + 1)
        min_ratio = float(train_config.get("lr_min_ratio", 0.1))

        def lr_fn(s: int) -> float:
            if s < warmup:
                return s / warmup
            progress = min((s - warmup) / (total - warmup), 1.0)
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    else:
        raise ValueError(f"Unknown lr_schedule {schedule!r}; expected 'constant' or 'cosine'")
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    return optimizer, scheduler


def train_step(
    model,
    optimizer,
    scheduler,
    data: TrainingData,
    use_float64: bool = True,
    *,
    batch_size: int = 0,
    generator: torch.Generator | None = None,
    compute_test: bool = True,
):
    """One training step (full-batch when ``batch_size <= 0``, else minibatch).

    Returns ``(train_loss, test_loss)`` evaluated before the step; ``test_loss``
    is ``None`` when ``compute_test=False``.
    """
    x_train, y_train = data.train_tensors()
    if 0 < batch_size < len(x_train):
        idx = torch.randint(0, len(x_train), (batch_size,), generator=generator)
        if x_train.device.type != "cpu":
            idx = idx.to(x_train.device)
        xb, yb = x_train[idx], y_train[idx]
    else:
        xb, yb = x_train, y_train

    train_loss = _loss_fn(model, xb, yb, data.n_answer_tokens, use_float64)
    if compute_test:
        x_test, y_test = data.test_tensors()
        with torch.no_grad():
            test_loss: float | None = _loss_fn(
                model, x_test, y_test, data.n_answer_tokens, use_float64
            ).item()
    else:
        test_loss = None
    train_loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return train_loss.item(), test_loss


def _run_epochs(
    model,
    optimizer,
    scheduler,
    data: TrainingData,
    epochs: range,
    *,
    cfg: ExperimentConfig,
    use_float64: bool,
    callbacks: Sequence[TrainingCallback],
    run_dir: Path,
    task: TaskSpec,
    train_config: dict,
    train_losses: list[float],
    test_losses: list[float],
    fine_grained_until: int = 0,
    batch_size: int = 0,
    rng: torch.Generator | None = None,
) -> tuple[int, list[torch.Tensor], list[int]]:
    """The epoch loop shared by :func:`train` and :func:`resume`: step, log, stop
    early, checkpoint. Appends to the loss lists; returns the last epoch run and
    the per-step W_E snapshots of the first ``fine_grained_until`` epochs."""
    start = time.time()
    early_stop_streak = 0
    last_epoch_done = epochs.start - 1
    fg_W_E: list[torch.Tensor] = []
    fg_epochs: list[int] = []
    eval_every = max(int(train_config.get("eval_every", 1)), 1)
    last_test_loss = test_losses[-1] if test_losses else float("nan")

    def save(epoch):
        rng_state = rng.get_state().clone() if rng is not None else None
        _save_checkpoint(
            run_dir, epoch, model, optimizer, scheduler, train_losses, test_losses, task,
            train_config, rng_state=rng_state,
        )  # fmt: skip

    for epoch in epochs:
        last_epoch_done = epoch
        if epoch < fine_grained_until:  # per-step W_E for the early window (epoch 0 = init)
            fg_W_E.append(model.embed.W_E.detach().cpu().clone())
            fg_epochs.append(epoch)

        need_test = (
            (not test_losses)
            or (epoch % eval_every == 0)
            or (epoch % cfg.log_every == 0)
            or (epoch % cfg.save_every == 0)
            or (epoch == epochs.stop - 1)
        )
        train_loss, fresh_test = train_step(
            model,
            optimizer,
            scheduler,
            data,
            use_float64,
            batch_size=batch_size,
            generator=rng,
            compute_test=need_test,
        )
        if fresh_test is not None:
            last_test_loss = fresh_test
        test_loss = last_test_loss
        train_losses.append(train_loss)
        test_losses.append(test_loss)

        for cb in callbacks:
            cb.on_epoch_end(epoch, model)

        if epoch % cfg.log_every == 0:
            print(
                f"epoch {epoch:6d} | log10 train {np.log10(train_loss):7.3f} | "
                f"log10 test {np.log10(test_loss):7.3f} | {time.time() - start:.1f}s"
            )

        if cfg.early_stop_loss > 0:
            if test_loss < cfg.early_stop_loss:
                early_stop_streak += 1
                if early_stop_streak >= cfg.early_stop_patience:
                    print(
                        f"Early stop at epoch {epoch}: test_loss < "
                        f"{cfg.early_stop_loss} for {cfg.early_stop_patience} epochs."
                    )
                    save(epoch)
                    break
            else:
                early_stop_streak = 0

        if (epoch % cfg.save_every == 0) or (epoch == epochs.stop - 1):
            save(epoch)
    return last_epoch_done, fg_W_E, fg_epochs


def _finish(run_dir, callbacks, train_losses, test_losses, last_epoch_done) -> dict:
    torch.save({"train_losses": train_losses, "test_losses": test_losses}, run_dir / "losses.pt")
    for cb in callbacks:
        cb.on_train_end(run_dir)
    print(f"Done. Final train loss {train_losses[-1]:.6f}, test loss {test_losses[-1]:.6f}")
    return {
        "epoch": last_epoch_done,
        "train_loss": train_losses[-1],
        "test_loss": test_losses[-1],
        "run_dir": str(run_dir),
    }


def _float64_on(device) -> bool:
    use_float64 = device.type != "mps"
    print(f"Device: {device}, high-precision (float64) loss: {use_float64}")
    if not use_float64:
        print(
            "WARNING: MPS doesn't support float64. Float32 cross-entropy may "
            "cause grokking-relevant loss spikes (see Nanda et al. appendix)."
        )
    return use_float64


# ----------------------------- public API -----------------------------


def train(cfg: ExperimentConfig, run_dir: Path, callbacks: Sequence[TrainingCallback] = ()) -> dict:
    """Train a fresh model under ``cfg`` and write artifacts to ``run_dir``.

    Returns the final (train_loss, test_loss) as a dict for convenience.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = pick_device(cfg.device)
    use_float64 = _float64_on(device)

    task = TaskSpec(
        task=cfg.task,
        modulus=cfg.modulus,
        frac_train=cfg.frac_train,
        seed=cfg.seed,
        params=cfg.task_params,
    )
    ds = task.build()
    data = TrainingData.of(ds, device)
    print(
        f"task={ds.task}, modulus={ds.modulus}, total={len(ds.inputs)}, "
        f"train={ds.n_train}, test={ds.n_test}, vocab={ds.vocab_size}"
    )

    model_dict = {**cfg.to_checkpoint_dict(), "d_vocab": ds.vocab_size}
    if model_dict["n_ctx"] < ds.seq_len:
        model_dict["n_ctx"] = ds.seq_len
    if model_dict.get("embed_type") == "angular" and model_dict.get("embed_modulus") is None:
        model_dict["embed_modulus"] = ds.modulus
    model_cfg = TransformerConfig.from_dict(model_dict)
    model = Transformer(model_cfg).to(device)
    _write_manifest(run_dir, task, model_cfg, cfg, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    train_config = cfg.to_checkpoint_dict()
    optimizer, scheduler = make_optimizer(model, train_config)
    train_losses: list[float] = []
    test_losses: list[float] = []
    rng = torch.Generator(device="cpu").manual_seed(cfg.seed) if cfg.batch_size > 0 else None

    for cb in callbacks:
        cb.on_train_start(run_dir, model, task, start_epoch=0)
    last_epoch_done, fg_W_E, fg_epochs = _run_epochs(
        model, optimizer, scheduler, data, range(cfg.num_epochs),
        cfg=cfg, use_float64=use_float64, callbacks=callbacks, run_dir=run_dir, task=task,
        train_config=train_config, train_losses=train_losses, test_losses=test_losses,
        fine_grained_until=cfg.fine_grained_until, batch_size=cfg.batch_size, rng=rng,
    )  # fmt: skip
    if fg_W_E:
        torch.save(
            {"W_E": torch.stack(fg_W_E), "epochs": torch.tensor(fg_epochs)},
            run_dir / "fine_grained.pt",
        )
        print(f"Saved fine-grained W_E ({len(fg_W_E)} steps): {run_dir / 'fine_grained.pt'}")
    return _finish(run_dir, callbacks, train_losses, test_losses, last_epoch_done)


def resume(
    cfg: ExperimentConfig,
    resume_ckpt: Path,
    additional_epochs: int,
    callbacks: Sequence[TrainingCallback] = (),
) -> dict:
    """Continue training from a checkpoint, appending to losses/metrics in place.

    The run_dir is inferred from the checkpoint's parent directory. ``cfg`` is
    only used for the knobs that aren't already locked-in by the checkpoint
    (logging cadence, early-stop config, metrics_every).
    """
    resume_ckpt = Path(resume_ckpt)
    run_dir = resume_ckpt.parent

    print(f"Resuming from {resume_ckpt}")
    device = pick_device(cfg.device)
    use_float64 = _float64_on(device)

    # map_location lets a checkpoint written on a GPU resume on a CPU-only machine.
    rckpt = load_checkpoint(resume_ckpt, map_location=device)
    saved_cfg = rckpt.train_config
    task = rckpt.task
    data = TrainingData.of(task.build(), device)

    model = rckpt.build_model(device)
    model.train()

    optimizer, scheduler = make_optimizer(model, saved_cfg)
    optimizer.load_state_dict(rckpt.optimizer_state)
    if rckpt.scheduler_state is not None:
        scheduler.load_state_dict(rckpt.scheduler_state)
        # Constructing LambdaLR set every group's lr to base_lr * lambda(0) = 0, and
        # load_state_dict restores the step count but not the lr. Put it back, or the
        # first resumed step runs at lr 0.
        for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr(), strict=True):
            group["lr"] = lr
    else:
        for _ in range(rckpt.epoch + 1):
            scheduler.step()

    start_epoch = rckpt.epoch + 1
    train_losses = list(rckpt.train_losses)
    test_losses = list(rckpt.test_losses)
    batch_size = int(saved_cfg.get("batch_size", 0))
    rng: torch.Generator | None = None
    if batch_size > 0:
        rng = torch.Generator(device="cpu")
        if rckpt.rng_state is not None:
            rng.set_state(rckpt.rng_state.to(device="cpu", dtype=torch.uint8))
        else:
            rng.manual_seed(int(saved_cfg.get("seed", cfg.seed)) + start_epoch)
    print(f"Resuming at epoch {start_epoch}, training {additional_epochs} more.")

    for cb in callbacks:
        cb.on_train_start(run_dir, model, task, start_epoch=start_epoch)
    last_epoch_done, _, _ = _run_epochs(
        model, optimizer, scheduler, data, range(start_epoch, start_epoch + additional_epochs),
        cfg=cfg, use_float64=use_float64, callbacks=callbacks, run_dir=run_dir, task=task,
        train_config=_resumed_train_config(saved_cfg, cfg), train_losses=train_losses,
        test_losses=test_losses, batch_size=batch_size, rng=rng,
    )  # fmt: skip
    return _finish(run_dir, callbacks, train_losses, test_losses, last_epoch_done)
