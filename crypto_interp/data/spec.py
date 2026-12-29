"""TaskSpec: the values that fully determine a dataset."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .base import Dataset


def _freeze_value(v: Any) -> Any:
    if isinstance(v, Mapping):
        return tuple((str(k), _freeze_value(val)) for k, val in sorted(v.items()))
    if isinstance(v, (list, tuple)):
        return tuple(_freeze_value(x) for x in v)
    return v


def _thaw_value(v: Any) -> Any:
    if isinstance(v, tuple):
        if v and all(
            isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in v
        ):
            return {k: _thaw_value(val) for k, val in v}
        return [_thaw_value(x) for x in v]
    return v


def _freeze_params(
    params: Mapping[str, Any] | tuple[tuple[str, Any], ...] | None,
) -> tuple[tuple[str, Any], ...]:
    if not params:
        return ()
    if isinstance(params, Mapping):
        items = params.items()
    else:
        items = params
    return tuple((str(k), _freeze_value(v)) for k, v in sorted(items))


@dataclass(frozen=True)
class TaskSpec:
    """A task and its train/test split. ``build()`` is deterministic in these fields."""

    task: str
    modulus: int  # prime p for mul/fma; n for add; max modulus for varmod; q for lwe
    frac_train: float = 0.3
    seed: int = 0
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", _freeze_params(self.params))

    @property
    def params_dict(self) -> dict[str, Any]:
        """Task-specific parameters as a JSON-native dict."""
        return {k: _thaw_value(v) for k, v in self.params}

    @classmethod
    def from_dict(cls, d: dict) -> TaskSpec:
        """From a stored task dict; runs written before the rename call the modulus ``p``."""
        modulus = d["modulus"] if "modulus" in d else d["p"]
        return cls(
            task=d["task"],
            modulus=modulus,
            frac_train=d["frac_train"],
            seed=d["seed"],
            params=d.get("params") or (),
        )

    def to_dict(self) -> dict:
        out: dict[str, Any] = {
            "task": self.task,
            "modulus": self.modulus,
            "frac_train": self.frac_train,
            "seed": self.seed,
        }
        if self.params:
            out["params"] = self.params_dict
        return out

    def structure(self):
        """The task's algebraic structure, without building the full dataset."""
        from . import structure

        kw = self.params_dict
        if self.task == "lwe":
            kw = {**kw, "seed": self.seed}
        elif self.task in ("var_add", "var_mul"):
            kw = {**kw, "frac_train": self.frac_train}
        return structure(self.task, self.modulus, **kw)

    def build(self) -> Dataset:
        """Build the dataset. Deterministic in the spec and fast, so datasets
        are never cached to disk."""
        from . import build

        return build(
            task=self.task,
            modulus=self.modulus,
            frac_train=self.frac_train,
            seed=self.seed,
            **self.params_dict,
        )
