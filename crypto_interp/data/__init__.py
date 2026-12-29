"""Dataset registry. Add new tasks by creating a module with a ``build`` fn."""

from __future__ import annotations

from . import add, fma, lwe, mul, varmod  # avoid shadowing math.sqrt elsewhere
from . import sqrt as sqrt_mod
from .base import Dataset
from .spec import TaskSpec
from .structure import (
    AlgebraicStructure,
    CharIndex,
    CyclicStructure,
    FieldStructure,
    ModuleStructure,
    VariableModulusStructure,
)

_TASKS = {
    "mul": mul.build,
    "mul_units": mul.build_units,
    "add": add.build,
    "sqrt_of_product": sqrt_mod.build,
    "fma": fma.build,
    "var_add": varmod.build_add,
    "var_mul": varmod.build_mul,
    "lwe": lwe.build,
}

#: Tasks on the multiplicative group (Z/p)*.
MULTIPLICATIVE_TASKS = frozenset({"mul", "mul_units"})

#: Tasks that compute a cyclic group's operation, and so have a CyclicStructure.
GROUP_TASKS = MULTIPLICATIVE_TASKS | {"add"}

#: Tasks over a prime field F_p combining additive and multiplicative structure.
FIELD_TASKS = frozenset({"fma"})

#: Multi-modulus tasks where the modulus is supplied in the input sequence.
VARIABLE_MODULUS_TASKS = frozenset({"var_add", "var_mul"})

#: Learning With Errors / linear module tasks over Z_q^n.
LWE_TASKS = frozenset({"lwe"})


def group_order(task: str, modulus: int) -> int | None:
    """The order n of ``task``'s cyclic group at ``modulus`` (None for other tasks)."""
    if task in MULTIPLICATIVE_TASKS:
        return modulus - 1
    return modulus if task == "add" else None


def structure(task: str, modulus: int, **kwargs) -> AlgebraicStructure:
    """The algebraic structure ``task`` is defined on, at ``modulus``."""
    if task in MULTIPLICATIVE_TASKS:
        return CyclicStructure.multiplicative(modulus)
    if task == "add":
        return CyclicStructure.additive(modulus)
    if task == "fma":
        return FieldStructure.of(modulus)
    if task == "var_add":
        return varmod.make_structure("+", modulus, **kwargs)
    if task == "var_mul":
        return varmod.make_structure("×", modulus, **kwargs)
    if task == "lwe":
        return lwe.make_structure(modulus, **kwargs)
    raise ValueError(
        f"task {task!r} has no registered algebraic structure; known: "
        f"{sorted(GROUP_TASKS | FIELD_TASKS | VARIABLE_MODULUS_TASKS | LWE_TASKS)}"
    )


def build(task: str, **kwargs) -> Dataset:
    if task not in _TASKS:
        raise ValueError(f"Unknown task '{task}'. Known: {sorted(_TASKS)}")
    return _TASKS[task](**kwargs)


def available_tasks() -> list[str]:
    return sorted(_TASKS)


__all__ = [
    "AlgebraicStructure",
    "CharIndex",
    "CyclicStructure",
    "Dataset",
    "FIELD_TASKS",
    "FieldStructure",
    "GROUP_TASKS",
    "LWE_TASKS",
    "MULTIPLICATIVE_TASKS",
    "ModuleStructure",
    "TaskSpec",
    "VARIABLE_MODULUS_TASKS",
    "VariableModulusStructure",
    "available_tasks",
    "build",
    "group_order",
    "structure",
]
