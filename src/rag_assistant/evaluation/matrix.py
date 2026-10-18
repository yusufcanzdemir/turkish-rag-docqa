"""Experiment matrix: a base config and axes whose values patch it.

A matrix file looks like this::

    name: retrieval_screen
    base: configs/hybrid.yaml
    axes:
      retrieval:                      # axis name
        dense: {retrieval.strategy: dense}
        hybrid: {}                    # value name -> patch (empty: base unchanged)
      rerank:
        none: {}
        bge: {reranking: {enabled: true, backend: cross_encoder, ...}}

Every combination of one value per axis becomes a config. A patch maps dotted paths to values;
the value replaces whatever is at that path (a whole section for ``reranking``). Combinations
are named after their values in axis order, e.g. ``dense-bge``.
"""

import copy
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_assistant.utils.config import load_config

# Value names become part of folder names.
_VALUE_NAME = re.compile(r"^[A-Za-z0-9.]+$")


@dataclass(frozen=True)
class Combination:
    """One config of the matrix.

    Attributes:
        name: Value names joined with "-", e.g. "fixed-e5-hybrid-none".
        axes: Value name chosen on each axis.
        data: Full config (base with the patches applied).
    """

    name: str
    axes: dict[str, str]
    data: dict[str, Any]


@dataclass(frozen=True)
class Matrix:
    """A parsed matrix file.

    Attributes:
        name: Matrix name (used for the results folder).
        base: Path of the base config.
        axes: Axis name -> value name -> patch.
    """

    name: str
    base: Path
    axes: dict[str, dict[str, dict[str, Any]]]


def set_path(data: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``data["a"]["b"] = value`` for ``dotted = "a.b"``, creating missing sections."""
    *parents, leaf = dotted.split(".")
    node = data
    for key in parents:
        child = node.get(key)
        if not isinstance(child, dict):
            child = node[key] = {}
        node = child
    node[leaf] = copy.deepcopy(value)


def apply_patch(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``base`` with every dotted path of ``patch`` set."""
    data = copy.deepcopy(base)
    for dotted, value in patch.items():
        set_path(data, dotted, value)
    return data


def load_matrix(path: str | Path) -> Matrix:
    """Read and validate a matrix file.

    Raises:
        ValueError: If a required key is missing, an axis is empty or a value name is invalid.
    """
    raw = load_config(path)
    for key in ("name", "base", "axes"):
        if key not in raw:
            raise ValueError(f"{path}: missing '{key}'")
    axes: dict[str, dict[str, dict[str, Any]]] = {}
    for axis, values in raw["axes"].items():
        if not values:
            raise ValueError(f"{path}: axis '{axis}' has no values")
        for value, patch in values.items():
            if not _VALUE_NAME.match(str(value)):
                raise ValueError(f"{path}: value name '{value}' must match {_VALUE_NAME.pattern}")
            if patch is not None and not isinstance(patch, dict):
                raise ValueError(f"{path}: patch of '{axis}.{value}' must be a mapping")
        axes[axis] = {str(v): p or {} for v, p in values.items()}
    return Matrix(name=raw["name"], base=Path(raw["base"]), axes=axes)


def expand(base: dict[str, Any], axes: dict[str, dict[str, dict[str, Any]]]) -> list[Combination]:
    """All combinations of one value per axis, in axis order (the last axis changes fastest).

    Patches are applied in axis order, so a later axis wins if two set the same path.
    """
    names = list(axes)
    combinations = []
    for values in itertools.product(*(axes[a].items() for a in names)):
        data = base
        for _, patch in values:
            data = apply_patch(data, patch)
        combinations.append(
            Combination(
                name="-".join(value for value, _ in values),
                axes={axis: value for axis, (value, _) in zip(names, values, strict=True)},
                data=data,
            )
        )
    return combinations
