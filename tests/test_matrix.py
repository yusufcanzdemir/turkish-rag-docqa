from pathlib import Path

import pytest

from rag_assistant.evaluation.matrix import apply_patch, expand, load_matrix, set_path

BASE = {"retrieval": {"strategy": "hybrid", "top_k": 5}, "reranking": {"enabled": False}}


def test_set_path_creates_sections_and_replaces_values() -> None:
    data = {"retrieval": {"strategy": "hybrid"}}

    set_path(data, "retrieval.strategy", "dense")
    set_path(data, "retrieval.bm25.stemmer", "none")
    set_path(data, "top", 1)

    assert data == {"retrieval": {"strategy": "dense", "bm25": {"stemmer": "none"}}, "top": 1}


def test_apply_patch_does_not_change_base() -> None:
    patched = apply_patch(BASE, {"reranking": {"enabled": True, "model_name": "m"}})

    assert patched["reranking"] == {"enabled": True, "model_name": "m"}  # whole section replaced
    assert BASE["reranking"] == {"enabled": False}


def test_expand_builds_every_combination_in_axis_order() -> None:
    axes = {
        "retrieval": {"dense": {"retrieval.strategy": "dense"}, "hybrid": {}},
        "rerank": {"none": {}, "bge": {"reranking.enabled": True}},
    }

    combinations = expand(BASE, axes)

    assert [c.name for c in combinations] == [
        "dense-none",
        "dense-bge",
        "hybrid-none",
        "hybrid-bge",
    ]
    dense_bge = combinations[1]
    assert dense_bge.axes == {"retrieval": "dense", "rerank": "bge"}
    assert dense_bge.data["retrieval"] == {"strategy": "dense", "top_k": 5}
    assert dense_bge.data["reranking"] == {"enabled": True}
    assert combinations[2].data == BASE


def test_later_axis_wins_on_the_same_path() -> None:
    axes = {"a": {"x": {"retrieval.top_k": 3}}, "b": {"y": {"retrieval.top_k": 10}}}

    assert expand(BASE, axes)[0].data["retrieval"]["top_k"] == 10


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "matrix.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_matrix(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "name: m\nbase: configs/hybrid.yaml\naxes:\n"
        "  retrieval:\n    dense: {retrieval.strategy: dense}\n    hybrid:\n",
    )

    matrix = load_matrix(path)

    assert matrix.name == "m" and matrix.base == Path("configs/hybrid.yaml")
    assert matrix.axes == {"retrieval": {"dense": {"retrieval.strategy": "dense"}, "hybrid": {}}}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("base: b\naxes: {a: {x: {}}}\n", "missing 'name'"),
        ("name: m\nbase: b\naxes: {a: {}}\n", "no values"),
        ("name: m\nbase: b\naxes: {a: {bad-name: {}}}\n", "value name"),
        ("name: m\nbase: b\naxes: {a: {x: 3}}\n", "must be a mapping"),
    ],
)
def test_load_matrix_rejects_invalid_files(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_matrix(_write(tmp_path, text))
