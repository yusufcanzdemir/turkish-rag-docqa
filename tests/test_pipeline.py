"""Unit tests for building components from a config (no models loaded)."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from rag_assistant.chunking.base import Chunk
from rag_assistant.pipeline import (
    PipelineConfig,
    build_chunks,
    build_store_from_config,
    digest,
    ensure_chunks,
    index_is_current,
    index_signature,
    open_index,
)

PAGE = {"source": "doc.pdf", "title": "Doc", "year": 2026, "page": 1, "text": "Sınav ücreti. " * 20}


def _write_pages(processed: Path, pages: list[dict]) -> None:
    (processed / "pages").mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(p, ensure_ascii=False) for p in pages]
    (processed / "pages" / "doc.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _config(
    tmp_path: Path,
    name: str = "a",
    chunk_size: int = 100,
    ef: int = 500,
    precision: dict | None = None,
) -> PipelineConfig:
    embedding = {"model_name": "fake-model", "passage_prefix": ""}
    embedding.update(precision if precision is not None else {"fp16": True})
    data = {
        "paths": {"processed_dir": str(tmp_path / "processed")},
        "chunking": {"strategy": "fixed_size", "chunk_size": chunk_size, "overlap": 20},
        "embedding": embedding,
        "vectorstore": {
            "backend": "chroma",
            "path": str(tmp_path / "chroma"),
            "hnsw_ef_search": ef,
        },
    }
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return PipelineConfig(path)


@pytest.fixture(autouse=True)
def pages(tmp_path: Path) -> None:
    _write_pages(tmp_path / "processed", [PAGE])


def test_digest_ignores_key_order() -> None:
    assert digest({"a": 1, "b": [1, 2]}) == digest({"b": [1, 2], "a": 1})
    assert digest({"a": 1}) != digest({"a": 2})


def test_chunks_path_depends_on_settings_and_pages_not_on_name(tmp_path: Path) -> None:
    first = _config(tmp_path, name="first").chunks_path

    assert _config(tmp_path, name="second").chunks_path == first
    assert first.name.startswith("fixed_size-")
    assert _config(tmp_path, chunk_size=200).chunks_path != first

    _write_pages(tmp_path / "processed", [{**PAGE, "text": "Başka bir metin."}])
    assert _config(tmp_path).chunks_path != first


def test_ensure_chunks_builds_once(tmp_path: Path) -> None:
    config = _config(tmp_path)

    path = ensure_chunks(config)
    built = path.stat().st_mtime_ns
    assert path.is_file() and len(build_chunks(config)) > 0
    path.touch()
    ensure_chunks(config)  # existing file is kept
    assert path.stat().st_mtime_ns >= built


def _build_index(config: PipelineConfig) -> None:
    ensure_chunks(config)
    store = build_store_from_config(config)
    store.reset(metadata=index_signature(config))
    chunk = Chunk("a", "doc.pdf", "Doc", 2026, 1, None, None, "metin")
    store.add([chunk], np.array([[1.0, 0.0]], dtype=np.float32))


def test_open_index_accepts_matching_settings(tmp_path: Path) -> None:
    config = _config(tmp_path)
    assert not index_is_current(config)
    _build_index(config)

    assert index_is_current(config)
    assert open_index(config).count() == 1


def test_changed_index_settings_use_a_new_index(tmp_path: Path) -> None:
    # A changed setting must never reuse the old vectors (Chroma would ignore a new ef_search).
    old = _config(tmp_path, ef=100)
    _build_index(old)
    new = _config(tmp_path, ef=500)

    assert new.index_name != old.index_name
    assert not index_is_current(new)
    with pytest.raises(RuntimeError, match="is empty"):
        open_index(new)


def test_index_with_other_metadata_is_rejected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    ensure_chunks(config)
    build_store_from_config(config).reset(metadata={"embedding_model": "other"})
    store = build_store_from_config(config)
    chunk = Chunk("a", "doc.pdf", "Doc", 2026, 1, None, None, "metin")
    store.add([chunk], np.array([[1.0, 0.0]], dtype=np.float32))

    with pytest.raises(RuntimeError, match="different settings"):
        open_index(config)


def test_bf16_gets_its_own_index_and_old_names_stay(tmp_path: Path) -> None:
    fp16 = _config(tmp_path)
    bf16 = _config(tmp_path, precision={"bf16": True})
    unset = _config(tmp_path, precision={"fp16": True, "bf16": False})

    assert "bf16" not in index_signature(fp16)
    assert index_signature(bf16)["bf16"] == "True"
    assert bf16.index_name != fp16.index_name
    assert unset.index_name == fp16.index_name  # existing indexes keep their names
