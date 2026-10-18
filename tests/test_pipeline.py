"""Unit tests for building components from a config (no models loaded)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from rag_assistant.chunking.base import Chunk
from rag_assistant.pipeline import (
    PipelineConfig,
    build_store_from_config,
    index_signature,
    open_index,
)


def _config(tmp_path: Path, ef_search: int) -> PipelineConfig:
    data = {
        "paths": {"processed_dir": str(tmp_path / "processed")},
        "embedding": {"model_name": "fake-model", "passage_prefix": ""},
        "vectorstore": {
            "backend": "chroma",
            "path": str(tmp_path / "chroma"),
            "hnsw_ef_search": ef_search,
        },
    }
    path = tmp_path / "test_index.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return PipelineConfig(path)


def _build_index(config: PipelineConfig) -> None:
    store = build_store_from_config(config)
    store.reset(metadata=index_signature(config))
    chunk = Chunk("a", "doc.pdf", "Doc", 2026, 1, None, None, "metin")
    store.add([chunk], np.array([[1.0, 0.0]], dtype=np.float32))


def test_open_index_accepts_matching_settings(tmp_path: Path) -> None:
    config = _config(tmp_path, ef_search=500)
    _build_index(config)

    assert open_index(config).count() == 1


def test_open_index_rejects_index_built_with_other_ef_search(tmp_path: Path) -> None:
    # Chroma would silently keep the old value, so the signature must catch the change.
    _build_index(_config(tmp_path, ef_search=100))

    with pytest.raises(RuntimeError, match="different settings"):
        open_index(_config(tmp_path, ef_search=500))
