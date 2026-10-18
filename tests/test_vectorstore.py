from pathlib import Path

import numpy as np
import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.vectorstore.chroma_store import ChromaStore


def _chunk(cid: str, page: int, section: str | None) -> Chunk:
    return Chunk(
        chunk_id=cid,
        source="doc.pdf",
        title="Doc",
        year=2026,
        page=page,
        section=section,
        section_title="BAŞVURU" if section else None,
        text=f"metin {cid}",
    )


@pytest.fixture
def store(tmp_path: Path) -> ChromaStore:
    store = ChromaStore(tmp_path / "chroma", collection="test-index")
    store.reset(metadata={"embedding_model": "fake"})
    chunks = [_chunk("a", 1, "2.1"), _chunk("b", 2, None), _chunk("c", 3, "3")]
    vectors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    store.add(chunks, vectors)
    return store


def test_search_returns_most_similar_first_with_cosine_score(store: ChromaStore) -> None:
    query = np.array([0.8, 0.6, 0.0], dtype=np.float32)
    results = store.search(query, k=2)
    assert [r.chunk.chunk_id for r in results] == ["a", "b"]
    assert results[0].score == pytest.approx(0.8, abs=1e-4)
    assert results[1].score == pytest.approx(0.6, abs=1e-4)


def test_chunk_metadata_round_trips_including_none(store: ChromaStore) -> None:
    query = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    assert store.search(query, k=1)[0].chunk == _chunk("b", 2, None)


def test_reset_clears_vectors_and_stores_index_metadata(store: ChromaStore) -> None:
    assert store.count() == 3
    assert store.index_metadata() == {"embedding_model": "fake"}
    store.reset(metadata={"embedding_model": "other"})
    assert store.count() == 0
    assert store.index_metadata() == {"embedding_model": "other"}


def test_add_rejects_mismatched_lengths(store: ChromaStore) -> None:
    with pytest.raises(ValueError):
        store.add([_chunk("d", 4, None)], np.zeros((2, 3), dtype=np.float32))


def test_hnsw_ef_search_is_set_on_new_collections(tmp_path: Path) -> None:
    store = ChromaStore(tmp_path / "chroma", collection="test-index", hnsw_ef_search=500)
    store.reset()

    assert store.collection.configuration_json["hnsw"]["ef_search"] == 500
