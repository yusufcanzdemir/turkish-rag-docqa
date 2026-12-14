"""Vector store backed by a persistent local Chroma database."""

import logging
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from rag_assistant.chunking.base import Chunk
from rag_assistant.vectorstore.base import SearchResult

logger = logging.getLogger(__name__)

# Chunk fields stored as Chroma metadata (chunk_id is the record id, text the document).
_METADATA_FIELDS = ("source", "title", "year", "page", "section", "section_title")


# chromadb (1.5.9) shares one "system" per database folder between clients and creates it without
# a lock: two threads opening a client at the same time (the UI's pipeline loader and its setup
# check at start-up) make one of them fail and drop the shared system, and the other then fails
# with KeyError. Opening clients one at a time avoids it; using an open client is thread-safe.
_CLIENT_LOCK = threading.Lock()


def open_persistent_client(path: str | Path) -> Any:
    """Open a persistent Chroma client (telemetry off), one thread at a time.

    Imported here: chromadb takes seconds to import and is only needed with an index.
    """
    import chromadb
    from chromadb.config import Settings

    with _CLIENT_LOCK:
        # Telemetry off: nothing about the local index is sent anywhere.
        return chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )


def _to_metadata(chunk: Chunk) -> dict[str, Any]:
    # Chroma rejects None values, so missing fields are left out and restored on read.
    values = asdict(chunk)
    return {key: values[key] for key in _METADATA_FIELDS if values[key] is not None}


def _to_chunk(chunk_id: str, text: str, metadata: dict[str, Any]) -> Chunk:
    return Chunk(chunk_id=chunk_id, text=text, **{k: metadata.get(k) for k in _METADATA_FIELDS})


class ChromaStore:
    """Store chunk embeddings in a Chroma collection using cosine distance.

    Embeddings are computed by our own embedder, so Chroma's built-in embedding
    function is disabled.

    Chroma searches an approximate HNSW graph. ``hnsw_ef_search`` is the size of the candidate
    list kept while walking the graph: with Chroma's default (100) the best chunk was missed for
    1 of 35 evaluation queries (cosine 0.8061 instead of 0.8102), enough to flip the abstention
    threshold for a borderline question. 500 matched exact search on all of them (D-021).
    The value is fixed when the collection is created; Chroma ignores it when an existing
    collection is opened, so changing it requires rebuilding the index.

    Args:
        path: Folder of the persistent database.
        collection: Collection name (3-512 chars of ``[a-zA-Z0-9._-]``); one per config.
        hnsw_ef_search: HNSW search breadth (higher = closer to exact search, slower).
    """

    def __init__(self, path: str | Path, collection: str, hnsw_ef_search: int = 100) -> None:
        """Open (or create) the database and the collection."""
        self.path = Path(path)
        self.collection_name = collection
        self.hnsw_ef_search = hnsw_ef_search
        self.client = open_persistent_client(self.path)
        self.collection = self._get_or_create()

    def _get_or_create(self, metadata: dict[str, str] | None = None) -> Any:
        return self.client.get_or_create_collection(
            self.collection_name,
            configuration={"hnsw": {"space": "cosine", "ef_search": self.hnsw_ef_search}},
            metadata=metadata,
            embedding_function=None,
        )

    def reset(self, metadata: dict[str, str] | None = None) -> None:
        """Delete all stored vectors and start an empty index."""
        if self.collection_name in [c.name for c in self.client.list_collections()]:
            self.client.delete_collection(self.collection_name)
        self.collection = self._get_or_create(metadata)

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Store chunks with their embeddings in batches."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        batch = self.client.get_max_batch_size()
        for start in range(0, len(chunks), batch):
            part = chunks[start : start + batch]
            self.collection.add(
                ids=[c.chunk_id for c in part],
                embeddings=embeddings[start : start + batch],
                documents=[c.text for c in part],
                metadatas=[_to_metadata(c) for c in part],
            )

    def search(self, query_embedding: np.ndarray, k: int) -> list[SearchResult]:
        """Return the k most similar chunks, best first."""
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(chunk=_to_chunk(cid, text, meta), score=1.0 - distance)
            for cid, text, meta, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]

    def count(self) -> int:
        """Number of stored chunks."""
        return self.collection.count()

    def index_metadata(self) -> dict[str, str]:
        """Index-level information stored by ``reset``."""
        return dict(self.collection.metadata or {})

    def drop(self) -> None:
        """Delete the collection (the database folder stays)."""
        if self.collection_name in [c.name for c in self.client.list_collections()]:
            self.client.delete_collection(self.collection_name)

    def get_embeddings(self, ids: list[str]) -> np.ndarray:
        """Stored embeddings of the given chunk ids, in the order of ``ids``.

        Raises:
            KeyError: If an id is not in the collection.
        """
        found: dict[str, np.ndarray] = {}
        batch = self.client.get_max_batch_size()
        for start in range(0, len(ids), batch):
            part = self.collection.get(ids=ids[start : start + batch], include=["embeddings"])
            found.update(zip(part["ids"], part["embeddings"], strict=True))
        missing = [i for i in ids if i not in found]
        if missing:
            raise KeyError(f"{len(missing)} ids not in the index, e.g. {missing[:3]}")
        return np.asarray([found[i] for i in ids], dtype=np.float32)
