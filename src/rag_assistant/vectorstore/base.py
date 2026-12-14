"""Search result type and the common interface for vector stores."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from rag_assistant.chunking.base import Chunk


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk with its similarity to the query.

    Attributes:
        chunk: The retrieved chunk.
        score: Relevance to the query, higher is better: cosine similarity for dense
            retrieval, BM25 score for sparse retrieval, RRF score for hybrid retrieval.
        gate_score: Score the layer-1 abstention threshold is compared with, when it differs
            from ``score``. Hybrid retrieval sets it to the best dense cosine similarity of the
            query, so the threshold calibrated on cosine scores stays valid.
    """

    chunk: Chunk
    score: float
    gate_score: float | None = None


def abstention_score(results: list[SearchResult]) -> float:
    """Score of a result list for the layer-1 "I don't know" threshold (0.0 if empty)."""
    if not results:
        return 0.0
    top = results[0]
    return top.gate_score if top.gate_score is not None else top.score


class VectorStore(Protocol):
    """Interface every vector database adapter must follow."""

    def reset(self, metadata: dict[str, str] | None = None) -> None:
        """Delete all stored vectors and start an empty index.

        Args:
            metadata: Index-level information to store, e.g. the embedding model name.
        """
        ...

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        """Store chunks with their embeddings (row i belongs to chunk i)."""
        ...

    def search(self, query_embedding: np.ndarray, k: int) -> list[SearchResult]:
        """Return the k most similar chunks, best first."""
        ...

    def count(self) -> int:
        """Number of stored chunks."""
        ...

    def index_metadata(self) -> dict[str, str]:
        """Index-level information stored by ``reset``."""
        ...

    def drop(self) -> None:
        """Delete the whole index (e.g. of a removed upload)."""
        ...
