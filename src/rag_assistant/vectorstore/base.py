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
        score: Cosine similarity to the query (higher is more similar).
    """

    chunk: Chunk
    score: float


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
