"""Common interface for embedding models."""

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Interface every embedding model wrapper must follow.

    Queries and passages are embedded by separate methods because asymmetric
    retrieval models (e.g. E5) encode them differently.
    """

    @property
    def dimension(self) -> int:
        """Length of the embedding vectors."""
        ...

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Embed search queries.

        Args:
            texts: Query texts.

        Returns:
            Array of shape (len(texts), dimension), L2-normalized.
        """
        ...

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed document passages (chunks).

        Args:
            texts: Passage texts.

        Returns:
            Array of shape (len(texts), dimension), L2-normalized.
        """
        ...
