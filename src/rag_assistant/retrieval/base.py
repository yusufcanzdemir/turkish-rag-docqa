"""Common interface for retrievers."""

from typing import Protocol

from rag_assistant.vectorstore.base import SearchResult


class Retriever(Protocol):
    """Interface every retrieval strategy (dense, BM25, hybrid) must follow."""

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        """Return the k best chunks for a query, best first.

        Args:
            query: User question.
            k: Number of chunks to return.

        Returns:
            Search results sorted by descending score.
        """
        ...
