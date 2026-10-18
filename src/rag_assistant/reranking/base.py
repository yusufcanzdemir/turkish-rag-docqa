"""Common interface for rerankers."""

from typing import Protocol


class Reranker(Protocol):
    """Interface every re-ranking model must follow.

    A reranker reads the query and a passage together and returns a relevance score. This is
    slower than comparing two precomputed embeddings, so it is only applied to a short list of
    candidates found by a cheaper retriever.
    """

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Score how relevant each passage is to the query.

        Args:
            query: User question.
            passages: Candidate passage texts.

        Returns:
            One score per passage, in input order; higher is more relevant.
        """
        ...
