"""Retriever that drops chunks whose text repeats a higher-ranked chunk."""

from rag_assistant.retrieval.base import Retriever
from rag_assistant.vectorstore.base import SearchResult


class DedupRetriever:
    """Keep only the best-ranked of chunks with identical text.

    Multi-page tables repeat their explanatory paragraph at the top of every page, and some pages
    occur in several guides; identical chunks would otherwise fill several of the few context
    slots with one passage. The base retriever is asked for twice as many results so that k
    distinct chunks usually remain. The first result is never dropped, so the abstention score
    is unchanged.

    Args:
        base: Retriever to deduplicate.
    """

    def __init__(self, base: Retriever) -> None:
        """Store the base retriever."""
        self.base = base

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        """Return up to k results with distinct texts, best first."""
        seen: set[str] = set()
        unique: list[SearchResult] = []
        for result in self.base.retrieve(query, 2 * k):
            if result.chunk.text not in seen:
                seen.add(result.chunk.text)
                unique.append(result)
        return unique[:k]
