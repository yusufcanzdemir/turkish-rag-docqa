"""Retriever that re-ranks the candidates of another retriever."""

from rag_assistant.reranking.base import Reranker
from rag_assistant.retrieval.base import Retriever
from rag_assistant.vectorstore.base import SearchResult, abstention_score


class RerankingRetriever:
    """Take the top candidates of a base retriever and reorder them with a reranker.

    Re-ranking can only reorder what the base retriever found: a chunk outside the first
    ``candidates`` results is never seen by the reranker.

    Args:
        base: First-stage retriever (dense, BM25 or hybrid).
        reranker: Model that scores (query, chunk text) pairs.
        candidates: Results taken from the base retriever before re-ranking.
    """

    def __init__(self, base: Retriever, reranker: Reranker, candidates: int = 20) -> None:
        """Store the components."""
        if candidates < 1:
            raise ValueError("candidates must be positive")
        self.base = base
        self.reranker = reranker
        self.candidates = candidates

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        """Return the k candidates with the highest reranker score, best first.

        ``score`` becomes the reranker score; ``gate_score`` keeps the score the base retriever
        gave to the abstention threshold (the best dense cosine for dense and hybrid retrieval),
        so the calibrated threshold stays valid.
        """
        candidates = self.base.retrieve(query, max(k, self.candidates))
        if not candidates:
            return []
        gate = abstention_score(candidates)
        scores = self.reranker.score(query, [c.chunk.text for c in candidates])
        # sorted() is stable: equal reranker scores keep the base retriever's order.
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])[:k]
        return [SearchResult(candidates[i].chunk, scores[i], gate_score=gate) for i in order]
