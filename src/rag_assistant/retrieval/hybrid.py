"""Hybrid retrieval: dense and BM25 result lists merged with Reciprocal Rank Fusion (RRF).

    rrf(d) = sum over the lists that contain d of 1 / (rrf_k + rank of d in that list)

RRF uses ranks, not scores: cosine similarities (~0.8-0.9) and BM25 scores (~0-30) are on
different scales and cannot be added. rrf_k = 60 (the value of the original paper) damps the
difference between the very first ranks, so a chunk ranked well by both lists beats one ranked
first by only one of them.
"""

from rag_assistant.retrieval.base import Retriever
from rag_assistant.vectorstore.base import SearchResult


class HybridRetriever:
    """Fuse a dense and a sparse retriever with RRF.

    Args:
        dense: Dense retriever (its cosine scores feed the abstention threshold).
        sparse: Sparse retriever, e.g. BM25.
        candidates: Results taken from each list before fusing.
        rrf_k: RRF smoothing constant.
    """

    def __init__(
        self, dense: Retriever, sparse: Retriever, candidates: int = 20, rrf_k: int = 60
    ) -> None:
        """Store the components."""
        if candidates < 1 or rrf_k < 0:
            raise ValueError("candidates must be positive and rrf_k non-negative")
        self.dense = dense
        self.sparse = sparse
        self.candidates = candidates
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        """Return the k chunks with the highest RRF score, best first.

        Every result carries the best dense cosine similarity of the query as ``gate_score``.
        """
        depth = max(k, self.candidates)
        dense_results = self.dense.retrieve(query, depth)
        sparse_results = self.sparse.retrieve(query, depth)

        fused: dict[str, float] = {}
        chunks = {}
        for results in (dense_results, sparse_results):
            for rank, result in enumerate(results, start=1):
                chunk_id = result.chunk.chunk_id
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
                chunks[chunk_id] = result.chunk

        gate = dense_results[0].score if dense_results else 0.0
        # Ties (equal RRF) keep the order of first appearance, dense list first.
        best = sorted(fused, key=lambda cid: -fused[cid])[:k]
        return [SearchResult(chunks[cid], fused[cid], gate_score=gate) for cid in best]
