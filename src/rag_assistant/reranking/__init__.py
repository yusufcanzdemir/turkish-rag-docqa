"""Re-ranking of retrieved candidates with cross-encoders."""

from typing import Any

from rag_assistant.reranking.base import Reranker
from rag_assistant.reranking.cross_encoder import CrossEncoderReranker
from rag_assistant.reranking.retriever import RerankingRetriever

RERANKERS: dict[str, type] = {
    "cross_encoder": CrossEncoderReranker,
}


def build_reranker(backend: str, **options: Any) -> Reranker:
    """Create the reranker selected in the config.

    Args:
        backend: Backend name, a key of ``RERANKERS``.
        **options: Keyword arguments passed to the reranker constructor.

    Returns:
        A reranker instance.

    Raises:
        ValueError: If the backend is unknown.
    """
    try:
        reranker_cls = RERANKERS[backend]
    except KeyError:
        raise ValueError(f"Unknown reranker '{backend}'. Available: {sorted(RERANKERS)}") from None
    return reranker_cls(**options)


__all__ = ["RERANKERS", "CrossEncoderReranker", "Reranker", "RerankingRetriever", "build_reranker"]
