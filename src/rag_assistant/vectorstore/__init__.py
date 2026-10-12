"""Vector database adapters."""

from typing import Any

from rag_assistant.vectorstore.base import SearchResult, VectorStore
from rag_assistant.vectorstore.chroma_store import ChromaStore

__all__ = ["SearchResult", "VectorStore", "build_vector_store"]

VECTOR_STORES: dict[str, type] = {
    "chroma": ChromaStore,
}


def build_vector_store(backend: str, **options: Any) -> VectorStore:
    """Create the vector store selected in the config.

    Args:
        backend: Backend name, a key of ``VECTOR_STORES``.
        **options: Keyword arguments passed to the store constructor.

    Returns:
        A vector store instance.

    Raises:
        ValueError: If the backend is unknown.
    """
    try:
        store_cls = VECTOR_STORES[backend]
    except KeyError:
        raise ValueError(
            f"Unknown vector store '{backend}'. Available: {sorted(VECTOR_STORES)}"
        ) from None
    return store_cls(**options)
