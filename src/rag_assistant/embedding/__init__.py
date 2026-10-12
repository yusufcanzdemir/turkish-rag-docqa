"""Embedding model wrappers."""

from typing import Any

from rag_assistant.embedding.base import Embedder
from rag_assistant.embedding.sentence_transformer import SentenceTransformerEmbedder

EMBEDDERS: dict[str, type] = {
    "sentence_transformers": SentenceTransformerEmbedder,
}


def build_embedder(backend: str, **options: Any) -> Embedder:
    """Create the embedder selected in the config.

    Args:
        backend: Backend name, a key of ``EMBEDDERS``.
        **options: Keyword arguments passed to the embedder constructor.

    Returns:
        An embedder instance.

    Raises:
        ValueError: If the backend is unknown.
    """
    try:
        embedder_cls = EMBEDDERS[backend]
    except KeyError:
        raise ValueError(f"Unknown embedder '{backend}'. Available: {sorted(EMBEDDERS)}") from None
    return embedder_cls(**options)
