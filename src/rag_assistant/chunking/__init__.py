"""Chunking strategies."""

from typing import Any

from rag_assistant.chunking.base import Chunker
from rag_assistant.chunking.fixed_size import FixedSizeChunker
from rag_assistant.chunking.semantic import SemanticChunker
from rag_assistant.chunking.structure import StructureChunker

CHUNKERS: dict[str, type] = {
    "fixed_size": FixedSizeChunker,
    "structure": StructureChunker,
    "semantic": SemanticChunker,
}


def build_chunker(name: str, **options: Any) -> Chunker:
    """Create the chunker selected in the config.

    Args:
        name: Strategy name, a key of ``CHUNKERS``.
        **options: Keyword arguments passed to the chunker constructor.

    Returns:
        A chunker instance.

    Raises:
        ValueError: If the name is unknown.
    """
    try:
        chunker_cls = CHUNKERS[name]
    except KeyError:
        raise ValueError(f"Unknown chunker '{name}'. Available: {sorted(CHUNKERS)}") from None
    return chunker_cls(**options)
