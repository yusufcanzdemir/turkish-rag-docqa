"""PDF parsing and cleaning."""

from typing import Any

from rag_assistant.ingestion.base import Parser
from rag_assistant.ingestion.pymupdf_parser import PyMuPDFParser

PARSERS: dict[str, type] = {
    "pymupdf": PyMuPDFParser,
}


def build_parser(name: str, **options: Any) -> Parser:
    """Create the parser selected in the config.

    Args:
        name: Parser name, a key of ``PARSERS``.
        **options: Keyword arguments passed to the parser constructor.

    Returns:
        A parser instance.

    Raises:
        ValueError: If the name is unknown.
    """
    try:
        parser_cls = PARSERS[name]
    except KeyError:
        raise ValueError(f"Unknown parser '{name}'. Available: {sorted(PARSERS)}") from None
    return parser_cls(**options)
