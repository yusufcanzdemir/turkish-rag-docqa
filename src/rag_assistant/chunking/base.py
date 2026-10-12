"""Chunk data structure and the common interface for chunkers."""

from dataclasses import dataclass
from typing import Protocol

from rag_assistant.ingestion.base import PageText


@dataclass(frozen=True)
class Chunk:
    """A retrievable piece of a document with the metadata needed for citations.

    Attributes:
        chunk_id: Deterministic id, e.g. ``basvuru_kilavuz06022026-p006-c02``.
        source: PDF file name.
        title: Document title.
        year: Document year.
        page: 1-based physical page number (chunks never span pages).
        section: Section covering most of the chunk (last heading before its midpoint),
            e.g. "2.1", if any.
        section_title: Title of that section, if any.
        text: Chunk text.
    """

    chunk_id: str
    source: str
    title: str
    year: int | None
    page: int
    section: str | None
    section_title: str | None
    text: str


class Chunker(Protocol):
    """Interface every chunking strategy must follow."""

    def chunk(self, pages: list[PageText]) -> list[Chunk]:
        """Split the pages of one document into chunks.

        Args:
            pages: Cleaned pages of a single document, in page order.

        Returns:
            Chunks in document order.
        """
        ...
