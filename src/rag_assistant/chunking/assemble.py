"""Turning per-page text pieces into chunks with citation metadata.

Every chunking strategy only decides how one page is split into pieces; this module adds what
all strategies share: section labels from the table of contents, the low-text filter, chunk ids
and, optionally, the section heading in front of the chunk text.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from rag_assistant.chunking.base import Chunk
from rag_assistant.chunking.sections import Heading, find_headings, parse_toc
from rag_assistant.ingestion.base import PageText

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Piece:
    """Text of one future chunk and the page span it covers.

    Attributes:
        start: Start offset in the page text (used to find the covering section).
        end: End offset in the page text.
        text: Chunk text; usually ``page.text[start:end]``, but a strategy may add text
            (e.g. a repeated table header).
    """

    start: int
    end: int
    text: str


# Splits one page into pieces, given the section headings found on it.
PageSplitter = Callable[[PageText, list[Heading]], list[Piece]]


def word_ratio(text: str) -> float:
    """Share of real words (at least 2 letters) among the alphanumeric tokens of a text.

    Sample answer sheets ("A B C D E 17 17 ...") score close to 0, while prose,
    Markdown tables and code lists ("010 Adana - Merkez") score above 0.5.
    Tokens without any letter or digit ("|", "---", "✓") are ignored.
    """
    tokens = [t for t in text.split() if any(c.isalnum() for c in t)]
    if not tokens:
        return 0.0
    return sum(sum(c.isalpha() for c in t) >= 2 for t in tokens) / len(tokens)


def section_header(heading: Heading) -> str:
    """Heading line put in front of a chunk, e.g. "2.1 BAŞVURU KOŞULLARI"."""
    return f"{heading.number} {heading.title}".strip()


def assemble_chunks(
    pages: list[PageText],
    split_page: PageSplitter,
    min_word_ratio: float = 0.3,
    prepend_section: bool = False,
    prepend_title: bool = False,
) -> list[Chunk]:
    """Split the pages of one document with ``split_page`` and build chunks.

    Args:
        pages: Cleaned pages of a single document, in page order.
        split_page: Strategy-specific page splitter.
        min_word_ratio: Pieces with a lower share of real words (see ``word_ratio``),
            e.g. sample answer sheets, are dropped.
        prepend_section: Put the covering section heading in front of the chunk text, so that
            embeddings and BM25 also see what the chunk is about.
        prepend_title: Put the document title (e.g. "2026 ... (YDS/2) Kılavuzu") in front of
            the chunk text, before the section heading: guides of different exams share
            nearly identical sections, and the exam name is often only in the title.

    Returns:
        Chunks in document order; ids are ``<file stem>-p<page>-c<index>``.
    """
    toc = parse_toc([p.text for p in pages])
    current: Heading | None = None  # section carried over from previous pages
    chunks: list[Chunk] = []
    dropped = 0

    for page in pages:
        headings = find_headings(page.text, toc)
        index = 0
        for piece in split_page(page, headings):
            # Section covering most of the piece: last heading before its midpoint.
            midpoint = (piece.start + piece.end) // 2
            for heading in headings:
                if heading.offset <= midpoint:
                    current = heading
            text = piece.text.strip()
            if not text or word_ratio(text) < min_word_ratio:
                dropped += 1
                continue
            # Only for a heading outside the chunk (earlier on the page or on a previous page).
            contains_heading = current in headings and current.offset >= piece.start
            if prepend_section and current and not contains_heading:
                text = f"{section_header(current)}\n{text}"
            if prepend_title:
                text = f"{page.title}\n{text}"
            chunks.append(
                Chunk(
                    chunk_id=f"{Path(page.source).stem}-p{page.page:03d}-c{index:02d}",
                    source=page.source,
                    title=page.title,
                    year=page.year,
                    page=page.page,
                    section=current.number if current else None,
                    section_title=current.title if current else None,
                    text=text,
                )
            )
            index += 1
        # Headings after the last piece start still apply to the next page.
        if headings:
            current = headings[-1]

    if pages:
        logger.info(
            "%s: %d chunks, %d dropped (low text), %d TOC entries",
            pages[0].source,
            len(chunks),
            dropped,
            len(toc),
        )
    return chunks
