"""Fixed-size chunking with overlap, breaking at natural boundaries."""

import logging
from pathlib import Path

from rag_assistant.chunking.base import Chunk
from rag_assistant.chunking.sections import Heading, find_headings, parse_toc
from rag_assistant.ingestion.base import PageText

logger = logging.getLogger(__name__)

# Preferred break points, best first: paragraph, line, word.
_SEPARATORS = ("\n\n", "\n", " ")


def split_text(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Split text into overlapping spans of at most ``chunk_size`` characters.

    A span ends at the last paragraph break, line break or space found in the second
    half of the window, so words (and Markdown table rows, when possible) are not cut.
    The next span starts ``overlap`` characters before the previous end, moved forward
    to the next word boundary.

    Args:
        text: Text to split.
        chunk_size: Maximum span length in characters.
        overlap: Approximate number of characters shared by consecutive spans.

    Returns:
        (start, end) offsets into ``text``.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Require chunk_size > 0 and 0 <= overlap < chunk_size")

    spans: list[tuple[int, int]] = []
    start, length = 0, len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window_start = start + chunk_size // 2
            for sep in _SEPARATORS:
                cut = text.rfind(sep, window_start, end)
                if cut != -1:
                    end = cut
                    break
        spans.append((start, end))
        if end >= length:
            break
        next_start = end - overlap
        if overlap:
            # Move forward to the start of a word so the chunk does not begin mid-word.
            boundary = text.find(" ", next_start, end)
            newline = text.find("\n", next_start, end)
            candidates = [i for i in (boundary, newline) if i != -1]
            next_start = min(candidates) + 1 if candidates else end
        start = max(next_start, start + 1)
    return spans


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


class FixedSizeChunker:
    """Fixed-size, overlapping chunks that never cross page boundaries.

    Args:
        chunk_size: Maximum chunk length in characters.
        overlap: Characters shared by consecutive chunks of the same page.
        min_word_ratio: Chunks with a lower share of real words (see ``word_ratio``),
            e.g. sample answer sheets, are dropped.
    """

    def __init__(self, chunk_size: int = 1000, overlap: int = 200, min_word_ratio: float = 0.3):
        """Store chunking options."""
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_word_ratio = min_word_ratio

    def chunk(self, pages: list[PageText]) -> list[Chunk]:
        """Split the pages of one document into chunks.

        Args:
            pages: Cleaned pages of a single document, in page order.

        Returns:
            Chunks in document order.
        """
        toc = parse_toc([p.text for p in pages])
        current: Heading | None = None  # section carried over from previous pages
        chunks: list[Chunk] = []
        dropped = 0

        for page in pages:
            headings = find_headings(page.text, toc)
            index = 0
            for start, end in split_text(page.text, self.chunk_size, self.overlap):
                # Section covering most of the chunk: last heading before its midpoint.
                midpoint = (start + end) // 2
                for heading in headings:
                    if heading.offset <= midpoint:
                        current = heading
                text = page.text[start:end].strip()
                if not text or word_ratio(text) < self.min_word_ratio:
                    dropped += 1
                    continue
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
            # Headings after the last chunk start still apply to the next page.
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
