"""Fixed-size chunking with overlap, breaking at natural boundaries."""

from rag_assistant.chunking.assemble import Piece, assemble_chunks, word_ratio
from rag_assistant.chunking.base import Chunk
from rag_assistant.chunking.sections import Heading
from rag_assistant.ingestion.base import PageText

__all__ = ["FixedSizeChunker", "split_text", "word_ratio"]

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


class FixedSizeChunker:
    """Fixed-size, overlapping chunks that never cross page boundaries.

    Args:
        chunk_size: Maximum chunk length in characters.
        overlap: Characters shared by consecutive chunks of the same page.
        min_word_ratio: Chunks with a lower share of real words (see ``word_ratio``),
            e.g. sample answer sheets, are dropped.
        prepend_section: Put the covering section heading in front of the chunk text.
        prepend_title: Put the document title in front of the chunk text.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 200,
        min_word_ratio: float = 0.3,
        prepend_section: bool = False,
        prepend_title: bool = False,
    ) -> None:
        """Store chunking options."""
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_word_ratio = min_word_ratio
        self.prepend_section = prepend_section
        self.prepend_title = prepend_title

    def _split_page(self, page: PageText, headings: list[Heading]) -> list[Piece]:
        return [
            Piece(start, end, page.text[start:end])
            for start, end in split_text(page.text, self.chunk_size, self.overlap)
        ]

    def chunk(self, pages: list[PageText]) -> list[Chunk]:
        """Split the pages of one document into chunks, in document order."""
        return assemble_chunks(
            pages, self._split_page, self.min_word_ratio, self.prepend_section, self.prepend_title
        )
