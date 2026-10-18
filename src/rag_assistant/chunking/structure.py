"""Structure-aware chunking: whole paragraphs, list items and tables, split at section headings."""

from rag_assistant.chunking.assemble import Piece, assemble_chunks
from rag_assistant.chunking.base import Chunk
from rag_assistant.chunking.sections import Heading
from rag_assistant.chunking.units import (
    Unit,
    find_units,
    merge_short_tail,
    piece_from_units,
    split_oversized,
)
from rag_assistant.ingestion.base import PageText


class StructureChunker:
    """Chunks made of whole units that never cross a section heading or a page boundary.

    A page is cut at every section heading (see ``sections.find_headings``). Inside a section,
    consecutive units are packed into a chunk as long as it stays within ``max_chars``. A section
    shorter than ``min_chars`` (often a heading followed by a sub-heading) is joined with the
    next one. A single unit longer than ``max_chars`` is split: tables by rows with the header
    repeated, text with the fixed-size splitter.

    Args:
        max_chars: Maximum chunk length in characters (same limit as fixed-size chunking).
        min_chars: Sections shorter than this are merged with the following section.
        overlap: Overlap used only when an oversized text unit has to be cut.
        min_word_ratio: Chunks with a lower share of real words are dropped.
        prepend_section: Put the covering section heading in front of the chunk text.
        prepend_title: Put the document title in front of the chunk text.
    """

    def __init__(
        self,
        max_chars: int = 1000,
        min_chars: int = 200,
        overlap: int = 100,
        min_word_ratio: float = 0.3,
        prepend_section: bool = False,
        prepend_title: bool = False,
    ) -> None:
        """Validate and store chunking options."""
        if not 0 <= min_chars < max_chars or not 0 <= overlap < max_chars:
            raise ValueError("Require 0 <= min_chars < max_chars and 0 <= overlap < max_chars")
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.overlap = overlap
        self.min_word_ratio = min_word_ratio
        self.prepend_section = prepend_section
        self.prepend_title = prepend_title

    def _sections(self, text: str, headings: list[Heading]) -> list[list[Unit]]:
        """Units of the page grouped by section; short sections are joined with the next."""
        bounds = [0, *(h.offset for h in headings if h.offset > 0), len(text)]
        groups: list[list[Unit]] = []
        pending: list[Unit] = []
        for start, end in zip(bounds, bounds[1:], strict=False):
            pending += find_units(text, start, end)
            if pending and pending[-1].end - pending[0].start >= self.min_chars:
                groups.append(pending)
                pending = []
        if pending:
            groups.append(pending)
        return groups

    def _split_page(self, page: PageText, headings: list[Heading]) -> list[Piece]:
        text = page.text
        pieces: list[Piece] = []
        for units in self._sections(text, headings):
            current: list[Unit] = []
            for unit in units:
                if unit.length > self.max_chars:
                    if current:
                        pieces.append(piece_from_units(text, current))
                        current = []
                    pieces += split_oversized(text, unit, self.max_chars, self.overlap)
                    continue
                if current and unit.end - current[0].start > self.max_chars:
                    pieces.append(piece_from_units(text, current))
                    current = []
                current.append(unit)
            if current:
                pieces.append(piece_from_units(text, current))
        # A heading at the bottom of the page (its text starts on the next page) joins the
        # previous chunk instead of becoming a heading-only chunk.
        return merge_short_tail(text, pieces, self.min_chars, self.max_chars)

    def chunk(self, pages: list[PageText]) -> list[Chunk]:
        """Split the pages of one document into chunks, in document order."""
        return assemble_chunks(
            pages, self._split_page, self.min_word_ratio, self.prepend_section, self.prepend_title
        )
