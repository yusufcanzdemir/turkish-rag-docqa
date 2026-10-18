"""Semantic chunking: cut where consecutive sentences stop being similar.

Every page is split into sentences (tables stay whole, see ``units``). All sentences of a
document are embedded; the cosine distance between neighbours on the same page measures how
much the topic changes. A distance above the ``breakpoint_percentile`` of all distances in the
document is a breakpoint. Sentences are packed into chunks that end at a breakpoint once they
have ``min_chars``, or earlier if ``max_chars`` would be exceeded. Section headings play no role,
which is the difference to structure-aware chunking.
"""

import re
from typing import Any

import numpy as np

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
from rag_assistant.embedding.base import Embedder
from rag_assistant.ingestion.base import PageText
from rag_assistant.utils.text import turkish_lower

# End of a sentence: ".", "!", "?" or "…" (optionally followed by a closing quote or bracket),
# then whitespace and a capital letter, digit, opening quote or bracket.
_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]?(?=\s+[A-ZÇĞİÖŞÜ0-9\"'“‘(])")
# Tokens whose final dot is not a sentence end.
ABBREVIATIONS = frozenset(
    "vb vs vd bkz örn ör no nolu tel dr prof doç yrd av sn md sy s t.c a.ş ltd şti st".split()
)
_NUMBER = re.compile(r"^\(?\d+(?:[.,]\d+)*$")  # "1.10" (list number), "2.000"
_INITIALS = re.compile(r"^(?:[^\W\d_]\.)*[^\W\d_]$")  # "T.C", "A", "M.E.B"


def _is_sentence_end(text: str, dot: int) -> bool:
    """False if the punctuation at ``dot`` ends an abbreviation, initials or a list number."""
    if text[dot] != ".":
        return True
    token = text[:dot].rsplit(maxsplit=1)[-1] if text[:dot].strip() else ""
    token = token.lstrip("(\"'“")
    return not (
        turkish_lower(token) in ABBREVIATIONS or _NUMBER.match(token) or _INITIALS.match(token)
    )


def split_sentences(text: str, unit: Unit) -> list[Unit]:
    """Split a text unit into sentence units (offsets into the page text)."""
    body = text[unit.start : unit.end]
    sentences: list[Unit] = []
    start = 0
    for match in _SENTENCE_END.finditer(body):
        if not _is_sentence_end(body, match.start()):
            continue
        sentences.append(Unit(unit.start + start, unit.start + match.end(), "text"))
        start = match.end()
        while start < len(body) and body[start].isspace():
            start += 1
    if start < len(body):
        sentences.append(Unit(unit.start + start, unit.end, "text"))
    return sentences


class SemanticChunker:
    """Chunks whose boundaries follow drops in sentence-to-sentence similarity.

    Args:
        embedding: Options of the embedder used for the similarities (the ``embedding``
            config section format: backend, model_name, prefixes, device, ...).
        max_chars: Maximum chunk length in characters.
        min_chars: A chunk is only ended at a breakpoint once it is at least this long.
        breakpoint_percentile: Distances above this percentile of a document are breakpoints.
        overlap: Overlap used only when an oversized sentence has to be cut.
        min_word_ratio: Chunks with a lower share of real words are dropped.
        prepend_section: Put the covering section heading in front of the chunk text.
        prepend_title: Put the document title in front of the chunk text.
        embedder: Ready embedder (tests); built from ``embedding`` if None.
    """

    def __init__(
        self,
        embedding: dict[str, Any] | None = None,
        max_chars: int = 1000,
        min_chars: int = 200,
        breakpoint_percentile: float = 90,
        overlap: int = 100,
        min_word_ratio: float = 0.3,
        prepend_section: bool = False,
        prepend_title: bool = False,
        embedder: Embedder | None = None,
    ) -> None:
        """Validate options; the embedder is loaded on first use."""
        if not 0 <= min_chars < max_chars or not 0 < breakpoint_percentile < 100:
            raise ValueError("Require 0 <= min_chars < max_chars and 0 < percentile < 100")
        if embedder is None and not embedding:
            raise ValueError("SemanticChunker needs 'embedding' options or an embedder")
        self.embedding = dict(embedding or {})
        self.max_chars = max_chars
        self.min_chars = min_chars
        self.breakpoint_percentile = breakpoint_percentile
        self.overlap = overlap
        self.min_word_ratio = min_word_ratio
        self.prepend_section = prepend_section
        self.prepend_title = prepend_title
        self._embedder = embedder

    @property
    def embedder(self) -> Embedder:
        """The embedder, loaded on first use."""
        if self._embedder is None:
            # Imported here: it loads torch, which the other chunkers do not need.
            from rag_assistant.embedding import build_embedder

            options = dict(self.embedding)
            self._embedder = build_embedder(options.pop("backend"), **options)
        return self._embedder

    def _page_units(self, text: str) -> list[Unit]:
        units: list[Unit] = []
        for unit in find_units(text):
            units += [unit] if unit.kind == "table" else split_sentences(text, unit)
        return units

    def _pack(self, text: str, units: list[Unit], breaks: list[bool]) -> list[Piece]:
        """Pack units into pieces; ``breaks[i]`` is True if a breakpoint precedes unit i."""
        pieces: list[Piece] = []
        current: list[Unit] = []
        for unit, is_break in zip(units, breaks, strict=True):
            if unit.length > self.max_chars:
                if current:
                    pieces.append(piece_from_units(text, current))
                    current = []
                pieces += split_oversized(text, unit, self.max_chars, self.overlap)
                continue
            if current:
                long_enough = current[-1].end - current[0].start >= self.min_chars
                too_long = unit.end - current[0].start > self.max_chars
                if too_long or (is_break and long_enough):
                    pieces.append(piece_from_units(text, current))
                    current = []
            current.append(unit)
        if current:
            pieces.append(piece_from_units(text, current))
        # The first half of a sentence that continues on the next page joins the previous chunk.
        return merge_short_tail(text, pieces, self.min_chars, self.max_chars)

    def chunk(self, pages: list[PageText]) -> list[Chunk]:
        """Split the pages of one document into chunks, in document order."""
        page_units = [self._page_units(p.text) for p in pages]
        texts = [
            p.text[u.start : u.end]
            for p, units in zip(pages, page_units, strict=True)
            for u in units
        ]
        vectors = self.embedder.embed_passages(texts) if texts else np.zeros((0, 1))

        # Cosine distance to the previous unit on the same page (embeddings are normalised).
        distances: list[list[float]] = []
        row = 0
        for units in page_units:
            block = vectors[row : row + len(units)]
            row += len(units)
            distances.append((1.0 - (block[:-1] * block[1:]).sum(axis=1)).tolist())
        flat = [d for page in distances for d in page]
        threshold = float(np.percentile(flat, self.breakpoint_percentile)) if flat else 1.0

        pieces_by_page = {}
        for page, units, dists in zip(pages, page_units, distances, strict=True):
            breaks = [d > threshold for d in [0.0, *dists]][: len(units)]  # none before unit 0
            pieces_by_page[page.page] = self._pack(page.text, units, breaks)

        def split_page(page: PageText, headings: list[Heading]) -> list[Piece]:
            return pieces_by_page[page.page]

        return assemble_chunks(
            pages, split_page, self.min_word_ratio, self.prepend_section, self.prepend_title
        )
