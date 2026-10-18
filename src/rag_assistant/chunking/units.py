"""Structural units of a page: paragraphs, list items and Markdown tables.

Structure-aware and semantic chunking build chunks from whole units instead of cutting at a
character count. Line breaks inside a paragraph come from the PDF layout; paragraphs and list
items ("1.10. ...", "a) ...") are separated by blank lines or start with a list marker; tables
are consecutive lines starting with "|" (D-006).
"""

import re
from dataclasses import dataclass

from rag_assistant.chunking.assemble import Piece
from rag_assistant.chunking.fixed_size import split_text

# Start of a list item: "1.", "1.10.", "2)", "a)", "b.", "-", "•".
_LIST_ITEM = re.compile(r"^\s*(?:\d+(?:\.\d+)*[.)]|[a-zçğıöşü][.)]|[-•●▪])\s+")
# Markdown table separator row: "| --- | --- |".
_TABLE_SEPARATOR = re.compile(r"^\|\s*:?-{3,}")


@dataclass(frozen=True)
class Unit:
    """A span of the page text that should not be cut.

    Attributes:
        start: Start offset in the page text.
        end: End offset (exclusive, without the trailing line break).
        kind: "text" (paragraph or list item) or "table".
    """

    start: int
    end: int
    kind: str

    @property
    def length(self) -> int:
        """Length in characters."""
        return self.end - self.start


def find_units(text: str, start: int = 0, end: int | None = None) -> list[Unit]:
    """Split ``text[start:end]`` into paragraphs, list items and tables, in order.

    Args:
        text: Page text.
        start: Offset where the region starts.
        end: Offset where the region ends (default: end of the text).

    Returns:
        Units with offsets into ``text``; blank lines are not part of any unit.
    """
    end = len(text) if end is None else end
    units: list[Unit] = []
    unit_start: int | None = None
    unit_end = start
    kind = "text"
    offset = start
    for line in text[start:end].splitlines(keepends=True):
        content = line.rstrip("\r\n")
        line_start, line_end = offset, offset + len(content)
        offset += len(line)
        stripped = content.strip()
        if not stripped:
            if unit_start is not None:
                units.append(Unit(unit_start, unit_end, kind))
                unit_start = None
            continue
        line_kind = "table" if stripped.startswith("|") else "text"
        starts_new = (
            unit_start is None
            or line_kind != kind
            or (line_kind == "text" and _LIST_ITEM.match(content))
        )
        if starts_new:
            if unit_start is not None:
                units.append(Unit(unit_start, unit_end, kind))
            unit_start, kind = line_start, line_kind
        unit_end = line_end
    if unit_start is not None:
        units.append(Unit(unit_start, unit_end, kind))
    return units


def split_table(text: str, unit: Unit, max_chars: int) -> list[Piece]:
    """Split a long Markdown table into row groups that each repeat the header rows.

    Every piece after the first starts with the header row (and separator row), so a chunk with
    only "| ADANA | KOZAN ... |" still says which column is the address.
    """
    lines = text[unit.start : unit.end].split("\n")
    starts = []
    offset = unit.start
    for line in lines:
        starts.append(offset)
        offset += len(line) + 1
    ends = [s + len(line) for s, line in zip(starts, lines, strict=True)]
    header_count = 2 if len(lines) > 1 and _TABLE_SEPARATOR.match(lines[1].strip()) else 1
    header = "\n".join(lines[:header_count])

    def piece(first: int, last: int) -> Piece:
        body = text[starts[first] : ends[last]]
        return Piece(starts[first], ends[last], body if first == 0 else f"{header}\n{body}")

    pieces: list[Piece] = []
    first = 0  # first line of the current piece
    for i in range(len(lines)):
        prefix = 0 if first == 0 else len(header) + 1
        too_long = prefix + ends[i] - starts[first] > max_chars
        # The first piece keeps the header and at least one row, later pieces at least one row.
        has_rows = i > first if first > 0 else i > header_count
        if too_long and has_rows:
            pieces.append(piece(first, i - 1))
            first = i
    pieces.append(piece(first, len(lines) - 1))
    return pieces


def split_oversized(text: str, unit: Unit, max_chars: int, overlap: int) -> list[Piece]:
    """Split a unit longer than ``max_chars``: tables by rows, text with ``split_text``."""
    if unit.kind == "table":
        return split_table(text, unit, max_chars)
    body = text[unit.start : unit.end]
    return [
        Piece(unit.start + s, unit.start + e, body[s:e])
        for s, e in split_text(body, max_chars, overlap)
    ]


def piece_from_units(text: str, units: list[Unit]) -> Piece:
    """One piece spanning consecutive units (the text between them is kept as is)."""
    start, end = units[0].start, units[-1].end
    return Piece(start, end, text[start:end])


def merge_short_tail(text: str, pieces: list[Piece], min_chars: int, max_chars: int) -> list[Piece]:
    """Join the last piece of a page with the previous one if it is shorter than ``min_chars``.

    The end of a page often holds a heading whose section starts on the next page, or the first
    half of a sentence that continues there; alone they make useless chunks. Pieces with added
    text (repeated table headers) are not merged.
    """
    if len(pieces) < 2:
        return pieces
    previous, last = pieces[-2], pieces[-1]
    plain = all(p.text == text[p.start : p.end] for p in (previous, last))
    if plain and last.end - last.start < min_chars and last.end - previous.start <= max_chars:
        return [*pieces[:-2], Piece(previous.start, last.end, text[previous.start : last.end])]
    return pieces
