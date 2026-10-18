"""Deciding which detected tables to trust and rendering them as Markdown.

``find_tables()`` is excellent on real grid tables but also fires on multi-column
lists (cells duplicated across many columns) and on framed text boxes or forms.
Tables that fail the checks below are dropped and the page keeps its plain text.
"""

import re
from dataclasses import dataclass, replace

from rag_assistant.ingestion.base import Line, RawPage, RawTable

# Tolerance (points) when testing whether a line lies inside a table bbox.
_BBOX_TOLERANCE = 2.0


@dataclass(frozen=True)
class TableFilter:
    """Thresholds for accepting a detected table.

    Attributes:
        max_cols: Tables wider than this are rejected (multi-column lists).
        max_duplicate_ratio: Maximum share of textual cells equal to their left neighbour.
    """

    max_cols: int = 8
    max_duplicate_ratio: float = 0.3


def _cell(value: str | None) -> str:
    return " ".join((value or "").split())


def duplicate_ratio(rows: list[list[str | None]]) -> float:
    """Share of textual cells that repeat the cell on their left.

    Only cells containing a letter are counted, so legitimately repeated short
    values such as "✓", "–" or "0,50" do not count as duplicates.
    """
    textual = duplicates = 0
    for row in rows:
        cells = [_cell(c) for c in row]
        for left, cell in zip([None, *cells], cells, strict=False):
            if not any(ch.isalpha() for ch in cell):
                continue
            textual += 1
            duplicates += cell == left
    return duplicates / textual if textual else 0.0


def rejection_reason(table: RawTable, table_filter: TableFilter) -> str | None:
    """Return why a table should be rejected, or None if it looks like a real table."""
    if len(table.rows) < 2:
        return "fewer than 2 rows"
    n_cols = max(len(r) for r in table.rows)
    if n_cols < 2:
        return "fewer than 2 columns"
    if n_cols > table_filter.max_cols:
        return f"{n_cols} columns > {table_filter.max_cols}"
    if not all(_cell(c) for c in table.rows[0]):
        return "empty header cell"
    ratio = duplicate_ratio(table.rows)
    if ratio > table_filter.max_duplicate_ratio:
        return f"duplicate ratio {ratio:.2f}"
    return None


def fill_merged_cells(rows: list[list[str | None]]) -> list[list[str | None]]:
    """Copy vertically merged cells (None) down from the row above.

    This makes every row self-contained ("Anadolu İmam Hatip Lisesi | ... | İlahiyat")
    so a row still makes sense when a chunk boundary separates it from the rows above.
    The header and the first data row are never filled from above.
    """
    filled = [list(rows[0])]
    for index, row in enumerate(rows[1:], start=1):
        above = filled[index - 1]
        new_row = list(row)
        if index > 1:
            for col, value in enumerate(new_row):
                if value is None and col < len(above):
                    new_row[col] = above[col]
        filled.append(new_row)
    return filled


def to_markdown(rows: list[list[str | None]]) -> str:
    """Render rows as a Markdown table; the first row is the header."""
    width = max(len(r) for r in rows)

    def fmt(row: list[str | None]) -> str:
        cells = [_cell(c).replace("|", "\\|") for c in row] + [""] * (width - len(row))
        return "| " + " | ".join(cells) + " |"

    lines = [fmt(rows[0]), "| " + " | ".join(["---"] * width) + " |"]
    lines += [fmt(r) for r in rows[1:]]
    return "\n".join(lines)


# Footnote numbers in column headers: "GENEL KONT. (5)" -> "GENEL KONT.".
_FOOTNOTE = re.compile(r"\s*\(\d+\)\s*$")
# First header cell of a programme table ("PROGRAM KODU (1)", "KODU").
_CODE_HEADER = re.compile(r"^(PROGRAM )?KODU\b")
# The table detector sometimes takes the paragraph above a table for its first rows.
_HEADER_SEARCH_ROWS = 4
# Group rows naming an institution (start a new context); other group rows name a unit.
_INSTITUTION = re.compile(r"ÜNİVERSİTESİ|ENSTİTÜSÜ|AKADEMİSİ")


class RecordRenderer:
    """Turn the rows of wide tables into self-contained records, one per data row.

    Tables with many columns (the programme tables of the YKS placement guide have 13 and 24)
    are unreadable as Markdown and lose their meaning when split: a row "103310176 | Bilgisayar
    Mühendisliği | 4 | SAY | 95 | ..." does not say which university it belongs to or what the
    numbers are. Each data row becomes one line that carries this context::

        AYDIN ADNAN MENDERES ÜNİVERSİTESİ (Devlet Üniversitesi) > ATÇA MESLEK YÜKSEKOKULU >
        Büro Yönetimi | PROGRAM KODU: 100351234 | ÖĞR. SÜRE: 2 | PUAN TÜRÜ: TYT | ...

    Row kinds (the first column holds the programme code, the second the name):
    - group row: no code, a name -> institution (contains "ÜNİVERSİTESİ", ...) or unit
      (faculty, vocational school); a new institution resets the unit;
    - continuation row: no code and no name -> its cells are appended to the previous record;
    - data row: everything else. Empty cells are left out.

    The renderer keeps the institution and unit across tables and pages, so it must be used
    for the pages of one document in order.
    """

    def __init__(self) -> None:
        """Start without context."""
        self.institution = ""
        self.unit = ""

    def render(self, rows: list[list[str | None]]) -> str:
        """Render one table as records separated by blank lines.

        Rows above the column header (see ``header_index``), e.g. an introduction paragraph
        the table detector took for a row, are kept as plain text in front of the records.
        """
        start = header_index(rows)
        intro = [" ".join(_cell(c) for c in row if _cell(c)) for row in rows[:start]]
        header = [_FOOTNOTE.sub("", _cell(c)) for c in rows[start]]
        records: list[list[tuple[str, str]]] = []  # (column, value) pairs per data row
        names: list[str] = []
        for row in rows[start + 1 :]:
            cells = [_cell(c) for c in row] + [""] * (len(header) - len(row))
            code, name = cells[0], cells[1] if len(cells) > 1 else ""
            if not code and name:
                label = " ".join(c for c in cells[1:] if c)
                if _INSTITUTION.search(name):
                    self.institution, self.unit = label, ""
                else:
                    self.unit = label
                continue
            if not code and not name:
                if records:  # wrapped cell text belongs to the previous row
                    previous = dict(records[-1])
                    for column, value in zip(header, cells, strict=False):
                        if value and column in previous:
                            previous[column] = f"{previous[column]} {value}"
                        elif value:
                            previous[column] = value
                    records[-1] = list(previous.items())
                continue
            names.append(" > ".join(p for p in (self.institution, self.unit, name) if p))
            records.append(
                [
                    (h, c)
                    for i, (h, c) in enumerate(zip(header, cells, strict=False))
                    if c and i != 1
                ]
            )
        lines = [
            f"{name} | " + " | ".join(f"{h}: {v}" for h, v in pairs)
            for name, pairs in zip(names, records, strict=True)
        ]
        return "\n\n".join([line for line in intro if line] + lines)


def header_index(rows: list[list[str | None]]) -> int:
    """Index of the column header row of a table.

    The first row starting with "KODU" / "PROGRAM KODU" among the first ``_HEADER_SEARCH_ROWS``
    rows, else 0 (the first row).
    """
    for index, row in enumerate(rows[:_HEADER_SEARCH_ROWS]):
        if row and _CODE_HEADER.match(_cell(row[0])):
            return index
    return 0


def _inside(line: Line, bbox: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = bbox
    cx, cy = (line.x0 + line.x1) / 2, (line.y0 + line.y1) / 2
    t = _BBOX_TOLERANCE
    return x0 - t <= cx <= x1 + t and y0 - t <= cy <= y1 + t


def is_record_table(table: RawTable, table_filter: TableFilter) -> bool:
    """True for a table to render as records (see ``RecordRenderer``).

    It needs a header and real grid rows, and must be wider than ``max_cols`` or be a programme
    table (first column "KODU" / "PROGRAM KODU", with institution and unit rows that only make
    sense as context of the rows below). Multi-column lists (the reason for ``max_cols``) are
    still rejected by the duplicate check.
    """
    start = header_index(table.rows)
    rows = table.rows[start:]
    if len(rows) < 2:
        return False
    header = [_cell(c) for c in rows[0]]
    if sum(bool(c) for c in header) < len(header) / 2:
        return False
    wide = max(len(r) for r in rows) > table_filter.max_cols
    if not (wide or _CODE_HEADER.match(header[0])):
        return False
    return duplicate_ratio(rows) <= table_filter.max_duplicate_ratio


def merge_tables(
    page: RawPage, table_filter: TableFilter, records: RecordRenderer | None = None
) -> tuple[RawPage, int, int]:
    """Replace the plain-text lines of accepted tables with a Markdown or record rendering.

    Args:
        page: Page with lines and detected tables.
        table_filter: Acceptance thresholds.
        records: Renderer for wide tables (see ``RecordRenderer``); without it, wide tables
            are rejected and keep their plain text.

    Returns:
        The new page (without tables attached), the number of accepted tables and
        the number of rejected tables.
    """
    lines = list(page.lines)
    accepted = 0
    for table_no, table in enumerate(page.tables):
        if records is not None and is_record_table(table, table_filter):
            text = records.render(table.rows)
        elif rejection_reason(table, table_filter) is None:
            text = to_markdown(fill_merged_cells(table.rows))
        else:
            continue
        inside = [i for i, ln in enumerate(lines) if _inside(ln, table.bbox)]
        if not inside:
            continue
        x0, y0, x1, y1 = table.bbox
        table_line = Line(
            text=text,
            y0=y0,
            y1=y1,
            block=-(table_no + 1),  # unique block id -> blank lines around the table
            x0=x0,
            x1=x1,
        )
        first, inside_set = inside[0], set(inside)
        keep = [ln for i, ln in enumerate(lines) if i not in inside_set]
        lines = keep[:first] + [table_line] + keep[first:]
        accepted += 1
    return replace(page, lines=lines, tables=[]), accepted, len(page.tables) - accepted
