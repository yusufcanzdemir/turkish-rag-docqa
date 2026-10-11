"""Deciding which detected tables to trust and rendering them as Markdown.

``find_tables()`` is excellent on real grid tables but also fires on multi-column
lists (cells duplicated across many columns) and on framed text boxes or forms.
Tables that fail the checks below are dropped and the page keeps its plain text.
"""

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


def _inside(line: Line, bbox: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = bbox
    cx, cy = (line.x0 + line.x1) / 2, (line.y0 + line.y1) / 2
    t = _BBOX_TOLERANCE
    return x0 - t <= cx <= x1 + t and y0 - t <= cy <= y1 + t


def merge_tables(page: RawPage, table_filter: TableFilter) -> tuple[RawPage, int, int]:
    """Replace the plain-text lines of accepted tables with a Markdown rendering.

    Args:
        page: Page with lines and detected tables.
        table_filter: Acceptance thresholds.

    Returns:
        The new page (without tables attached), the number of accepted tables and
        the number of rejected tables.
    """
    lines = list(page.lines)
    accepted = 0
    for table_no, table in enumerate(page.tables):
        if rejection_reason(table, table_filter) is not None:
            continue
        inside = [i for i, ln in enumerate(lines) if _inside(ln, table.bbox)]
        if not inside:
            continue
        x0, y0, x1, y1 = table.bbox
        table_line = Line(
            text=to_markdown(fill_merged_cells(table.rows)),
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
