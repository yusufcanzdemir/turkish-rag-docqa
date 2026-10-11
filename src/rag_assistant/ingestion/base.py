"""Data structures and the common interface for PDF parsers."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Line:
    """A single line of text with its position on the page.

    Attributes:
        text: Line text as extracted.
        y0: Top coordinate (points, origin at the top of the page).
        y1: Bottom coordinate.
        block: Index of the text block the line belongs to (roughly a paragraph).
        x0: Left coordinate.
        x1: Right coordinate.
    """

    text: str
    y0: float
    y1: float
    block: int
    x0: float = 0.0
    x1: float = 0.0


@dataclass(frozen=True)
class RawTable:
    """A table detected on a page.

    Attributes:
        bbox: (x0, y0, x1, y1) of the table area.
        rows: Cell texts row by row; the first row is the header. Merged cells are None.
    """

    bbox: tuple[float, float, float, float]
    rows: list[list[str | None]]


@dataclass
class RawPage:
    """Lines extracted from one PDF page, before cleaning.

    Attributes:
        page: 1-based physical page number in the PDF (see docs/decisions.md, D-005).
        height: Page height in points, used for position-based cleaning.
        lines: Lines in reading order.
        tables: Tables detected on the page (empty if table extraction is off).
    """

    page: int
    height: float
    lines: list[Line] = field(default_factory=list)
    tables: list[RawTable] = field(default_factory=list)


@dataclass(frozen=True)
class PageText:
    """Cleaned text of one page together with its document metadata."""

    source: str
    title: str
    year: int | None
    page: int
    text: str


class Parser(Protocol):
    """Interface every PDF parser implementation must follow."""

    def parse(self, path: Path) -> list[RawPage]:
        """Extract positioned lines from every page of a PDF.

        Args:
            path: Path to the PDF file.

        Returns:
            One RawPage per PDF page, in page order.
        """
        ...
