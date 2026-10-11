"""PDF parser based on PyMuPDF."""

from pathlib import Path

import pymupdf

from rag_assistant.ingestion.base import Line, RawPage, RawTable

_TEXT_BLOCK = 0


class PyMuPDFParser:
    """Extract positioned text lines (and optionally tables) with PyMuPDF.

    Blocks are sorted top-to-bottom, left-to-right (``sort=True``) because the
    native extraction order follows how the PDF was written, not how it looks;
    e.g. footer page numbers often come out before the page body.

    Args:
        extract_tables: Also run ``page.find_tables()``. Detected tables are returned
            unfiltered; deciding which ones to trust is left to ``ingestion.tables``.
    """

    def __init__(self, extract_tables: bool = True) -> None:
        """Store parser options."""
        self.extract_tables = extract_tables

    def parse(self, path: Path) -> list[RawPage]:
        """Extract positioned lines from every page of a PDF.

        Args:
            path: Path to the PDF file.

        Returns:
            One RawPage per PDF page, in page order.
        """
        pages: list[RawPage] = []
        with pymupdf.open(path) as doc:
            for index, page in enumerate(doc):
                raw = RawPage(page=index + 1, height=page.rect.height)
                blocks = page.get_text("dict", sort=True)["blocks"]
                for block_no, block in enumerate(blocks):
                    if block["type"] != _TEXT_BLOCK:
                        continue
                    for line in block["lines"]:
                        text = "".join(span["text"] for span in line["spans"])
                        if not text.strip():
                            continue
                        x0, y0, x1, y1 = line["bbox"]
                        raw.lines.append(
                            Line(text=text, y0=y0, y1=y1, block=block_no, x0=x0, x1=x1)
                        )
                if self.extract_tables:
                    raw.tables = [_to_raw_table(t) for t in page.find_tables().tables]
                pages.append(raw)
        return pages


def _to_raw_table(table: pymupdf.table.Table) -> RawTable:
    rows = table.extract()
    if table.header.external:
        # The header sits above the table grid and is not part of extract().
        rows = [table.header.names, *rows]
    return RawTable(bbox=tuple(table.bbox), rows=rows)
