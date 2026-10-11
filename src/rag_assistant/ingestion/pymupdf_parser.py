"""PDF parser based on PyMuPDF."""

from pathlib import Path

import pymupdf

from rag_assistant.ingestion.base import Line, RawPage

_TEXT_BLOCK = 0


class PyMuPDFParser:
    """Extract positioned text lines with PyMuPDF.

    Blocks are sorted top-to-bottom, left-to-right (``sort=True``) because the
    native extraction order follows how the PDF was written, not how it looks;
    e.g. footer page numbers often come out before the page body.
    """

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
                        _, y0, _, y1 = line["bbox"]
                        raw.lines.append(Line(text=text, y0=y0, y1=y1, block=block_no))
                pages.append(raw)
        return pages
