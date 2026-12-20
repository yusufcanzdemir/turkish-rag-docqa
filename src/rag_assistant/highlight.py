"""Mark the text of a cited chunk on its PDF page, for the source panel of the web UI.

The chunk text is not a verbatim copy of the page (cleaning, tables as Markdown, records,
prepended title and section), so it is split into pieces that are searched on the page one by
one: sentences and lines of prose, cells of Markdown tables. Long pieces are reliable; short ones
(e.g. a table cell "0,50") also occur elsewhere on the page and are only marked inside the area
the long pieces cover.
"""

import logging
import re
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

_LONG = 15  # characters; a piece this long is specific enough to mark wherever it is found
_SHORT = 4  # shorter pieces are not searched at all
_MAX_PIECE = 80  # longer pieces are searched by their beginning (line breaks inside differ)
_SENTENCE = re.compile(r"(?<=[.;:!?])\s+")
_MARGIN = 6.0  # points around the area of the long pieces in which short ones count


def text_pieces(text: str, skip: tuple[str, ...] = ()) -> list[str]:
    """Split chunk text into searchable pieces, longest first.

    Args:
        text: Chunk text.
        skip: Lines to ignore, e.g. the document title and section heading that chunking put in
            front of the text (they are not part of the cited passage).
    """
    skipped = {s.strip() for s in skip if s and s.strip()}
    pieces: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line in skipped or set(line) <= set("|-: "):
            continue
        if line.startswith("|"):
            candidates = [cell.strip() for cell in line.strip("|").split("|")]
        else:
            candidates = [part.strip(" *-#") for part in _SENTENCE.split(line)]
        pieces.extend(c[:_MAX_PIECE] for c in candidates if len(c) >= _SHORT)
    unique = list(dict.fromkeys(pieces))
    return sorted(unique, key=len, reverse=True)


def highlight_rects(page: pymupdf.Page, pieces: list[str]) -> list[pymupdf.Rect]:
    """Rectangles of the pieces found on the page (short pieces only near the long ones)."""
    long_rects: list[pymupdf.Rect] = []
    short_hits: list[list[pymupdf.Rect]] = []
    for piece in pieces:
        rects = page.search_for(piece)
        if not rects:
            continue
        if len(piece) >= _LONG:
            long_rects.extend(rects)
        else:
            short_hits.append(rects)

    if long_rects:
        area = pymupdf.Rect(long_rects[0])
        for rect in long_rects[1:]:
            area |= rect
        area = area + (-_MARGIN, -_MARGIN, _MARGIN, _MARGIN)
        short = [r for rects in short_hits for r in rects if r.intersects(area)]
    else:  # only short pieces: trust those that occur once on the page
        short = [rects[0] for rects in short_hits if len(rects) == 1]
    return long_rects + short


def _page_rects(
    doc: pymupdf.Document, path: Path, page_number: int, text: str, skip: tuple[str, ...]
) -> tuple[pymupdf.Page, list[pymupdf.Rect]]:
    if not 1 <= page_number <= doc.page_count:
        raise ValueError(f"Page {page_number} is not in {path.name} ({doc.page_count} pages)")
    page = doc[page_number - 1]
    return page, highlight_rects(page, text_pieces(text, skip))


def highlight_pdf(path: Path, page_number: int, text: str, skip: tuple[str, ...] = ()) -> bytes:
    """The PDF with the chunk's text marked on one page (unchanged if nothing is found).

    Args:
        path: PDF file.
        page_number: 1-based page of the chunk.
        text: Chunk text.
        skip: Lines of the chunk text that are not on the page (see ``text_pieces``).

    Returns:
        The bytes of the whole document, so the viewer can still scroll to other pages.
    """
    with pymupdf.open(path) as doc:
        page, rects = _page_rects(doc, path, page_number, text, skip)
        if rects:
            annotation = page.add_highlight_annot(rects)
            annotation.set_info(title="RAG", content="Cevapta kullanılan kaynak metin")
            annotation.update()
        logger.debug("Highlighted %d areas on %s p.%d", len(rects), path.name, page_number)
        return doc.tobytes()


def highlight_top(
    path: Path, page_number: int, text: str, skip: tuple[str, ...] = ()
) -> float | None:
    """Distance in points from the top of the page to the first marked line; None if none.

    Used to open the viewer scrolled to the mark instead of at the top of the page.
    """
    with pymupdf.open(path) as doc:
        _, rects = _page_rects(doc, path, page_number, text, skip)
    return min(r.y0 for r in rects) if rects else None
