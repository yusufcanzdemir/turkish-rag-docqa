"""Parser-independent cleaning of extracted PDF text."""

import re
import unicodedata
from collections import Counter
from dataclasses import replace

from rag_assistant.ingestion.base import Line, RawPage

# Word "Symbol"/"Wingdings" bullets are extracted as Private Use Area characters (e.g. U+F097).
_PRIVATE_USE_BULLETS = re.compile(r"[-]")
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"[ \t ]+")
_BLANK_LINES = re.compile(r"\n{3,}")
# A numbering token left alone on its own line ("2.1." or "a)"), followed by the item text.
_DANGLING_NUMBER = re.compile(r"^(\d+(?:\.\d+)*\.|[a-zçğıöşü]\))[ \t]*\n+(?=\S)", re.MULTILINE)
# Soft hyphen (U+00AD): an invisible break hint. At a line end it splits a word ("hay\xad\nvanlar").
_SOFT_HYPHEN_BREAK = re.compile(r"\u00ad[ \t]*\n[ \t]*")
# A lowercase word broken over two lines with a normal hyphen ("ola-\nrak").
_HYPHEN_BREAK = re.compile(r"(?<=[a-zçğıöşâîû])-[ \t]*\n[ \t]*(?=[a-zçğıöşâîû])")

# Repetition is only judged on documents with at least this many pages.
_MIN_PAGES_FOR_REPEAT_DETECTION = 3


def _margin_key(text: str) -> str:
    """Key used to compare margin lines across pages (page numbers become '#')."""
    return _DIGITS.sub("#", _SPACES.sub(" ", text).strip())


def _in_margin(line: Line, page_height: float, band_ratio: float) -> bool:
    band = page_height * band_ratio
    return line.y1 <= band or line.y0 >= page_height - band


def _edge_distance(line: Line, page_height: float) -> float:
    return min(line.y0, page_height - line.y1)


def remove_repeated_margin_lines(
    pages: list[RawPage], band_ratio: float = 0.08, min_repeat_ratio: float = 0.5
) -> list[RawPage]:
    """Drop running headers/footers and page numbers.

    A line is removed when it lies in the top or bottom margin band of its page and the
    same text (digits ignored) appears in the margin of at least ``min_repeat_ratio`` of
    all pages. Per page only the occurrence closest to the page edge is removed, so table
    cells that merely look like page numbers ("010", "250") survive. Lines in the page
    body are never removed.

    Args:
        pages: Raw pages of one document.
        band_ratio: Height of the top and bottom bands as a fraction of the page height.
        min_repeat_ratio: Fraction of pages a margin line must appear on to be removed.

    Returns:
        New RawPage objects without the repeated margin lines.
    """
    if len(pages) < _MIN_PAGES_FOR_REPEAT_DETECTION:
        return pages

    counts: Counter[str] = Counter()
    for page in pages:
        margin_lines = [ln for ln in page.lines if _in_margin(ln, page.height, band_ratio)]
        counts.update({_margin_key(ln.text) for ln in margin_lines})
    repeated = {key for key, n in counts.items() if n / len(pages) >= min_repeat_ratio}

    cleaned: list[RawPage] = []
    for page in pages:
        # For each repeated key keep track of the matching margin line nearest to the edge.
        to_remove: dict[str, Line] = {}
        for ln in page.lines:
            key = _margin_key(ln.text)
            if key not in repeated or not _in_margin(ln, page.height, band_ratio):
                continue
            current = to_remove.get(key)
            if current is None or _edge_distance(ln, page.height) < _edge_distance(
                current, page.height
            ):
                to_remove[key] = ln
        removed_ids = {id(ln) for ln in to_remove.values()}
        lines = [ln for ln in page.lines if id(ln) not in removed_ids]
        cleaned.append(replace(page, lines=lines))
    return cleaned


def lines_to_text(lines: list[Line]) -> str:
    """Join lines into text: newline within a block, blank line between blocks."""
    parts: list[str] = []
    previous_block: int | None = None
    for line in lines:
        if previous_block is not None and line.block != previous_block:
            parts.append("")
        parts.append(line.text)
        previous_block = line.block
    return "\n".join(parts)


def clean_text(text: str, dehyphenate: bool = False) -> str:
    r"""Normalize the text of a single page.

    Steps: NFC normalization, joining words split by a soft hyphen at a line end and
    dropping other soft hyphens, optionally joining words split by a normal hyphen at a
    line end, private-use bullets to '•', collapsing spaces, re-attaching numbering tokens
    ("2.1.", "a)") to the line that follows them and squeezing runs of blank lines.

    Args:
        text: Page text.
        dehyphenate: Join "lowercase-<newline>lowercase" into one word. Right for typeset
            books that hyphenate by syllable ("ola-\nrak"); wrong for documents whose line
            ends fall on real compounds ("e-\ndevlet" in the ÖSYM guides), so it is opt-in.

    Returns:
        The cleaned text.
    """
    text = unicodedata.normalize("NFC", text)
    text = _SOFT_HYPHEN_BREAK.sub("", text).replace("\u00ad", "")
    if dehyphenate:
        text = _HYPHEN_BREAK.sub("", text)
    text = _PRIVATE_USE_BULLETS.sub("•", text)
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.splitlines())
    text = _DANGLING_NUMBER.sub(r"\1 ", text)
    text = _BLANK_LINES.sub("\n\n", text)
    return text.strip()
