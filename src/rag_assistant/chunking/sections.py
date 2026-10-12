"""Detecting numbered section headings ("2.1. BAŞVURU KOŞULLARI").

Numbered lines are ambiguous: list items ("1. Adaylar ...") and form fields
("4. BABA ADI:") look like headings too. A line is therefore only treated as a
heading when the table of contents of the same document lists that number with a
matching title. Multi-level, fully upper-case numbered lines missing from the table
of contents (e.g. wrapped entries) are accepted as a fallback.

Appendix tables and lists ("TABLO 3A ...") are treated as sections too, otherwise the
last numbered section would be carried over a long appendix.
"""

import re
from dataclasses import dataclass

from rag_assistant.utils.text import turkish_lower

_NUMBERED_LINE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+(.+?)\s*$")
# Table-of-contents entry: "2.1. Başvuru Koşulları ............ 3"
_TOC_LINE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+(.+?)\s*\.{4,}\s*\d*\s*$")
_NON_LETTERS = re.compile(r"[^a-zçğıöşüâîû]")
# Appendix table/list titles: "TABLO 3B.1 Mesleki ...", "Tablo 7 A ...", "Liste 1. Sınav ...".
# The lookahead rejects in-text references such as "Tablo 4'te".
_TABLE_TITLE = re.compile(
    r"^(?:TABLO|Tablo|LİSTE|Liste)\s*(\d+(?:\s?[A-Z](?:\.\d+)?)?)\.?(?=\s|$)\s*(.*)$"
)

_MAX_HEADING_LENGTH = 120
_MIN_MATCH_LENGTH = 5
_UPPERCASE_RATIO = 0.8
# Pages with at least this many TOC lines are TOC pages; their entries are not headings.
_MIN_TOC_LINES_PER_PAGE = 3


@dataclass(frozen=True)
class Heading:
    """A section heading found in a page text.

    Attributes:
        offset: Character offset of the heading line in the page text.
        number: Section number without the trailing dot, e.g. "2.1", or a table/list
            label such as "Tablo 3B.1".
        title: Heading title as written in the body.
    """

    offset: int
    number: str
    title: str


def _normalize(title: str) -> str:
    # Lower-case and keep letters only, so "B A Ş V U R U" == "Başvuru".
    return _NON_LETTERS.sub("", turkish_lower(title))


def _titles_match(a: str, b: str) -> bool:
    a, b = _normalize(a), _normalize(b)
    if min(len(a), len(b)) < _MIN_MATCH_LENGTH:
        return a == b
    return a.startswith(b) or b.startswith(a)


def _is_upper(title: str) -> bool:
    letters = [c for c in title if c.isalpha()]
    return bool(letters) and sum(c.isupper() for c in letters) / len(letters) >= _UPPERCASE_RATIO


def parse_toc(texts: list[str]) -> dict[str, str]:
    """Collect table-of-contents entries (number -> title) from a document.

    Args:
        texts: Page texts of one document.

    Returns:
        Mapping from section number ("2.1") to its title in the table of contents.
    """
    toc: dict[str, str] = {}
    for text in texts:
        for line in text.splitlines():
            match = _TOC_LINE.match(line.strip())
            if match:
                toc.setdefault(match.group(1), match.group(2).rstrip(". "))
    return toc


def find_headings(text: str, toc: dict[str, str]) -> list[Heading]:
    """Find section headings in a page text.

    Args:
        text: Cleaned page text.
        toc: Table of contents of the document (see ``parse_toc``).

    Returns:
        Headings in order of appearance (none on table-of-contents pages).
    """
    toc_lines = sum(bool(_TOC_LINE.match(ln.strip())) for ln in text.splitlines())
    if toc_lines >= _MIN_TOC_LINES_PER_PAGE:
        return []

    headings: list[Heading] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if len(stripped) > _MAX_HEADING_LENGTH or _TOC_LINE.match(stripped):
            offset += len(line)
            continue
        table = _TABLE_TITLE.match(stripped)
        if table:
            # Not stripped.upper(): Python maps "i" to "I", so "Liste".upper() == "LISTE".
            kind = "Liste" if stripped.startswith(("LİSTE", "Liste")) else "Tablo"
            label = f"{kind} {table.group(1).replace(' ', '')}"
            headings.append(Heading(offset=offset, number=label, title=table.group(2)))
            offset += len(line)
            continue
        match = _NUMBERED_LINE.match(stripped)
        if match:
            number, title = match.groups()
            if number in toc:
                is_heading = _titles_match(title, toc[number])
            else:
                is_heading = "." in number and _is_upper(title)
            if is_heading:
                headings.append(Heading(offset=offset, number=number, title=title))
        offset += len(line)
    return headings
