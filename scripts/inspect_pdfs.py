"""Print a quick overview of the PDFs in a folder.

For each PDF: page count, embedded metadata, how much text can be extracted
(to detect scanned/image-only pages) and the first lines of the first page.

Usage:
    python scripts/inspect_pdfs.py [folder]   # default: data/raw
"""

import argparse
from pathlib import Path

import pymupdf

# Pages with fewer extracted characters than this are probably scanned images.
MIN_CHARS_PER_PAGE = 50
PREVIEW_LINES = 8


def inspect_pdf(path: Path) -> None:
    """Print an overview of a single PDF."""
    with pymupdf.open(path) as doc:
        meta = doc.metadata or {}
        char_counts = [len(page.get_text().strip()) for page in doc]
        low_text_pages = [i + 1 for i, n in enumerate(char_counts) if n < MIN_CHARS_PER_PAGE]
        first_lines = [ln.strip() for ln in doc[0].get_text().splitlines() if ln.strip()]

        print(f"=== {path.name}")
        print(f"  pages        : {doc.page_count}")
        print(f"  title (meta) : {meta.get('title') or '-'}")
        print(f"  creator      : {meta.get('creator') or '-'} / {meta.get('producer') or '-'}")
        print(f"  created      : {meta.get('creationDate') or '-'}")
        total_chars = sum(char_counts)
        print(f"  total chars  : {total_chars:,} (avg {total_chars // doc.page_count}/page)")
        print(f"  low-text pgs : {low_text_pages[:15] or 'none'}")
        print("  first page   :")
        for line in first_lines[:PREVIEW_LINES]:
            print(f"    | {line[:100]}")
        print()


def main() -> None:
    """Inspect every PDF in the given folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", nargs="?", default="data/raw", type=Path)
    args = parser.parse_args()

    pdfs = sorted(args.folder.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {args.folder}")
        return
    for path in pdfs:
        inspect_pdf(path)


if __name__ == "__main__":
    main()
