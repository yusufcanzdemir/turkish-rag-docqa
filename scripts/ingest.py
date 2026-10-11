"""Parse and clean the PDFs in data/raw into one JSONL file per document.

Each output line is one page: {"source", "title", "year", "page", "text"}.

Usage:
    python scripts/ingest.py [--config configs/baseline.yaml]
"""

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from rag_assistant.ingestion import build_parser
from rag_assistant.ingestion.base import PageText
from rag_assistant.ingestion.cleaning import (
    clean_text,
    lines_to_text,
    remove_repeated_margin_lines,
)
from rag_assistant.ingestion.sources import SourceInfo, load_sources
from rag_assistant.utils.config import load_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("ingest")


def main() -> None:
    """Run ingestion for every PDF in the raw data folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/baseline.yaml", type=Path)
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    paths, ing = config["paths"], config["ingestion"]

    raw_dir = Path(paths["raw_dir"])
    out_dir = Path(paths["processed_dir"]) / "pages"
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = load_sources(Path(paths["sources_file"]))
    pdf_parser = build_parser(ing["parser"])

    pdfs = sorted(raw_dir.glob("*.pdf"))
    logger.info("Found %d PDFs in %s (parser=%s)", len(pdfs), raw_dir, ing["parser"])

    for pdf in pdfs:
        info = sources.get(pdf.name)
        if info is None:
            logger.warning("%s is missing from %s", pdf.name, paths["sources_file"])
            info = SourceInfo(title=pdf.stem)

        raw_pages = pdf_parser.parse(pdf)
        before = sum(len(p.lines) for p in raw_pages)
        raw_pages = remove_repeated_margin_lines(
            raw_pages, ing["margin_band_ratio"], ing["min_repeat_ratio"]
        )
        removed = before - sum(len(p.lines) for p in raw_pages)

        pages = [
            PageText(
                source=pdf.name,
                title=info.title,
                year=info.year,
                page=p.page,
                text=clean_text(lines_to_text(p.lines)),
            )
            for p in raw_pages
        ]
        out_path = out_dir / f"{pdf.stem}.jsonl"
        with out_path.open("w", encoding="utf-8") as f:
            for page in pages:
                f.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")

        logger.info(
            "%s: %d pages, %d margin lines removed -> %s", pdf.name, len(pages), removed, out_path
        )


if __name__ == "__main__":
    main()
