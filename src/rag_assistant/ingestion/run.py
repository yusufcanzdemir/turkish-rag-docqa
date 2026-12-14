"""Turn the PDFs of a config into cleaned page files (used by scripts/ingest.py and uploads)."""

import json
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rag_assistant.ingestion import build_parser
from rag_assistant.ingestion.base import PageText
from rag_assistant.ingestion.cleaning import (
    clean_text,
    lines_to_text,
    remove_repeated_margin_lines,
)
from rag_assistant.ingestion.sources import SourceInfo, load_sources
from rag_assistant.ingestion.tables import RecordRenderer, TableFilter, merge_tables

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestReport:
    """What ingesting one PDF produced."""

    source: str
    pages: int
    chars: int
    margin_lines_removed: int
    tables_accepted: int
    tables_rejected: int
    out_path: Path


def ingest_pdf(
    pdf: Path, info: SourceInfo, ingestion: dict[str, Any], out_dir: Path
) -> IngestReport:
    """Parse, clean and write one PDF as ``<out_dir>/<stem>.jsonl`` (one page per line).

    Args:
        pdf: The PDF file.
        info: Its title and year (``sources.yaml``).
        ingestion: The config's ``ingestion`` section.
        out_dir: Folder of the page files (``<processed_dir>/pages``).
    """
    table_cfg = ingestion["tables"]
    parser = build_parser(ingestion["parser"], extract_tables=table_cfg["enabled"])
    raw_pages = parser.parse(pdf)
    before = sum(len(p.lines) for p in raw_pages)
    raw_pages = remove_repeated_margin_lines(
        raw_pages, ingestion["margin_band_ratio"], ingestion["min_repeat_ratio"]
    )
    removed = before - sum(len(p.lines) for p in raw_pages)

    accepted = rejected = 0
    if table_cfg["enabled"]:
        table_filter = TableFilter(
            max_cols=table_cfg["max_cols"], max_duplicate_ratio=table_cfg["max_duplicate_ratio"]
        )
        # Wide tables as one record per row (D-025); context carries over pages.
        records = RecordRenderer() if table_cfg.get("wide_tables") == "records" else None
        merged = [merge_tables(p, table_filter, records) for p in raw_pages]
        raw_pages = [page for page, _, _ in merged]
        accepted = sum(a for _, a, _ in merged)
        rejected = sum(r for _, _, r in merged)

    dehyphenate = bool(ingestion.get("dehyphenate", False))  # off by default (ÖSYM guides)
    pages = [
        PageText(
            source=pdf.name,
            title=info.title,
            year=info.year,
            page=p.page,
            text=clean_text(lines_to_text(p.lines), dehyphenate=dehyphenate),
        )
        for p in raw_pages
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{pdf.stem}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for page in pages:
            f.write(json.dumps(asdict(page), ensure_ascii=False) + "\n")
    return IngestReport(
        source=pdf.name,
        pages=len(pages),
        chars=sum(len(p.text) for p in pages),
        margin_lines_removed=removed,
        tables_accepted=accepted,
        tables_rejected=rejected,
        out_path=out_path,
    )


def ingest_all(
    config: dict[str, Any], on_file: Callable[[IngestReport], None] | None = None
) -> list[IngestReport]:
    """Ingest every PDF in the config's ``raw_dir`` into ``<processed_dir>/pages``.

    Args:
        config: Loaded config (``paths`` and ``ingestion`` sections are used).
        on_file: Called after each PDF (progress logging).
    """
    paths, ingestion = config["paths"], config["ingestion"]
    raw_dir = Path(paths["raw_dir"])
    out_dir = Path(paths["processed_dir"]) / "pages"
    sources = load_sources(Path(paths["sources_file"]))
    pdfs = sorted(raw_dir.glob("*.pdf"))
    logger.info("Found %d PDFs in %s (parser=%s)", len(pdfs), raw_dir, ingestion["parser"])
    reports = []
    for pdf in pdfs:
        info = sources.get(pdf.name)
        if info is None:
            logger.warning("%s is missing from %s", pdf.name, paths["sources_file"])
            info = SourceInfo(title=pdf.stem)
        report = ingest_pdf(pdf, info, ingestion, out_dir)
        reports.append(report)
        if on_file:
            on_file(report)
    return reports
