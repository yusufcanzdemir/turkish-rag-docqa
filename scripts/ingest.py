"""Parse and clean the PDFs in data/raw into one JSONL file per document.

Each output line is one page: {"source", "title", "year", "page", "text"}.
The work is done by rag_assistant.ingestion.run (shared with PDF uploads in the web UI).

Usage:
    python scripts/ingest.py [--config configs/hybrid.yaml]
"""

import argparse
import logging
from pathlib import Path

from rag_assistant.ingestion.run import IngestReport, ingest_all
from rag_assistant.pipeline import DEFAULT_CONFIG
from rag_assistant.utils.config import load_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("ingest")


def _log(report: IngestReport) -> None:
    logger.info(
        "%s: %d pages, %d margin lines removed, tables %d accepted / %d rejected -> %s",
        report.source,
        report.pages,
        report.margin_lines_removed,
        report.tables_accepted,
        report.tables_rejected,
        report.out_path,
    )


def main() -> None:
    """Run ingestion for every PDF in the raw data folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()

    setup_logging()
    ingest_all(load_config(args.config), on_file=_log)


if __name__ == "__main__":
    main()
