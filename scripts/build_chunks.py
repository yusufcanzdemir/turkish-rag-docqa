"""Split the cleaned pages into chunks with citation metadata.

Reads data/processed/pages/*.jsonl and writes data/processed/chunks/<config name>.jsonl,
one chunk per line, so different configs do not overwrite each other.

Usage:
    python scripts/build_chunks.py [--config configs/hybrid.yaml]
"""

import argparse
import json
import logging
import statistics
from dataclasses import asdict
from pathlib import Path

from rag_assistant.chunking import build_chunker
from rag_assistant.chunking.base import Chunk
from rag_assistant.ingestion.base import PageText
from rag_assistant.pipeline import DEFAULT_CONFIG
from rag_assistant.utils.config import load_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("build_chunks")


def load_pages(path: Path) -> list[PageText]:
    """Read the pages of one document from a JSONL file."""
    with path.open(encoding="utf-8") as f:
        return [PageText(**json.loads(line)) for line in f]


def main() -> None:
    """Chunk every processed document and write one JSONL file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    processed_dir = Path(config["paths"]["processed_dir"])
    options = dict(config["chunking"])
    chunker = build_chunker(options.pop("strategy"), **options)

    chunks: list[Chunk] = []
    for pages_file in sorted((processed_dir / "pages").glob("*.jsonl")):
        chunks.extend(chunker.chunk(load_pages(pages_file)))

    out_path = processed_dir / "chunks" / f"{args.config.stem}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    if chunks:
        sizes = [len(c.text) for c in chunks]
        with_section = sum(c.section is not None for c in chunks)
        logger.info(
            "%d chunks -> %s | chars: median %d, min %d, max %d | with section: %d%%",
            len(chunks),
            out_path,
            statistics.median(sizes),
            min(sizes),
            max(sizes),
            100 * with_section // len(chunks),
        )


if __name__ == "__main__":
    main()
