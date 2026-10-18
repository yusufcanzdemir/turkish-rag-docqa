"""Split the cleaned pages into chunks with citation metadata.

Reads data/processed/pages/*.jsonl and writes data/processed/chunks/<strategy>-<hash>.jsonl,
one chunk per line. The hash covers the pages and the chunking settings, so configs with the same
settings share one file and different settings never overwrite each other (D-022).

Usage:
    python scripts/build_chunks.py [--config configs/hybrid.yaml]
"""

import argparse
import logging
import statistics
from pathlib import Path

from rag_assistant.pipeline import DEFAULT_CONFIG, PipelineConfig, build_chunks
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("build_chunks")


def main() -> None:
    """Chunk every processed document and write one JSONL file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()

    setup_logging()
    config = PipelineConfig(args.config)
    chunks = build_chunks(config)
    if chunks:
        sizes = [len(c.text) for c in chunks]
        with_section = sum(c.section is not None for c in chunks)
        logger.info(
            "%d chunks -> %s | chars: median %d, min %d, max %d | with section: %d%%",
            len(chunks),
            config.chunks_path,
            statistics.median(sizes),
            min(sizes),
            max(sizes),
            100 * with_section // len(chunks),
        )


if __name__ == "__main__":
    main()
