"""Embed the chunks of a config and store them in the vector database.

The index is rebuilt from scratch each time, so it always matches the current chunks. Its
collection name is a hash of the settings it depends on (D-022).

Usage:
    python scripts/build_index.py [--config configs/hybrid.yaml]
"""

import argparse
import logging
import time
from pathlib import Path

from rag_assistant.pipeline import DEFAULT_CONFIG, PipelineConfig, build_index
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("build_index")


def main() -> None:
    """Build the vector index for one config."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()

    setup_logging()
    config = PipelineConfig(args.config)
    logger.info("Chunks: %s", config.chunks_path)
    start = time.perf_counter()
    store = build_index(config)
    logger.info(
        "Index '%s' at %s: %d vectors (%.1fs)",
        config.index_name,
        store.path,
        store.count(),
        time.perf_counter() - start,
    )


if __name__ == "__main__":
    main()
