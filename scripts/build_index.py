"""Embed the chunks of a config and store them in the vector database.

The index is rebuilt from scratch each time, so it always matches the current chunks.

Usage:
    python scripts/build_index.py [--config configs/hybrid.yaml]
"""

import argparse
import logging
import time
from pathlib import Path

from rag_assistant.pipeline import (
    DEFAULT_CONFIG,
    PipelineConfig,
    build_embedder_from_config,
    build_store_from_config,
    index_signature,
    load_chunks,
)
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("build_index")


def main() -> None:
    """Build the vector index for one config."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()

    setup_logging()
    config = PipelineConfig(args.config)
    chunks = load_chunks(config.chunks_path)
    logger.info("Loaded %d chunks from %s", len(chunks), config.chunks_path)

    embedder = build_embedder_from_config(config)
    start = time.perf_counter()
    embeddings = embedder.embed_passages([c.text for c in chunks])
    elapsed = time.perf_counter() - start
    logger.info("Embedded in %.1fs (%.0f chunks/s)", elapsed, len(chunks) / elapsed)

    store = build_store_from_config(config)
    store.reset(metadata=index_signature(config))
    store.add(chunks, embeddings)
    logger.info("Index '%s' at %s: %d vectors", config.name, store.path, store.count())


if __name__ == "__main__":
    main()
