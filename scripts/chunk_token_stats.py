"""Measure chunk lengths in tokens of the configured embedding model.

Chunk sizes are set in characters, but the embedding model truncates by tokens
(512 for E5). This reports the token distribution and how many chunks would be
truncated.

Usage:
    python scripts/chunk_token_stats.py [--config configs/hybrid.yaml]
"""

import argparse
import json
import logging
import statistics
from pathlib import Path

from rag_assistant.embedding import build_embedder
from rag_assistant.pipeline import DEFAULT_CONFIG
from rag_assistant.utils.config import load_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("chunk_token_stats")


def main() -> None:
    """Print token statistics for the chunks of a config."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)
    chunks_path = Path(config["paths"]["processed_dir"]) / "chunks" / f"{args.config.stem}.jsonl"
    with chunks_path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]

    options = dict(config["embedding"])
    embedder = build_embedder(options.pop("backend"), **options)
    texts = [c["text"] for c in chunks]
    tokens = embedder.count_tokens(texts)
    limit = embedder.max_seq_length

    deciles = statistics.quantiles(tokens, n=10)
    over = [c for c, n in zip(chunks, tokens, strict=True) if n > limit]
    chars_per_token = sum(len(t) for t in texts) / sum(tokens)

    print(f"chunks            : {len(chunks)}")
    print(
        f"tokens            : median {statistics.median(tokens):.0f}, p90 {deciles[-1]:.0f}, "
        f"max {max(tokens)} (limit {limit})"
    )
    print(f"chars per token   : {chars_per_token:.2f}")
    print(f"over the limit    : {len(over)} ({100 * len(over) / len(chunks):.1f}%)")
    for chunk in over[:5]:
        print(f"  {chunk['chunk_id']}: {chunk['text'][:80]!r}")


if __name__ == "__main__":
    main()
