"""Search the index of a config and print the best matching chunks.

Retrieval only, no LLM: shows what would be passed to the answer generator.

Usage:
    python scripts/search.py "Sınav ücretini hangi bankalara yatırabilirim?" [-k 5]
    python scripts/search.py            # interactive mode, empty line to quit
"""

import argparse
import logging
import sys
import textwrap
import time
from pathlib import Path

from rag_assistant.embedding import Embedder
from rag_assistant.pipeline import (
    PipelineConfig,
    build_embedder_from_config,
    build_store_from_config,
    index_signature,
)
from rag_assistant.utils.logging import setup_logging
from rag_assistant.vectorstore import VectorStore

PREVIEW_CHARS = 300


def run_query(question: str, embedder: Embedder, store: VectorStore, k: int) -> None:
    """Embed one question, search and print the results."""
    start = time.perf_counter()
    results = store.search(embedder.embed_queries([question])[0], k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"\n{question}  ({elapsed_ms:.0f} ms)")
    for rank, result in enumerate(results, start=1):
        c = result.chunk
        section = f" | §{c.section} {c.section_title or ''}".rstrip() if c.section else ""
        print(f"\n[{rank}] {result.score:.3f}  {c.title} | p.{c.page}{section}")
        print(f"    {c.source}#page={c.page}")
        preview = " ".join(c.text.split())[:PREVIEW_CHARS]
        print(textwrap.indent(textwrap.fill(preview, 100), "    "))


def main() -> None:
    """Answer questions from the command line or interactively."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="?", help="omit for interactive mode")
    parser.add_argument("-k", type=int, default=5, help="number of results")
    parser.add_argument("--config", default="configs/baseline.yaml", type=Path)
    args = parser.parse_args()

    setup_logging(logging.WARNING)
    config = PipelineConfig(args.config)
    store = build_store_from_config(config)
    if store.count() == 0:
        sys.exit(f"Index '{config.name}' is empty. Run scripts/build_index.py first.")
    if store.index_metadata() != index_signature(config):
        sys.exit(
            f"Index '{config.name}' was built with different settings "
            f"({store.index_metadata()}). Rebuild it with scripts/build_index.py."
        )
    embedder = build_embedder_from_config(config)

    if args.question:
        run_query(args.question, embedder, store, args.k)
        return
    while question := input("\nSoru (boş satır = çıkış): ").strip():
        run_query(question, embedder, store, args.k)


if __name__ == "__main__":
    main()
