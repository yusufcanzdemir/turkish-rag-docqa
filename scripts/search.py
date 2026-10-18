"""Search with the retriever of a config (dense, BM25 or hybrid) and print the best chunks.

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

from rag_assistant.pipeline import DEFAULT_CONFIG, PipelineConfig, build_retriever_from_config
from rag_assistant.retrieval import Retriever
from rag_assistant.utils.logging import setup_logging
from rag_assistant.vectorstore.base import abstention_score

PREVIEW_CHARS = 300


def run_query(question: str, retriever: Retriever, k: int) -> None:
    """Retrieve chunks for one question and print them."""
    start = time.perf_counter()
    results = retriever.retrieve(question, k)
    elapsed_ms = (time.perf_counter() - start) * 1000

    gate = abstention_score(results)
    print(f"\n{question}  ({elapsed_ms:.0f} ms, abstention score {gate:.3f})")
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
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()

    setup_logging(logging.WARNING)
    try:
        retriever = build_retriever_from_config(PipelineConfig(args.config))
    except RuntimeError as exc:
        sys.exit(str(exc))

    if args.question:
        run_query(args.question, retriever, args.k)
        return
    while question := input("\nSoru (boş satır = çıkış): ").strip():
        run_query(question, retriever, args.k)


if __name__ == "__main__":
    main()
