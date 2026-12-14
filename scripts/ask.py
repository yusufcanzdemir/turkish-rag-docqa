"""Ask a question and get a cited answer from the documents.

Usage (interactive mode remembers the conversation for follow-up questions):
    python scripts/ask.py "ALES eşit ağırlık puanında sözel testin ağırlığı kaç?"
    python scripts/ask.py --show-context "..."   # also print the retrieved chunks
    python scripts/ask.py                         # interactive mode, empty line to quit
"""

import argparse
import logging
import sys
import textwrap
from pathlib import Path

from rag_assistant.generation import Answer, RAGPipeline, Turn
from rag_assistant.generation.prompts import format_source_label
from rag_assistant.pipeline import DEFAULT_CONFIG, PipelineConfig, build_rag_from_config
from rag_assistant.utils.logging import setup_logging

PREVIEW_CHARS = 200


def print_answer(answer: Answer, show_context: bool) -> None:
    """Print the answer, its sources, warnings and timings."""
    # Wrap line by line so Markdown lists and paragraphs from the LLM keep their layout.
    print()
    for line in answer.text.splitlines():
        indent = "    " if line.lstrip().startswith(("*", "-")) else ""
        print(textwrap.fill(line, 100, subsequent_indent=indent) if line else "")
    if answer.llm and answer.llm.truncated:
        print("\nUyarı: cevap uzunluk sınırında kesildi (generation.num_predict).")

    if answer.citations:
        print("\nKaynaklar:")
        for citation in sorted(answer.citations, key=lambda c: c.number):
            chunk = citation.result.chunk
            print(f"  [{citation.number}] {format_source_label(citation.result)}")
            print(f"      {chunk.source}#page={chunk.page}  (puan {citation.result.score:.3f})")
    elif not answer.abstained:
        print("\nUyarı: cevapta kaynak numarası yok.")
    if answer.invalid_citations:
        print(f"\nUyarı: olmayan kaynaklara atıf: {answer.invalid_citations}")

    if show_context:
        print("\nGetirilen parçalar:")
        for i, result in enumerate(answer.retrieved, start=1):
            preview = " ".join(result.chunk.text.split())[:PREVIEW_CHARS]
            print(f"  [{i}] {result.score:.3f} {format_source_label(result)}\n      {preview}")

    t = answer.timings
    parts = [f"arama {t['retrieval']:.2f}s"]
    if "generation" in t:
        parts.append(f"üretim {t['generation']:.2f}s")
    parts.append(f"toplam {t['total']:.2f}s")
    if answer.abstain_reason:
        parts.append(f"bilmiyorum: {answer.abstain_reason}")
    if answer.llm:
        parts.append(f"{answer.llm.prompt_tokens}+{answer.llm.completion_tokens} token")
    print(f"\n({', '.join(parts)})")


def ask(
    pipeline: RAGPipeline, question: str, show_context: bool, history: list[Turn] | None = None
) -> Answer | None:
    """Answer one question and print it, reporting LLM errors without a traceback."""
    try:
        answer = pipeline.answer(question, history)
    except RuntimeError as exc:
        print(f"\nHata: {exc}")
        return None
    if answer.rewritten_question:
        print(f"\n(şöyle anladım: {answer.rewritten_question})")
    print_answer(answer, show_context)
    return answer


def main() -> None:
    """Answer questions from the command line or interactively."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="?", help="omit for interactive mode")
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--show-context", action="store_true", help="print retrieved chunks")
    args = parser.parse_args()

    setup_logging(logging.WARNING)
    try:
        pipeline = build_rag_from_config(PipelineConfig(args.config))
    except RuntimeError as exc:
        sys.exit(str(exc))

    if args.question:
        ask(pipeline, args.question, args.show_context)
        return
    # Interactive mode keeps the conversation so follow-up questions work.
    history: list[Turn] = []
    while True:
        try:
            question = input("\nSoru (boş satır = çıkış): ").strip()
        except EOFError:  # Ctrl-D or the end of piped input
            break
        if not question:
            break
        answer = ask(pipeline, question, args.show_context, history)
        if answer:
            history.append(Turn(question, answer.text))


if __name__ == "__main__":
    main()
