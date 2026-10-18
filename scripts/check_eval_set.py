"""Validate the evaluation question set and print a summary.

Checks the structure of every question, then checks gold sources and key facts against the
processed pages (run scripts/ingest.py first). Exits with status 1 if there are errors.

Usage:
    python scripts/check_eval_set.py [--eval-set data/eval/questions.yaml]
                                     [--config configs/hybrid.yaml]
"""

import argparse
import logging
import sys
from collections import Counter
from pathlib import Path

from rag_assistant.evaluation import (
    QUESTION_TYPES,
    EvalSetError,
    check_against_corpus,
    load_eval_set,
    load_page_texts,
)
from rag_assistant.pipeline import DEFAULT_CONFIG
from rag_assistant.utils.config import load_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("check_eval_set")


def main() -> int:
    """Run all checks; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eval-set", default="data/eval/questions.yaml", type=Path)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()

    setup_logging()
    try:
        questions = load_eval_set(args.eval_set)
    except EvalSetError as error:
        for problem in error.problems:
            logger.error(problem)
        logger.error("%d structural problem(s); corpus checks skipped", len(error.problems))
        return 1

    pages_dir = Path(load_config(args.config)["paths"]["processed_dir"]) / "pages"
    page_texts = load_page_texts(pages_dir)
    if not page_texts:
        logger.error("No processed pages in %s. Run scripts/ingest.py first.", pages_dir)
        return 1
    report = check_against_corpus(questions, page_texts)
    for warning in report.warnings:
        logger.warning(warning)
    for error in report.errors:
        logger.error(error)

    types = Counter(q.type for q in questions)
    answerable = sum(q.answerable for q in questions)
    logger.info(
        "%d questions (%d answerable, %d unanswerable) | %s",
        len(questions),
        answerable,
        len(questions) - answerable,
        ", ".join(f"{t}: {types[t]}" for t in QUESTION_TYPES),
    )
    docs = Counter(s.file for q in questions for s in q.gold_sources)
    for file, count in docs.most_common():
        logger.info("  %3d gold source(s) in %s", count, file)

    if report.errors:
        logger.error("%d error(s), %d warning(s)", len(report.errors), len(report.warnings))
        return 1
    logger.info("OK (%d warning(s))", len(report.warnings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
