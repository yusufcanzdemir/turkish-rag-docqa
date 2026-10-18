"""Write a blind review file (review.yaml) for the answers of an answers run.

The file contains what the judge saw, without any verdicts. Label it by hand, then run
scripts/score_review.py. An existing review file is never overwritten (it holds your labels).

Usage:
    python scripts/export_review.py --run results/<timestamp>_baseline_answers
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from rag_assistant.evaluation import EvalSetError, load_eval_set
from rag_assistant.evaluation.review import build_review_items, dump_review
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("export_review")


def main() -> int:
    """Create the review file; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="answers run folder")
    args = parser.parse_args()

    setup_logging()
    out_path = args.run / "review.yaml"
    if out_path.exists():
        logger.error(
            "%s already exists; it may hold your labels. Delete it to start over.", out_path
        )
        return 1

    run_info = json.loads((args.run / "run_info.json").read_text(encoding="utf-8"))
    try:
        questions = {q.id: q for q in load_eval_set(run_info["run"]["eval_set"])}
    except EvalSetError as error:
        logger.error("%s", error)
        return 1
    with (args.run / "per_question.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    items = build_review_items(records, questions)
    dump_review(items, out_path)
    sentences = sum(len(item["sentences"]) for item in items)
    logger.info("%d answers, %d sentences to label -> %s", len(items), sentences, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
