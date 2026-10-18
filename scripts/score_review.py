"""Compare the human labels in <run>/review.yaml with every judge of the run.

Reports, per judge, percent agreement and Cohen's kappa on sentence labels and on answer
correctness, plus the metrics according to the human labels. Writes <run>/review_summary.json.

Usage:
    python scripts/score_review.py --run results/<timestamp>_baseline_answers
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from rag_assistant.evaluation.review import compare_with_judge, human_metrics, load_review
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("score_review")


def main() -> int:
    """Score the review; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="answers run folder")
    args = parser.parse_args()

    setup_logging()
    items, problems = load_review(args.run / "review.yaml")
    for problem in problems:
        logger.error(problem)
    if problems:
        logger.error("Fix the labels above and run again.")
        return 1
    with (args.run / "per_question.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    total = sum(len(item["sentences"]) for item in items)
    human = human_metrics(items, records)
    logger.info(
        "labelled: %d/%d sentences, %d/%d answers",
        human["sentences_labelled"],
        total,
        human["answers_rated"],
        len(items),
    )
    logger.info(
        "human: hallucination rate %s | correctness %s | key-fact rule agrees %s (differs: %s)",
        human["hallucination_rate"],
        human["correctness"],
        human["rule_based_agreement"],
        ", ".join(human["rule_based_disagreements"]) or "-",
    )

    judges = {}
    for path in sorted(args.run.glob("judge_*.jsonl")):
        name = path.stem.removeprefix("judge_")
        with path.open(encoding="utf-8") as f:
            judged = [json.loads(line) for line in f]
        try:
            judges[name] = compare_with_judge(items, judged)
        except ValueError as error:
            logger.error("%s: %s (re-run the judge on this answers run)", name, error)
            return 1
        result = judges[name]
        logger.info(
            "%-16s sentence: agree %s kappa %s | hallucinated: agree %s kappa %s | "
            "correctness: agree %s kappa %s",
            name,
            result["sentence_label"]["agreement"],
            result["sentence_label"]["kappa"],
            result["sentence_hallucinated"]["agreement"],
            result["sentence_hallucinated"]["kappa"],
            result["correctness"]["agreement"],
            result["correctness"]["kappa"],
        )

    summary = {"human": human, "judges": judges}
    out_path = args.run / "review_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("results -> %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
