"""Show how the layer-1 abstention threshold would act on an answers run.

Uses the top-1 retrieval score of every question as the pipeline saw it (after follow-up
rewriting). Writes <run>/threshold_scores.png and <run>/threshold_sweep.json.

Usage:
    python scripts/calibrate_threshold.py --run results/<timestamp>_baseline_answers
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

from rag_assistant.evaluation.threshold import plot_score_distribution, sweep_thresholds
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("calibrate_threshold")


def main() -> int:
    """Run the sweep and draw the plot; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="answers run folder")
    args = parser.parse_args()

    setup_logging()
    with (args.run / "per_question.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    config = yaml.safe_load((args.run / "config.yaml").read_text(encoding="utf-8"))
    current = config["retrieval"]["min_score"]

    answerable = [r["top_score"] for r in records if r["answerable"]]
    unanswerable = [r["top_score"] for r in records if not r["answerable"]]
    candidates = sorted({round(0.78 + 0.01 * i, 2) for i in range(11)} | {current})
    rows = sweep_thresholds(answerable, unanswerable, candidates)

    logger.info("threshold  answerable lost  unanswerable caught")
    for row in rows:
        marker = "  <- current" if row["threshold"] == current else ""
        logger.info(
            "%9.2f  %8d/%d  %13d/%d%s",
            row["threshold"],
            row["answerable_lost"],
            len(answerable),
            row["unanswerable_caught"],
            len(unanswerable),
            marker,
        )
    logger.info(
        "answerable: min %.4f | unanswerable: max %.4f",
        min(answerable),
        max(unanswerable),
    )

    (args.run / "threshold_sweep.json").write_text(
        json.dumps({"current": current, "sweep": rows}, indent=2), encoding="utf-8"
    )
    plot_path = args.run / "threshold_scores.png"
    plot_score_distribution(
        answerable,
        unanswerable,
        current,
        plot_path,
        f"Top-1 retrieval scores, config '{args.run.name.split('_')[1]}'",
    )
    logger.info("plot -> %s", plot_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
