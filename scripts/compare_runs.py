"""Compare experiment runs and write a Markdown report with a chart.

The first run of each kind is the reference: per-question changes are reported against it.
Output: <out>/<timestamp>_<name>/comparison.md and hit_by_type.png.

Usage:
    python scripts/compare_runs.py --name phase7 \
        --retrieval results/<ts>_baseline_retrieval results/<ts>_hybrid_retrieval \
        --answers results/<ts>_baseline_answers results/<ts>_hybrid_answers
"""

import argparse
import logging
import sys
from pathlib import Path

from rag_assistant.evaluation.compare import (
    answers_table,
    correctness_changes,
    load_run,
    plot_accuracy_vs_latency,
    plot_hit_by_type,
    rank_changes,
    retrieval_table,
)
from rag_assistant.evaluation.results import create_run_dir
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("compare_runs")


def main() -> int:
    """Write the comparison report; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="report name, e.g. phase7")
    parser.add_argument("--retrieval", nargs="*", default=[], type=Path)
    parser.add_argument("--answers", nargs="*", default=[], type=Path)
    parser.add_argument("--judge", default="qwen3.5-9b", help="judge file name part")
    parser.add_argument("-k", type=int, default=5, help="cut-off for the chart and rank changes")
    parser.add_argument("--plot", nargs="*", help="configs to draw (max 4; default: all)")
    parser.add_argument("--out", default="results/comparisons", type=Path)
    args = parser.parse_args()

    setup_logging()
    retrieval = [load_run(p) for p in args.retrieval]
    answers = [load_run(p) for p in args.answers]
    out_dir = create_run_dir(args.out, args.name)
    sections = [f"# Comparison: {args.name}\n"]

    if retrieval:
        sections += ["## Retrieval (answerable questions)\n", retrieval_table(retrieval), ""]
        reference = retrieval[0]
        for run in retrieval[1:]:
            changes = rank_changes(reference, run, args.k)
            sections.append(
                f"- **{run.config}** vs {reference.config}, first relevant chunk in top {args.k}: "
                f"gained {', '.join(changes['gained']) or '–'}; "
                f"lost {', '.join(changes['lost']) or '–'}"
            )
        plotted = [r for r in retrieval if not args.plot or r.config in args.plot]
        plot_hit_by_type(
            plotted, args.k, out_dir / "hit_by_type.png", f"Hit@{args.k} by question type"
        )
        sections += ["", "![Hit by question type](hit_by_type.png)", ""]

    if answers:
        sections += ["## Answers\n", answers_table(answers, args.judge), ""]
        reference = answers[0]
        for run in answers[1:]:
            changes = correctness_changes(reference, run, args.judge)
            sections.append(
                f"- **{run.config}** vs {reference.config} ({args.judge} labels): "
                f"better {', '.join(changes['better']) or '–'}; "
                f"worse {', '.join(changes['worse']) or '–'}"
            )
        sections.append("")
        judged = [r for r in answers if args.judge in r.judges]
        if len(judged) > 1:
            plot_accuracy_vs_latency(
                judged,
                args.judge,
                out_dir / "accuracy_vs_latency.png",
                "Correctness vs. answer time",
            )
            sections += ["![Correctness vs. answer time](accuracy_vs_latency.png)", ""]

    sections.append("Runs: " + ", ".join(f"`{r.path.as_posix()}`" for r in [*retrieval, *answers]))
    report = "\n".join(sections) + "\n"
    (out_dir / "comparison.md").write_text(report, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)
    logger.info("report -> %s", out_dir / "comparison.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
