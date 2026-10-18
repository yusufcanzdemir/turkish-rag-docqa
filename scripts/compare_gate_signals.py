"""Compare abstention signals: best dense cosine vs. best reranker score.

Layer 1 of the "I don't know" mechanism refuses a question when its best retrieval score is
below a threshold. This script asks which score separates answerable from unanswerable
questions better, using the records of re-ranked retrieval runs: ``top_score`` is the dense
cosine the gate uses today, ``scores[0]`` the reranker score of the first chunk.

Writes <out>/<timestamp>_<name>/gate_signals.md, gate_signals.json and one strip plot per
signal and run.

Usage:
    python scripts/compare_gate_signals.py --name phase8 \
        --runs results/<ts>_rerank_bge_retrieval results/<ts>_rerank_qwen_retrieval
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from rag_assistant.evaluation.compare import load_run
from rag_assistant.evaluation.results import create_run_dir
from rag_assistant.evaluation.threshold import plot_score_distribution, roc_auc
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("compare_gate_signals")

# Score of a retrieval record for each signal: the gate score (dense cosine) and the score of
# the first chunk, which is the reranker score in a re-ranked run.
SIGNALS = {
    "dense cosine": lambda record: record["top_score"],
    "reranker": lambda record: record["scores"][0] if record["scores"] else 0.0,
}


def signal_stats(answerable: list[float], unanswerable: list[float]) -> dict[str, float | int]:
    """AUC and what the strictest loss-free threshold would catch.

    The loss-free threshold is the lowest answerable score: every unanswerable question below
    it is refused without losing an answerable one.
    """
    floor = min(answerable)
    return {
        "auc": round(roc_auc(answerable, unanswerable), 3),
        "lossless_threshold": round(floor, 4),
        "unanswerable_caught_lossless": sum(u < floor for u in unanswerable),
        "unanswerable": len(unanswerable),
    }


def main() -> int:
    """Write the gate-signal report; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="report name, e.g. phase8")
    parser.add_argument("--runs", nargs="+", required=True, type=Path, help="retrieval runs")
    parser.add_argument("--out", default="results/comparisons", type=Path)
    args = parser.parse_args()

    setup_logging()
    out_dir = create_run_dir(args.out, f"{args.name}_gate_signals")
    rows, report = [], {}
    for path in args.runs:
        run = load_run(path)
        if run.kind != "retrieval":
            logger.error("%s is not a retrieval run", path)
            return 1
        report[run.config] = {}
        for signal, get in SIGNALS.items():
            groups = {flag: [] for flag in (True, False)}
            for record in run.records.values():
                groups[record["answerable"]].append(get(record))
            stats = signal_stats(groups[True], groups[False])
            report[run.config][signal] = stats
            rows.append(
                f"| {run.config} | {signal} | {stats['auc']:.3f} "
                f"| {stats['lossless_threshold']:.3f} "
                f"| {stats['unanswerable_caught_lossless']}/{stats['unanswerable']} |"
            )
            png = f"{run.config}_{signal.replace(' ', '_')}.png"
            plot_score_distribution(
                groups[True],
                groups[False],
                None,
                out_dir / png,
                f"{run.config}: top-1 {signal} score (AUC {stats['auc']:.2f})",
                xlabel=f"Top-1 {signal} score",
            )

    table = [
        "| Run | Signal | AUC | Loss-free threshold | Unanswerable caught |",
        "|---|---|---|---|---|",
        *rows,
    ]
    md = [
        f"# Abstention signals: {args.name}\n",
        "AUC: probability that a random answerable question scores higher than a random "
        "unanswerable one (0.5 = chance). Loss-free threshold: the lowest answerable score; "
        "unanswerable questions below it are refused without losing an answerable one.\n",
        *table,
        "",
        *[f"![{p.stem}]({p.name})" for p in sorted(out_dir.glob("*.png"))],
        "",
        "Runs: " + ", ".join(f"`{p.as_posix()}`" for p in args.runs),
    ]
    (out_dir / "gate_signals.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "gate_signals.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(table))
    logger.info("report -> %s", out_dir / "gate_signals.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
