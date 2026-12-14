"""Compare layer-1 abstention gates offline with repeated cross-validation.

Needs an answers run made with layer 1 off (``retrieval.min_score: 0``) that records the ranking
scores, and its judge file. Gates: none, today's fixed dense threshold, a fitted threshold on
the dense cosine or on the reranker score, both combined with OR, and a logistic regression on
both. Utility per question: +1 correct, 0 refused, -1 wrong or answered although unanswerable;
partially correct answers are scored with each value of --partial.

Writes <out>/<timestamp>_<name>_gate/gate_analysis.md and gate_analysis.json.

Usage:
    python scripts/analyze_gate.py --run results/<ts>_final_struct_rerank_nogate_answers
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

from rag_assistant.evaluation.gate import (
    FixedGate,
    LogisticGate,
    NoGate,
    OrGate,
    ThresholdGate,
    cross_validate,
    describe_fit,
    load_gate_records,
    total_utility,
)
from rag_assistant.evaluation.results import create_run_dir
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("analyze_gate")

GATES = {
    "none": NoGate,
    "dense fixed 0.80": lambda: FixedGate("dense", 0.80),
    "dense fitted": lambda: ThresholdGate("dense"),
    "rerank fitted": lambda: ThresholdGate("rerank"),
    "dense OR rerank": OrGate,
    "logistic": LogisticGate,
}


def _fmt(stats: dict[str, float]) -> str:
    return f"{stats['mean']:+.1f} [{stats['p05']:+.0f}, {stats['p95']:+.0f}]"


def main() -> int:
    """Run the analysis and write the report; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="answers run with layer 1 off")
    parser.add_argument("--judge-file", default="judge_qwen3.5-9b.jsonl")
    parser.add_argument("--partial", nargs="+", type=float, default=[0.0, -1.0])
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="phase12")
    parser.add_argument("--out", default="results/comparisons", type=Path)
    args = parser.parse_args()
    setup_logging()

    with (args.run / "per_question.jsonl").open(encoding="utf-8") as f:
        generation = [json.loads(line)["timings"].get("generation", 0.0) for line in f]
    seconds_per_llm_call = float(np.mean([g for g in generation if g > 0]))

    report: dict = {
        "run": str(args.run),
        "splits": args.splits,
        "repeats": args.repeats,
        "seed": args.seed,
        "seconds_per_llm_call": round(seconds_per_llm_call, 2),
        "variants": {},
    }
    md = [
        f"# Layer-1 gate analysis: {args.name}\n",
        f"Run: `{args.run}` (layer 1 off). Utility per question: +1 correct (judge), 0 refused, "
        "-1 wrong or answered although unanswerable. Held-out utility over all questions, "
        f"{args.splits}-fold cross-validation repeated {args.repeats}× (seed {args.seed}): "
        "mean [5th, 95th percentile]. A gain is the difference to no gate in the same repeat.\n",
    ]

    for partial in args.partial:
        records = load_gate_records(args.run, args.judge_file, partial)
        utilities = np.array([r.utility for r in records])
        counts = {
            "+1": int((utilities > 0).sum()),
            "0": int((utilities == 0).sum()),
            "-1": int((utilities < 0).sum()),
        }
        variant: dict = {"outcomes": counts, "gates": {}}
        md += [
            f"## Partially correct answers scored {partial:+g}\n",
            f"Outcomes if the LLM answers every question: {counts['+1']} × +1, "
            f"{counts['0']} × 0, {counts['-1']} × -1 (total {utilities.sum():+.0f}).\n",
            "| gate | held-out utility | gain vs none | repeats with gain | refused | "
            "fit on all questions | utility (in-sample) |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, make_gate in GATES.items():
            cv = cross_validate(records, make_gate, args.splits, args.repeats, args.seed)
            summary = cv.summary()
            full = make_gate().fit(records)
            mask = full.refuses(records)
            refused = [
                {
                    "id": r.id,
                    "answerable": r.answerable,
                    "dense": r.dense,
                    "rerank": r.rerank,
                    "utility": r.utility,
                }
                for r, m in zip(records, mask, strict=True)
                if m
            ]
            variant["gates"][name] = {
                "cv": summary,
                "fit_all": describe_fit(full),
                "utility_all": total_utility(records, mask),
                "refused_all": refused,
            }
            md.append(
                f"| {name} | {_fmt(summary['utility'])} | {_fmt(summary['gain_vs_none'])} | "
                f"{summary['share_of_repeats_with_gain']:.0%} | {summary['refused']['mean']:.1f} | "
                f"{describe_fit(full)} | {total_utility(records, mask):+.0f} |"
            )
            logger.info(
                "partial %+g | %-18s held-out %s gain %s refused %.1f | all: %s",
                partial,
                name,
                _fmt(summary["utility"]),
                _fmt(summary["gain_vs_none"]),
                summary["refused"]["mean"],
                describe_fit(full),
            )
        md.append("")
        for name, gate in variant["gates"].items():
            if gate["refused_all"]:
                rows = ", ".join(
                    f"{r['id']} ({r['utility']:+g}{'' if r['answerable'] else ', unans.'})"
                    for r in gate["refused_all"]
                )
                md.append(f"- **{name}** fitted on all questions refuses: {rows}")
        md.append("")
        report["variants"][str(partial)] = variant

    md.append(
        f"Each question a gate refuses saves one LLM call (~{seconds_per_llm_call:.1f} s here). "
        "In-sample utilities are optimistic: the threshold was chosen on the same questions."
    )
    out_dir = create_run_dir(args.out, f"{args.name}_gate")
    (out_dir / "gate_analysis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "gate_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("report -> %s", out_dir / "gate_analysis.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
