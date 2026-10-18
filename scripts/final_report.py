"""Build the final results report from selected runs of all phases.

A small YAML file lists the runs that tell the story of the project, each with a label:

    name: final
    retrieval:                       # in project order
      - {label: "dense (P6)", run: results/<ts>_baseline_retrieval}
    answers:
      - {label: "hybrid (P7)", run: results/<ts>_hybrid_answers}
    plot_answers: ["hybrid (P7)"]    # optional: answer runs to draw (at most 4)
    notes: "free text put under the title"

Output: <out>/<timestamp>_<name>/report.md with the retrieval and answer tables, a progression
chart of retrieval metrics and a correctness-vs-latency chart.

Usage:
    python scripts/final_report.py --spec results/final/report_spec.yaml
"""

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

import yaml

from rag_assistant.evaluation.compare import (
    answers_table,
    load_run,
    plot_accuracy_vs_latency,
    plot_progression,
    retrieval_table,
)
from rag_assistant.evaluation.results import create_run_dir
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("final_report")


def labelled(entries: list[dict]) -> list:
    """Load the runs of a spec section and use their labels as config names."""
    return [dataclasses.replace(load_run(e["run"]), config=e["label"]) for e in entries]


def main() -> int:
    """Write the report; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--judge", default="qwen3.5-9b", help="judge file name part")
    parser.add_argument("--out", default="results/final", type=Path)
    args = parser.parse_args()

    setup_logging()
    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    retrieval = labelled(spec.get("retrieval", []))
    answers = labelled(spec.get("answers", []))
    out_dir = create_run_dir(args.out, spec["name"])
    sections = [f"# Results: {spec['name']}\n"]
    if spec.get("notes"):
        sections += [spec["notes"].strip(), ""]

    if retrieval:
        sections += ["## Retrieval (answerable questions)\n", retrieval_table(retrieval), ""]
        plot_progression(retrieval, out_dir / "retrieval_progression.png", "Retrieval by step")
        sections += ["![Retrieval by step](retrieval_progression.png)", ""]
    if answers:
        sections += ["## Answers\n", answers_table(answers, args.judge), ""]
        # At most 4 runs per chart (one colour each); `plot_answers` picks them by label.
        chosen = spec.get("plot_answers") or [r.config for r in answers][:4]
        judged = [r for r in answers if args.judge in r.judges and r.config in chosen]
        if len(judged) > 1:
            plot_accuracy_vs_latency(
                judged, args.judge, out_dir / "accuracy_vs_latency.png", "Correctness vs. time"
            )
            sections += ["![Correctness vs. answer time](accuracy_vs_latency.png)", ""]

    runs = [*spec.get("retrieval", []), *spec.get("answers", [])]
    sections.append("Runs: " + ", ".join(f"`{e['run']}` ({e['label']})" for e in runs))
    (out_dir / "report.md").write_text("\n".join(sections) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(sections))
    logger.info("report -> %s", out_dir / "report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
