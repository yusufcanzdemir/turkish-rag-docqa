"""Measure follow-up rewriting with and without the subject guard (D-039).

For every case of ``--cases`` the history questions are answered by the pipeline (as in the web
UI), then the last question is rewritten once by the LLM. The same rewrite is scored twice:
``before`` = usable-question check only (D-035), ``after`` = ``choose_query`` with the guard
that rejects rewrites dropping a name the question gave itself. A query is correct if it
contains every name in the case's ``subject`` and none of its ``absent``. The top retrieved
file of both queries is recorded too. Output: results/<timestamp>_<config>_rewrites/.

Usage:
    python scripts/eval_rewrites.py [--config configs/final_struct_rerank.yaml]
"""

import argparse
import logging
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

from rag_assistant.evaluation.results import create_run_dir, save_run
from rag_assistant.generation.answer import choose_query, clean_rewrite, fallback_query
from rag_assistant.generation.prompts import Turn, build_rewrite_messages
from rag_assistant.pipeline import DEFAULT_CONFIG, PipelineConfig, build_rag_from_config
from rag_assistant.utils.logging import setup_logging
from rag_assistant.utils.text import turkish_lower

logger = logging.getLogger("eval_rewrites")


def has_subject(query: str, subject: list[str], absent: list[str] | None = None) -> bool:
    """True if every name of ``subject`` starts a word of ``query``, and none of ``absent``.

    Names match by their first 5 letters, as in ``choose_query``.
    """
    words = [turkish_lower(w) for w in re.findall(r"\w+", query)]

    def found(name: str) -> bool:
        return any(w.startswith(turkish_lower(name)[:5]) for w in words)

    return all(map(found, subject)) and not any(map(found, absent or []))


def main() -> int:
    """Rewrite every case once and save both scorings as a run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--cases", default="data/eval/rewrite_cases.yaml", type=Path)
    parser.add_argument("--results-dir", default="results", type=Path)
    args = parser.parse_args()
    setup_logging()

    cases = yaml.safe_load(args.cases.read_text(encoding="utf-8"))["cases"]
    config = PipelineConfig(args.config)
    pipeline = build_rag_from_config(config)
    k = config["retrieval"].get("top_k", 5)

    def top_file(query: str) -> str | None:
        results = pipeline.retriever.retrieve(query, k)
        return results[0].chunk.source if results else None

    records = []
    for case in cases:
        history: list[Turn] = []
        for earlier in case["history"]:
            history.append(Turn(earlier, pipeline.answer(earlier, list(history)).text))
        question, recent = case["question"], history[-pipeline.max_history_turns :]
        raw = pipeline.llm.chat(build_rewrite_messages(question, recent)).text
        before = clean_rewrite(raw, fallback_query(question, recent))
        after = choose_query(question, raw, recent)
        record = {
            "id": case["id"],
            "kind": case["kind"],
            "history": case["history"],
            "question": question,
            "subject": case["subject"],
            "raw_rewrite": raw.strip(),
            "before": before,
            "after": after,
            "before_ok": has_subject(before, case["subject"], case.get("absent")),
            "after_ok": has_subject(after, case["subject"], case.get("absent")),
            "guard_used": before != after,
            "before_top_file": top_file(before),
            "after_top_file": top_file(after),
        }
        records.append(record)
        logger.info(
            "%s %s | before %s | after %s",
            case["id"],
            "GUARD" if record["guard_used"] else "     ",
            "ok " if record["before_ok"] else "BAD",
            "ok " if record["after_ok"] else "BAD",
        )

    summary: dict = {"cases": len(records)}
    for kind in sorted({r["kind"] for r in records}):
        group = [r for r in records if r["kind"] == kind]
        summary[kind] = {
            "n": len(group),
            "before_ok": sum(r["before_ok"] for r in group),
            "after_ok": sum(r["after_ok"] for r in group),
            "guard_used": sum(r["guard_used"] for r in group),
        }
    summary["guard_used_total"] = Counter(r["guard_used"] for r in records)[True]

    run_dir = create_run_dir(args.results_dir, f"{config.name}_rewrites")
    save_run(run_dir, args.config, summary, records, {"eval_set": str(args.cases)})
    logger.info("Summary: %s", summary)
    logger.info("Saved to %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
