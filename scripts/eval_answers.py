"""Answer the evaluation set with the full pipeline and compute rule-based answer metrics.

Abstention, key-fact accuracy, citation accuracy and latency; no judge model. Results are
written to results/<timestamp>_<config>_answers/ and are the input of the LLM-judge pass.

Usage:
    python scripts/eval_answers.py [--config configs/hybrid.yaml]
                                   [--eval-set data/eval/questions.yaml]
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from rag_assistant.evaluation import EvalSetError, load_eval_set
from rag_assistant.evaluation.answer_eval import run_answers, summarize_answers
from rag_assistant.evaluation.results import create_run_dir, save_run
from rag_assistant.pipeline import DEFAULT_CONFIG, PipelineConfig, build_rag_from_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("eval_answers")


def log_summary(summary: dict) -> None:
    """Log the main numbers of a run."""
    columns = ["strict_accuracy", "key_fact_recall", "false_abstention_rate", "cited_gold_rate"]
    logger.info("%-12s %3s  %s", "", "n", "  ".join(f"{c:>21}" for c in columns))
    for name, block in {"ANSWERABLE": summary["answerable"], **summary["by_type"]}.items():
        values = "  ".join(
            f"{block[c]:>21.3f}" if block[c] is not None else f"{'-':>21}" for c in columns
        )
        logger.info("%-12s %3d  %s", name, block["n"], values)

    un = summary["unanswerable"]
    logger.info(
        "unanswerable: %d/%d correctly abstained (layer 1: %d, layer 2: %d); answered: %s",
        round(un["correct_abstention_rate"] * un["n"]),
        un["n"],
        un["abstained_by_layer"]["low_score"],
        un["abstained_by_layer"]["llm"],
        ", ".join(un["answered"]) or "-",
    )
    logger.info("answers: %s | latency (s): %s", summary["answers"], summary["latency_s"])
    for name, ids in summary["failures"].items():
        if ids:
            logger.info("%s: %s", name, ", ".join(ids))


def main() -> int:
    """Run the answer evaluation; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--eval-set", default="data/eval/questions.yaml", type=Path)
    parser.add_argument("--results-dir", default="results", type=Path)
    args = parser.parse_args()

    setup_logging()
    try:
        questions = load_eval_set(args.eval_set)
    except EvalSetError as error:
        logger.error("%s\nRun scripts/check_eval_set.py for details.", error)
        return 1

    config = PipelineConfig(args.config)
    try:
        pipeline = build_rag_from_config(config)
        # Load the LLM and CUDA kernels before timing (model load alone takes ~8 s).
        pipeline.retriever.retrieve("ısınma sorgusu", 1)
        pipeline.llm.chat([{"role": "user", "content": "Merhaba"}])
    except RuntimeError as error:
        logger.error("%s", error)
        return 1

    start = time.perf_counter()
    try:
        records = run_answers(questions, pipeline)
    except RuntimeError as error:  # e.g. Ollama stopped during the run
        logger.error("%s", error)
        return 1
    logger.info("%d questions answered in %.0f s", len(records), time.perf_counter() - start)

    summary = summarize_answers(records)
    log_summary(summary)

    run_dir = create_run_dir(args.results_dir, f"{config.name}_answers")
    extra = {"eval_set": args.eval_set.as_posix(), "questions": len(questions)}
    save_run(run_dir, args.config, summary, [r.to_dict() for r in records], extra)
    logger.info("results -> %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
