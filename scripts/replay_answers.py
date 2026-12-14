"""Answer the evaluation set with another LLM on the recorded contexts of an earlier run.

The generator of ``--config`` answers from exactly the chunks, scores and rewritten questions
of ``--source-run`` (an answers run made with ``min_score: 0``), so only the generator differs.
The layer-1 threshold of ``--config`` is applied to the recorded scores. The output is a normal
answers run (results/<timestamp>_<config>_answers/), so scripts/judge_answers.py and
scripts/compare_runs.py work on it.

Usage:
    python scripts/replay_answers.py --config configs/bilge9b_fewshot.yaml
        --source-run results/20261213-221132_final_struct_rerank_nogate_answers
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from rag_assistant.evaluation import EvalSetError, load_eval_set
from rag_assistant.evaluation.answer_eval import summarize_answers
from rag_assistant.evaluation.replay import (
    ReplayError,
    index_chunks,
    load_source_records,
    replay_answers,
    results_from_record,
)
from rag_assistant.evaluation.results import create_run_dir, save_run
from rag_assistant.generation.prompts import build_messages
from rag_assistant.pipeline import PipelineConfig, build_rag_from_config, load_chunks
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("replay_answers")


class _NoRetriever:
    """Placeholder: a replay never retrieves."""

    def retrieve(self, query: str, k: int) -> list:
        raise RuntimeError("A replay pipeline must not retrieve")


def main() -> int:
    """Run the replay; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--eval-set", default="data/eval/questions.yaml", type=Path)
    parser.add_argument("--results-dir", default="results", type=Path)
    parser.add_argument("--limit", type=int, help="answer only the first N questions (smoke test)")
    args = parser.parse_args()

    setup_logging()
    try:
        questions = load_eval_set(args.eval_set)[: args.limit]
        source = load_source_records(args.source_run)
    except (EvalSetError, ReplayError) as error:
        logger.error("%s", error)
        return 1

    config = PipelineConfig(args.config)
    chunks = index_chunks(load_chunks(config.chunks_path))
    pipeline = build_rag_from_config(config, retriever=_NoRetriever())
    # Warm-up (CUDA kernels) before timing, with a real answer request.
    warmup = source[questions[0].id]
    pipeline.llm.chat(build_messages(warmup["question"], results_from_record(warmup, chunks)))

    start = time.perf_counter()
    try:
        records = replay_answers(questions, source, chunks, pipeline)
    except ReplayError as error:
        logger.error("%s", error)
        return 1
    logger.info("%d questions answered in %.0f s", len(records), time.perf_counter() - start)

    summary = summarize_answers(records)
    logger.info(
        "strict accuracy %.3f | false refusals %.3f | unanswerable refused %.3f | latency %s",
        summary["answerable"]["strict_accuracy"],
        summary["answerable"]["false_abstention_rate"],
        summary["unanswerable"]["correct_abstention_rate"],
        summary["latency_s"],
    )

    run_dir = create_run_dir(args.results_dir, f"{config.name}_answers")
    extra = {
        "eval_set": args.eval_set.as_posix(),
        "questions": len(questions),
        "replayed_from": args.source_run.as_posix(),
    }
    save_run(run_dir, args.config, summary, [r.to_dict() for r in records], extra)
    logger.info("results -> %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
