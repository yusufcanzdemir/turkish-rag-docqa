"""Measure retrieval quality (Hit@k, Recall@k, MRR) of a config on the evaluation set.

Retrieval only, no LLM. Results are written to results/<timestamp>_<config>_retrieval/.

Usage:
    python scripts/eval_retrieval.py [--config configs/hybrid.yaml]
                                     [--eval-set data/eval/questions.yaml] [-k 1 3 5 10]
"""

import argparse
import logging
import sys
from pathlib import Path

from rag_assistant.evaluation import EvalSetError, load_eval_set
from rag_assistant.evaluation.results import (
    create_run_dir,
    gpu_memory_mib,
    reset_gpu_peak,
    save_run,
)
from rag_assistant.evaluation.retrieval_eval import evaluate_retrieval, summarize_retrieval
from rag_assistant.pipeline import DEFAULT_CONFIG, PipelineConfig, build_retriever_from_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("eval_retrieval")


def log_table(summary: dict, ks: list[int]) -> None:
    """Log overall and per-type metrics as an aligned table."""
    columns = [f"hit@{k}" for k in ks] + [f"recall@{max(ks)}", f"mrr@{max(ks)}"]
    logger.info("%-12s %3s  %s", "", "n", "  ".join(f"{c:>9}" for c in columns))
    rows = {"ALL": summary["overall"], **summary["by_type"]}
    for name, block in rows.items():
        values = "  ".join(f"{block[c]:>9.3f}" for c in columns)
        logger.info("%-12s %3d  %s", name, block["n"], values)


def main() -> int:
    """Run the retrieval evaluation; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--eval-set", default="data/eval/questions.yaml", type=Path)
    parser.add_argument("-k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--results-dir", default="results", type=Path)
    args = parser.parse_args()
    ks = sorted(set(args.k))

    setup_logging()
    try:
        questions = load_eval_set(args.eval_set)
    except EvalSetError as error:
        logger.error("%s\nRun scripts/check_eval_set.py for details.", error)
        return 1

    config = PipelineConfig(args.config)
    try:
        retriever = build_retriever_from_config(config)
    except RuntimeError as error:
        logger.error("%s", error)
        return 1
    # The first query loads CUDA kernels (~0.5 s); keep it out of the latency numbers.
    retriever.retrieve("ısınma sorgusu", 1)
    # Models are loaded: measure what they hold, then the peak while answering queries
    # (loading peaks are misleading: the embedder is loaded in fp32 before switching to fp16).
    loaded = gpu_memory_mib()
    reset_gpu_peak()

    records = evaluate_retrieval(questions, retriever, ks)
    summary = summarize_retrieval(records, ks)

    log_table(summary, ks)
    scores = summary["top_score"]
    logger.info("top-1 score answerable:   %s", scores["answerable"])
    logger.info("top-1 score unanswerable: %s", scores["unanswerable"])
    logger.info("mean retrieval latency: %.1f ms", summary["latency_ms_mean"])
    # Embedding model + reranker (if any); the LLM runs in Ollama and is not included.
    gpu = None
    if loaded is not None:
        gpu = {"loaded_mib": loaded["allocated"], "query_peak_mib": gpu_memory_mib()["peak"]}
        logger.info(
            "GPU memory (PyTorch): %.0f MiB after loading, %.0f MiB peak during queries",
            gpu["loaded_mib"],
            gpu["query_peak_mib"],
        )
    if summary["misses"]:
        logger.info("no relevant chunk in top %d: %s", max(ks), ", ".join(summary["misses"]))

    run_dir = create_run_dir(args.results_dir, f"{config.name}_retrieval")
    extra = {
        "eval_set": args.eval_set.as_posix(),
        "ks": ks,
        "questions": len(questions),
        "gpu_memory": gpu,
    }
    save_run(run_dir, args.config, summary, records, extra)
    logger.info("results -> %s", run_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
