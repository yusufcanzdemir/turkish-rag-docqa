"""Judge the answers of an answers run with an LLM: hallucination and semantic correctness.

Reads <run>/per_question.jsonl written by scripts/eval_answers.py, judges every answered
question and writes <run>/judge_<name>.jsonl and <run>/judge_<name>_summary.json, so the
judgments stay next to the answers they belong to.

Usage:
    python scripts/judge_answers.py --run results/<timestamp>_baseline_answers --judge qwen3.5:9b
"""

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from rag_assistant.evaluation import EvalSetError, load_eval_set
from rag_assistant.evaluation.judge import judge_answer, summarize_judgments
from rag_assistant.evaluation.results import environment_info
from rag_assistant.generation.ollama_client import OllamaClient
from rag_assistant.generation.ollama_server import (
    ensure_ollama_running,
    loaded_models,
    unload_model,
)
from rag_assistant.utils.config import load_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("judge_answers")


def file_safe(name: str) -> str:
    """Model name usable in a file name: "qwen3.5:9b" -> "qwen3.5-9b"."""
    return re.sub(r"[^\w.-]", "-", name)


def main() -> int:
    """Run the judge over one answers run; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="answers run folder")
    parser.add_argument("--judge", required=True, help="judge name in the judges config")
    parser.add_argument("--judges-config", default="configs/judges.yaml", type=Path)
    args = parser.parse_args()

    setup_logging()
    judges = load_config(args.judges_config)["judges"]
    if args.judge not in judges:
        logger.error("Unknown judge '%s'. Available: %s", args.judge, ", ".join(judges))
        return 1
    options = dict(judges[args.judge])
    backend, auto_start = options.pop("backend"), options.pop("auto_start", False)
    if backend != "ollama":
        logger.error("Only the 'ollama' judge backend is supported.")
        return 1

    run_info = json.loads((args.run / "run_info.json").read_text(encoding="utf-8"))
    try:
        questions = {q.id: q for q in load_eval_set(run_info["run"]["eval_set"])}
    except EvalSetError as error:
        logger.error("%s", error)
        return 1
    with (args.run / "per_question.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    answered = [r for r in records if not r["abstained"]]

    host = options["host"]
    try:
        if auto_start:
            ensure_ollama_running(host)
        # Free the GPU: the generator of the run may still be loaded (keep_alive).
        for model in loaded_models(host):
            if model["name"] != options["model"]:
                unload_model(host, model["name"])
        judge = OllamaClient(**options)
        judge.chat([{"role": "user", "content": "Merhaba"}])  # load before timing
        on_gpu = {m["name"]: m["size_vram"] / m["size"] for m in loaded_models(host)}
    except (RuntimeError, OSError) as error:
        logger.error("%s", error)
        return 1
    gpu_share = on_gpu.get(options["model"])
    logger.info("judge %s loaded, %.0f%% on GPU", options["model"], 100 * (gpu_share or 0))

    judged = []
    for i, record in enumerate(answered, start=1):
        result = judge_answer(
            record, questions[record["id"]], judge, options["num_ctx"], options["num_predict"]
        )
        if result.error:
            logger.warning("%s: %s", result.id, result.error)
        logger.info("[%d/%d] %s %s", i, len(answered), result.id, result.correctness)
        judged.append(result)

    n_answerable = sum(r["answerable"] for r in records)
    summary = summarize_judgments(judged, n_answerable)
    summary["judge"].update(
        {"name": args.judge, "options": options, "gpu_share": gpu_share, **environment_info()}
    )

    name = file_safe(args.judge)
    with (args.run / f"judge_{name}.jsonl").open("w", encoding="utf-8") as f:
        for result in judged:
            f.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    (args.run / f"judge_{name}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    keys = ["hallucination_rate", "answers_with_hallucination", "citation_faithfulness"]
    logger.info("%s", {k: summary[k] for k in keys})
    logger.info(
        "correctness %s | semantic accuracy: answered %s, all answerable %s",
        summary["correctness"],
        summary["semantic_accuracy_answered"],
        summary["semantic_accuracy_all"],
    )
    logger.info(
        "sentence labels %s | errors %s", summary["sentence_labels"], summary["judge"]["errors"]
    )
    logger.info("results -> %s", args.run / f"judge_{name}.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
