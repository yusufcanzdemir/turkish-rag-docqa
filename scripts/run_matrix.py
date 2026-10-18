"""Run the retrieval evaluation for every combination of an experiment matrix.

Stage A of the Phase 9 experiment design: retrieval-side settings (chunking, embedding, retrieval
strategy, re-ranking) are screened with retrieval metrics only, which takes seconds per config;
the best ones go on to the full pipeline with an LLM and a judge.

Missing chunks and indexes are built once and shared (content-addressed, D-022); loaded models
are reused between combinations that share them.

Output: results/matrix/<timestamp>_<name>/ with matrix.yaml, one generated config and one
retrieval run per combination (configs/, runs/), summary.csv and matrix.md.

Usage:
    python scripts/run_matrix.py --matrix configs/matrix/phase8_check.yaml
"""

import argparse
import csv
import json
import logging
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from rag_assistant.evaluation import EvalSetError, load_eval_set
from rag_assistant.evaluation.matrix import Combination, expand, load_matrix
from rag_assistant.evaluation.results import create_run_dir, environment_info, save_run
from rag_assistant.evaluation.retrieval_eval import evaluate_retrieval, summarize_retrieval
from rag_assistant.pipeline import (
    ModelCache,
    PipelineConfig,
    build_index,
    build_retriever_from_config,
    digest,
    ensure_chunks,
    index_is_current,
    load_chunks,
)
from rag_assistant.utils.config import load_config
from rag_assistant.utils.logging import setup_logging

logger = logging.getLogger("run_matrix")


def model_order(combination: Combination) -> tuple[str, str]:
    """Sort key that groups combinations sharing an embedder and a reranker (fewer reloads)."""
    data = combination.data
    reranking = data.get("reranking") or {}
    return digest(data["embedding"]), digest(reranking) if reranking.get("enabled") else ""


def prepare(config: PipelineConfig, models: ModelCache) -> None:
    """Build the chunks and, for dense and hybrid retrieval, the index if they are missing."""
    ensure_chunks(config)
    if config["retrieval"]["strategy"] in ("dense", "hybrid") and not index_is_current(config):
        start = time.perf_counter()
        build_index(config, models.embedder(config))
        logger.info("Built index %s (%.0fs)", config.index_name, time.perf_counter() - start)


def summary_row(
    combination: Combination, config: PipelineConfig, summary: dict[str, Any], ks: list[int]
) -> dict:
    """One CSV row: axis values, chunk statistics and the overall retrieval metrics.

    Chunk count and median length are reported so that a chunking effect can be told apart
    from a chunk-size effect.
    """
    overall = summary["overall"]
    depth = max(ks)
    sizes = [len(c.text) for c in load_chunks(config.chunks_path)]
    row: dict[str, Any] = {"config": combination.name, **combination.axes, "n": overall["n"]}
    row["chunks"] = len(sizes)
    row["median_chars"] = int(statistics.median(sizes))
    row.update({f"hit@{k}": overall[f"hit@{k}"] for k in ks})
    row[f"recall@{depth}"] = overall[f"recall@{depth}"]
    row[f"mrr@{depth}"] = overall[f"mrr@{depth}"]
    row["latency_ms"] = summary["latency_ms_mean"]
    return row


def markdown_table(rows: list[dict[str, Any]]) -> str:
    """Rows as a Markdown table; the best value of each metric column is bold."""
    columns = list(rows[0])
    metrics = [c for c in columns if c.startswith(("hit@", "recall@", "mrr@"))]
    best = {c: max(r[c] for r in rows) for c in metrics}
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        cells = []
        for column in columns:
            value = row[column]
            if column in metrics:
                text = f"{value:.2f}"
                cells.append(f"**{text}**" if value == best[column] else text)
            elif column == "latency_ms":
                cells.append(f"{value:.0f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    """Run the matrix; return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--eval-set", default="data/eval/questions.yaml", type=Path)
    parser.add_argument("-k", nargs="+", type=int, default=[1, 3, 5, 10])
    parser.add_argument("--results-dir", default="results/matrix", type=Path)
    args = parser.parse_args()
    ks = sorted(set(args.k))

    setup_logging()
    try:
        questions = load_eval_set(args.eval_set)
        matrix = load_matrix(args.matrix)
    except (EvalSetError, ValueError) as error:
        logger.error("%s", error)
        return 1
    combinations = expand(load_config(matrix.base), matrix.axes)
    logger.info("%s: %d combinations", matrix.name, len(combinations))

    out_dir = create_run_dir(args.results_dir, matrix.name)
    shutil.copyfile(args.matrix, out_dir / "matrix.yaml")
    (out_dir / "configs").mkdir()
    models = ModelCache()
    rows_by_name: dict[str, dict[str, Any]] = {}
    for i, combination in enumerate(sorted(combinations, key=model_order), start=1):
        config_path = out_dir / "configs" / f"{combination.name}.yaml"
        config_path.write_text(
            yaml.safe_dump(combination.data, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        config = PipelineConfig(config_path)
        logger.info("[%d/%d] %s", i, len(combinations), combination.name)
        try:
            prepare(config, models)
            retriever = build_retriever_from_config(config, models)
        except (RuntimeError, ValueError) as error:
            logger.error("%s: %s", combination.name, error)
            return 1
        retriever.retrieve("ısınma sorgusu", 1)  # first query loads CUDA kernels

        records = evaluate_retrieval(questions, retriever, ks)
        summary = summarize_retrieval(records, ks)
        run_dir = create_run_dir(out_dir / "runs", f"{combination.name}_retrieval")
        extra = {
            "eval_set": args.eval_set.as_posix(),
            "ks": ks,
            "questions": len(questions),
            "matrix": matrix.name,
            "axes": combination.axes,
        }
        save_run(run_dir, config_path, summary, records, extra)
        rows_by_name[combination.name] = summary_row(combination, config, summary, ks)

    rows = [rows_by_name[c.name] for c in combinations]  # matrix order, not run order
    with (out_dir / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    table = markdown_table(rows)
    report = [
        f"# Matrix: {matrix.name}\n",
        f"Base config `{matrix.base.as_posix()}`, eval set `{args.eval_set.as_posix()}`, "
        f"{rows[0]['n']} answerable questions, retrieval only (no follow-up rewriting).\n",
        table,
        "",
    ]
    (out_dir / "matrix.md").write_text("\n".join(report), encoding="utf-8")
    (out_dir / "run_info.json").write_text(
        json.dumps({"environment": environment_info()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    sys.stdout.reconfigure(encoding="utf-8")
    print(table)
    logger.info("results -> %s", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
