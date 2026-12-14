"""Replay the retrieved contexts of an earlier answers run with another generator.

Comparing two LLMs through two full runs mixes generator and retrieval differences. A replay
gives the new LLM exactly the chunks, scores and (rewritten) questions the earlier run used, so
only the generator differs (Phase 13). The source run must have been made without layer 1
(``min_score: 0``), so that every question has its context; the replaying pipeline applies its
own ``min_score`` to the recorded scores.
"""

import json
from pathlib import Path

from rag_assistant.chunking.base import Chunk
from rag_assistant.evaluation.answer_eval import AnswerRecord, score_answer
from rag_assistant.evaluation.dataset import EvalQuestion
from rag_assistant.generation import RAGPipeline, Turn
from rag_assistant.vectorstore.base import SearchResult


class ReplayError(ValueError):
    """The source run cannot be replayed."""


def load_source_records(run_dir: Path) -> dict[str, dict]:
    """Per-question records of a run, by question id.

    Raises:
        ReplayError: If a question was answered without context (layer 1 was on) or the run
            predates the recorded ranking scores.
    """
    with (run_dir / "per_question.jsonl").open(encoding="utf-8") as f:
        records = {r["id"]: r for r in map(json.loads, f)}
    for record in records.values():
        if record["abstain_reason"] == "low_score":
            raise ReplayError(f"{record['id']} was refused by layer 1; replay needs min_score: 0")
        if "scores" not in record:
            raise ReplayError(f"{run_dir} has no ranking scores (made before Phase 12)")
    return records


def index_chunks(chunks: list[Chunk]) -> dict[tuple[str, int, str], Chunk]:
    """Chunks by (source file, page, text), the identity a run record keeps."""
    return {(c.source, c.page, c.text): c for c in chunks}


def results_from_record(
    record: dict, chunks: dict[tuple[str, int, str], Chunk]
) -> list[SearchResult]:
    """Rebuild the retrieved results of a record, with the same scores.

    The first result carries ``top_score`` as its gate score, so ``abstention_score`` and thus
    the layer-1 decision are the same as in a normal run.

    Raises:
        ReplayError: If a recorded chunk is not in the chunks file (other chunking).
    """
    results = []
    for i, (label, text, score) in enumerate(
        zip(record["retrieved"], record["contexts"], record["scores"], strict=True)
    ):
        source, page = label.rsplit(" p.", 1)
        chunk = chunks.get((source, int(page), text))
        if chunk is None:
            raise ReplayError(f"{record['id']}: chunk {label} not found in the chunks file")
        gate = record["top_score"] if i == 0 else None
        results.append(SearchResult(chunk=chunk, score=score, gate_score=gate))
    return results


def replay_answers(
    questions: list[EvalQuestion],
    source: dict[str, dict],
    chunks: dict[tuple[str, int, str], Chunk],
    pipeline: RAGPipeline,
) -> list[AnswerRecord]:
    """Answer every question from the recorded context of the source run.

    Multi-turn questions keep the source run's history and rewritten question (the earlier
    turns are not answered again). The recorded retrieval (and rewrite) time is added to the
    timings, so that total latencies stay comparable with a normal run.

    Raises:
        ReplayError: If a question is missing from the source run.
    """
    records = []
    for question in questions:
        record = source.get(question.id)
        if record is None:
            raise ReplayError(f"{question.id} is not in the source run")
        earlier = {k: v for k, v in record["timings"].items() if k in ("rewrite", "retrieval")}
        answer = pipeline.answer_from_results(
            question.question,
            results_from_record(record, chunks),
            rewritten_question=record["rewritten_question"],
            timings=earlier,
        )
        answer.timings["total"] += sum(earlier.values())
        history = [Turn(t["question"], t["answer"]) for t in record["history"]]
        records.append(score_answer(question, answer, history))
    return records
