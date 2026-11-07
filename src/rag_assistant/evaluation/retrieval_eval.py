"""Run the evaluation questions through a retriever and aggregate retrieval metrics."""

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from rag_assistant.evaluation.dataset import EvalQuestion, GoldSource
from rag_assistant.evaluation.metrics import (
    first_hit_rank,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_assistant.retrieval.base import Retriever
from rag_assistant.vectorstore.base import abstention_score


@dataclass
class RetrievalRecord:
    """Retrieval result of one question.

    Attributes:
        id: Question id.
        type: Question type.
        answerable: Whether the documents contain the answer.
        query: Text sent to the retriever.
        retrieved: "file p.N" of each retrieved chunk, best first.
        scores: Retrieval score of each retrieved chunk.
        top_score: Score the layer-1 abstention threshold sees (cosine scale, see
            ``abstention_score``).
        latency_ms: Retrieval time.
        rank: Rank of the first relevant chunk (None if not found or not answerable).
        hit: Hit@k for each k (answerable questions only).
        recall: Recall@k for each k (answerable questions only).
        tags: Free labels of the question, used to slice the summary.
    """

    id: str
    type: str
    answerable: bool
    query: str
    retrieved: list[str]
    scores: list[float]
    top_score: float
    latency_ms: float
    rank: int | None = None
    hit: dict[int, float] = field(default_factory=dict)
    recall: dict[int, float] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)


def evaluate_retrieval(
    questions: Sequence[EvalQuestion],
    retriever: Retriever,
    ks: Sequence[int] = (1, 3, 5, 10),
) -> list[RetrievalRecord]:
    """Retrieve chunks for every question and score them against the gold pages.

    Multi-turn questions are sent as they are, without the follow-up rewrite: this measures
    retrieval without conversation memory. Unanswerable questions are retrieved too, because
    their top scores are needed to calibrate the abstention threshold.

    Args:
        questions: Evaluation questions.
        retriever: Retriever under test.
        ks: Cut-offs for Hit@k and Recall@k; the largest one is the retrieval depth.

    Returns:
        One record per question, in input order.
    """
    depth = max(ks)
    records: list[RetrievalRecord] = []
    for q in questions:
        start = time.perf_counter()
        results = retriever.retrieve(q.question, depth)
        latency_ms = (time.perf_counter() - start) * 1000

        pages = [GoldSource(file=r.chunk.source, page=r.chunk.page) for r in results]
        record = RetrievalRecord(
            id=q.id,
            type=q.type,
            answerable=q.answerable,
            query=q.question,
            retrieved=[f"{p.file} p.{p.page}" for p in pages],
            scores=[round(r.score, 4) for r in results],
            top_score=round(abstention_score(results), 4),
            latency_ms=round(latency_ms, 1),
            tags=list(q.tags),
        )
        if q.answerable:
            record.rank = first_hit_rank(pages, q.gold_sources)
            record.hit = {k: hit_at_k(record.rank, k) for k in ks}
            record.recall = {k: recall_at_k(pages, q.gold_sources, k) for k in ks}
        records.append(record)
    return records


def _metric_block(records: Sequence[RetrievalRecord], ks: Sequence[int]) -> dict[str, Any]:
    """Mean Hit@k, Recall@k and MRR over answerable records."""
    n = len(records)
    return {
        "n": n,
        **{f"hit@{k}": round(sum(r.hit[k] for r in records) / n, 4) for k in ks},
        **{f"recall@{k}": round(sum(r.recall[k] for r in records) / n, 4) for k in ks},
        f"mrr@{max(ks)}": round(sum(reciprocal_rank(r.rank) for r in records) / n, 4),
    }


def _score_stats(scores: list[float]) -> dict[str, float] | None:
    """Min / median / max of a list of scores."""
    if not scores:
        return None
    return {
        "min": round(min(scores), 4),
        "median": round(statistics.median(scores), 4),
        "max": round(max(scores), 4),
    }


def _tag_slices(
    records: Sequence[RetrievalRecord], tag: str, ks: Sequence[int]
) -> dict[str, dict[str, Any] | None]:
    """Metric blocks of the records with and without ``tag`` (None for an empty side)."""
    with_tag = [r for r in records if tag in r.tags]
    without = [r for r in records if tag not in r.tags]
    return {
        "with": _metric_block(with_tag, ks) if with_tag else None,
        "without": _metric_block(without, ks) if without else None,
    }


def summarize_retrieval(
    records: Sequence[RetrievalRecord],
    ks: Sequence[int] = (1, 3, 5, 10),
    slice_tags: Sequence[str] = (),
) -> dict[str, Any]:
    """Aggregate per-question records into overall and per-type metrics.

    Args:
        records: Output of :func:`evaluate_retrieval` (same ``ks``).
        ks: Cut-offs used for the records.
        slice_tags: Tags to slice by; for each one the metrics of the answerable questions
            with and without the tag are added under ``by_tag`` (``None`` for an empty side).

    Returns:
        A JSON-serialisable summary: metrics overall, by type and by tag (answerable questions
        only), top-1 score statistics for answerable vs. unanswerable questions, and mean
        latency.
    """
    answerable = [r for r in records if r.answerable]
    by_type: dict[str, list[RetrievalRecord]] = {}
    for r in answerable:
        by_type.setdefault(r.type, []).append(r)

    return {
        "overall": _metric_block(answerable, ks) if answerable else None,
        "by_type": {t: _metric_block(rs, ks) for t, rs in sorted(by_type.items())},
        "by_tag": {tag: _tag_slices(answerable, tag, ks) for tag in slice_tags},
        "top_score": {
            "answerable": _score_stats([r.top_score for r in answerable]),
            "unanswerable": _score_stats([r.top_score for r in records if not r.answerable]),
        },
        "latency_ms_mean": round(statistics.mean(r.latency_ms for r in records), 1)
        if records
        else None,
        "misses": [r.id for r in answerable if r.rank is None],
    }
