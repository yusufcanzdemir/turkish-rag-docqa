"""Run the full RAG pipeline on the evaluation set and compute rule-based answer metrics.

These metrics need no judge model, so they are cheap and unbiased, but they are lower bounds:
an answer that paraphrases a key fact ("yüzde elli" instead of "%50") counts as missing it.
Semantic correctness and hallucination are measured by an LLM judge in a separate pass, which
reads the records written here (including the retrieved context).
"""

import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from rag_assistant.evaluation.dataset import EvalQuestion, GoldSource, normalize_for_match
from rag_assistant.generation import Answer, RAGPipeline, Turn
from rag_assistant.vectorstore.base import abstention_score


@dataclass
class AnswerRecord:
    """Pipeline output and rule-based scores for one question.

    Attributes:
        id: Question id.
        type: Question type.
        answerable: Whether the documents contain the answer.
        question: The question as asked.
        history: Earlier turns (question and the pipeline's own answer), multi-turn only.
        rewritten_question: Standalone question used for retrieval, if rewritten.
        answer: Final answer text.
        abstained: True if the system said it does not know.
        abstain_reason: "low_score", "llm" or None.
        top_score: Best retrieval score (layer-1 abstention signal).
        retrieved: "file p.N" of each chunk given to the LLM.
        contexts: Text of each chunk given to the LLM, numbered like the citations.
        cited: "file p.N" of each distinct cited chunk.
        invalid_citations: Marker numbers that point to no retrieved chunk.
        key_facts_found: Key facts that appear in the answer.
        key_facts_missing: Key facts that do not appear in the answer.
        cited_gold: At least one citation points to a gold page (answered questions only).
        citation_precision: Share of cited pages that are gold pages (answered questions only).
        truncated: Answer stopped at the token limit.
        timings: Seconds per stage.
        tokens: Prompt and completion tokens of the answer step.
        scores: Ranking score of each retrieved chunk (the reranker score when re-ranking is
            on), for comparing abstention signals offline.
    """

    id: str
    type: str
    answerable: bool
    question: str
    history: list[dict[str, str]]
    rewritten_question: str | None
    answer: str
    abstained: bool
    abstain_reason: str | None
    top_score: float
    retrieved: list[str]
    contexts: list[str]
    cited: list[str]
    invalid_citations: list[int]
    key_facts_found: list[str] = field(default_factory=list)
    key_facts_missing: list[str] = field(default_factory=list)
    cited_gold: bool | None = None
    citation_precision: float | None = None
    truncated: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    tokens: dict[str, int] = field(default_factory=dict)
    scores: list[float] = field(default_factory=list)

    @property
    def key_fact_recall(self) -> float | None:
        """Share of the key facts present in the answer (None if there are no key facts)."""
        total = len(self.key_facts_found) + len(self.key_facts_missing)
        return len(self.key_facts_found) / total if total else None

    @property
    def strict_correct(self) -> bool:
        """Answered, contains every key fact and cites at least one gold page."""
        return (
            self.answerable
            and not self.abstained
            and not self.key_facts_missing
            and bool(self.cited_gold)
        )

    def to_dict(self) -> dict[str, Any]:
        """All fields plus the derived scores, for the per-question results file."""
        return {
            **asdict(self),
            "key_fact_recall": self.key_fact_recall,
            "strict_correct": self.strict_correct,
        }


def _page_label(page: GoldSource) -> str:
    return f"{page.file} p.{page.page}"


def score_answer(question: EvalQuestion, answer: Answer, history: list[Turn]) -> AnswerRecord:
    """Turn a pipeline answer into a scored record.

    Args:
        question: The evaluation question.
        answer: The pipeline's answer to it.
        history: Turns that preceded the question (empty for single-turn questions).
    """
    cited_pages: list[GoldSource] = []
    for citation in sorted(answer.citations, key=lambda c: c.number):
        chunk = citation.result.chunk
        page = GoldSource(file=chunk.source, page=chunk.page)
        if page not in cited_pages:
            cited_pages.append(page)

    record = AnswerRecord(
        id=question.id,
        type=question.type,
        answerable=question.answerable,
        question=question.question,
        history=[{"question": t.question, "answer": t.answer} for t in history],
        rewritten_question=answer.rewritten_question,
        answer=answer.text,
        abstained=answer.abstained,
        abstain_reason=answer.abstain_reason,
        top_score=round(abstention_score(answer.retrieved), 4),
        retrieved=[f"{r.chunk.source} p.{r.chunk.page}" for r in answer.retrieved],
        contexts=[r.chunk.text for r in answer.retrieved],
        cited=[_page_label(p) for p in cited_pages],
        invalid_citations=list(answer.invalid_citations),
        truncated=bool(answer.llm and answer.llm.truncated),
        timings={k: round(v, 3) for k, v in answer.timings.items()},
        tokens=(
            {"prompt": answer.llm.prompt_tokens, "completion": answer.llm.completion_tokens}
            if answer.llm
            else {}
        ),
        scores=[round(r.score, 4) for r in answer.retrieved],
    )

    if question.answerable and not answer.abstained:
        normalized = normalize_for_match(answer.text)
        for fact in question.key_facts:
            found = normalize_for_match(fact) in normalized
            (record.key_facts_found if found else record.key_facts_missing).append(fact)
        gold = set(question.gold_sources)
        record.cited_gold = any(p in gold for p in cited_pages)
        record.citation_precision = (
            round(sum(p in gold for p in cited_pages) / len(cited_pages), 4) if cited_pages else 0.0
        )
    elif question.answerable:
        record.key_facts_missing = list(question.key_facts)
    return record


def run_answers(questions: Sequence[EvalQuestion], pipeline: RAGPipeline) -> list[AnswerRecord]:
    """Answer every question with the full pipeline and score the answers.

    For multi-turn questions the earlier questions are answered first, in order, and their
    answers form the history, as in a real conversation; only the last answer is scored.

    Args:
        questions: Evaluation questions.
        pipeline: The pipeline under test.

    Returns:
        One record per question, in input order.
    """
    records: list[AnswerRecord] = []
    for question in questions:
        history: list[Turn] = []
        for earlier in question.history:
            previous = pipeline.answer(earlier, list(history))
            history.append(Turn(earlier, previous.text))
        answer = pipeline.answer(question.question, list(history))
        records.append(score_answer(question, answer, history))
    return records


def _rate(values: Sequence[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _mean(values: Sequence[float]) -> float | None:
    return round(statistics.mean(values), 4) if values else None


def _percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (q in 0..100); simple and well defined for small samples."""
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)], 3)


def _answerable_block(records: Sequence[AnswerRecord]) -> dict[str, Any]:
    answered = [r for r in records if not r.abstained]
    return {
        "n": len(records),
        "strict_accuracy": _rate([r.strict_correct for r in records]),
        "key_fact_recall": _mean([r.key_fact_recall or 0.0 for r in records]),
        "false_abstention_rate": _rate([r.abstained for r in records]),
        "cited_gold_rate": _rate([bool(r.cited_gold) for r in answered]),
        "citation_precision": _mean([r.citation_precision or 0.0 for r in answered]),
        "no_citation_rate": _rate([not r.cited for r in answered]),
    }


def summarize_answers(records: Sequence[AnswerRecord]) -> dict[str, Any]:
    """Aggregate answer records into overall, per-type, abstention and latency metrics.

    Rates over answered questions ignore abstentions, so a system cannot improve its
    citation scores by refusing more often; abstentions are reported separately.
    """
    answerable = [r for r in records if r.answerable]
    unanswerable = [r for r in records if not r.answerable]
    answered = [r for r in records if not r.abstained]
    by_type: dict[str, list[AnswerRecord]] = {}
    for r in answerable:
        by_type.setdefault(r.type, []).append(r)

    totals = [r.timings["total"] for r in records if "total" in r.timings]
    generation = [r.timings["generation"] for r in records if "generation" in r.timings]
    rewrite = [r.timings["rewrite"] for r in records if "rewrite" in r.timings]
    return {
        "answerable": _answerable_block(answerable) if answerable else None,
        "by_type": {t: _answerable_block(rs) for t, rs in sorted(by_type.items())},
        "unanswerable": {
            "n": len(unanswerable),
            "correct_abstention_rate": _rate([r.abstained for r in unanswerable]),
            "abstained_by_layer": {
                "low_score": sum(r.abstain_reason == "low_score" for r in unanswerable),
                "llm": sum(r.abstain_reason == "llm" for r in unanswerable),
            },
            "answered": [r.id for r in unanswerable if not r.abstained],
        },
        "answers": {
            "invalid_citation_rate": _rate([bool(r.invalid_citations) for r in answered]),
            "truncated": [r.id for r in records if r.truncated],
        },
        "latency_s": {
            "total_mean": _mean(totals),
            "total_p50": _percentile(totals, 50),
            "total_p95": _percentile(totals, 95),
            "generation_mean": _mean(generation),
            "rewrite_mean": _mean(rewrite),
        },
        "failures": {
            "false_abstentions": [r.id for r in answerable if r.abstained],
            "missing_key_facts": [
                r.id for r in answerable if not r.abstained and r.key_facts_missing
            ],
            "no_gold_citation": [r.id for r in answerable if not r.abstained and not r.cited_gold],
        },
    }
