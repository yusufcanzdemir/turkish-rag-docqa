import json
from pathlib import Path

import pytest
from tests.test_answer_eval import ScriptedLLM, _answerable, _result, _unanswerable

from rag_assistant.evaluation import parse_eval_set
from rag_assistant.evaluation.replay import (
    ReplayError,
    index_chunks,
    load_source_records,
    replay_answers,
    results_from_record,
)
from rag_assistant.generation import RAGPipeline
from rag_assistant.generation.prompts import NO_ANSWER

CHUNKS = index_chunks([_result(26, 0).chunk, _result(38, 0).chunk, _result(5, 0).chunk])


def _record(qid: str, pages: list[int], top: float, **extra: object) -> dict:
    return {
        "id": qid,
        "question": extra.pop("question", "Ağırlık?"),
        "history": [],
        "rewritten_question": None,
        "abstain_reason": None,
        "top_score": top,
        "retrieved": [f"ales.pdf p.{p}" for p in pages],
        "contexts": [f"metin sayfa {p}" for p in pages],
        "scores": [0.99, 0.5][: len(pages)],
        "timings": {"retrieval": 0.25, "generation": 3.0, "total": 3.25},
        **extra,
    }


class _NoRetriever:
    def retrieve(self, query: str, k: int) -> list:
        raise AssertionError("replay must not retrieve")


def _pipeline(replies: list[str]) -> RAGPipeline:
    return RAGPipeline(_NoRetriever(), ScriptedLLM(replies), top_k=2, min_score=0.8)


def test_results_keep_chunks_scores_and_gate_score() -> None:
    results = results_from_record(_record("q1", [26, 38], top=0.86), CHUNKS)

    assert [r.chunk.page for r in results] == [26, 38]
    assert [r.score for r in results] == [0.99, 0.5]  # reranker scores
    assert results[0].gate_score == 0.86 and results[1].gate_score is None


def test_unknown_chunk_is_an_error() -> None:
    record = _record("q1", [26], top=0.9, contexts=["başka metin"])
    with pytest.raises(ReplayError, match="not found"):
        results_from_record(record, CHUNKS)


def test_replay_applies_layer_one_and_scores_answers() -> None:
    questions = parse_eval_set(
        {"questions": [_answerable("q1", "Ağırlık?"), _unanswerable("q2", "Hava?")]}
    )
    source = {
        "q1": _record("q1", [26, 38], top=0.86),
        "q2": _record("q2", [5], top=0.75, question="Hava?"),
    }
    llm_replies = ["Ağırlık 0,50'dir [1]."]  # q2 is refused by layer 1: one LLM call only

    q1, q2 = replay_answers(questions, source, CHUNKS, _pipeline(llm_replies))

    assert q1.strict_correct and q1.cited == ["ales.pdf p.26"]
    assert q1.timings["retrieval"] == 0.25 and q1.timings["total"] >= 0.25
    assert q2.abstained and q2.abstain_reason == "low_score" and q2.answer == NO_ANSWER


def test_replay_keeps_history_and_rewritten_question() -> None:
    questions = parse_eval_set(
        {
            "questions": [
                _answerable("q1", "Peki sözel?", type="multi_turn", history=["ALES ağırlıkları?"])
            ]
        }
    )
    record = _record(
        "q1",
        [26],
        top=0.9,
        question="Peki sözel?",
        history=[{"question": "ALES ağırlıkları?", "answer": "..."}],
        rewritten_question="ALES sözel ağırlığı ne?",
    )
    llm = ScriptedLLM(["0,50 [1]."])
    pipeline = RAGPipeline(_NoRetriever(), llm, top_k=2, min_score=0.8)
    seen: list = []
    original = llm.chat
    llm.chat = lambda messages: seen.append(messages) or original(messages)

    [result] = replay_answers(questions, {"q1": record}, CHUNKS, pipeline)

    assert "Soru: ALES sözel ağırlığı ne?" in seen[0][1]["content"]
    assert result.rewritten_question == "ALES sözel ağırlığı ne?"
    assert result.history == [{"question": "ALES ağırlıkları?", "answer": "..."}]


def test_source_run_with_layer_one_refusals_is_rejected(tmp_path: Path) -> None:
    record = _record("q1", [5], top=0.5, abstain_reason="low_score")
    (tmp_path / "per_question.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ReplayError, match="min_score: 0"):
        load_source_records(tmp_path)
