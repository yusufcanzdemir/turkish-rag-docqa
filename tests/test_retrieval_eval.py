import json
from pathlib import Path

import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.evaluation import GoldSource, parse_eval_set
from rag_assistant.evaluation.metrics import (
    first_hit_rank,
    hit_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_assistant.evaluation.results import create_run_dir, save_run
from rag_assistant.evaluation.retrieval_eval import evaluate_retrieval, summarize_retrieval
from rag_assistant.vectorstore.base import SearchResult

A1, A2, B1 = GoldSource("a.pdf", 1), GoldSource("a.pdf", 2), GoldSource("b.pdf", 1)


def test_first_hit_rank_is_one_based() -> None:
    assert first_hit_rank([A1, B1, A2], {B1}) == 2
    assert first_hit_rank([A1, B1], {A2}) is None


def test_first_hit_rank_uses_any_gold_page() -> None:
    assert first_hit_rank([A1, B1, A2], {A2, B1}) == 2


@pytest.mark.parametrize(("rank", "k", "expected"), [(1, 1, 1.0), (3, 3, 1.0), (4, 3, 0.0)])
def test_hit_at_k(rank: int, k: int, expected: float) -> None:
    assert hit_at_k(rank, k) == expected


def test_hit_at_k_without_hit() -> None:
    assert hit_at_k(None, 10) == 0.0


def test_recall_counts_distinct_gold_pages() -> None:
    # Two chunks from the same gold page count once.
    assert recall_at_k([A1, A1, B1], {A1, A2}, k=3) == 0.5
    assert recall_at_k([A1, A2, B1], {A1, A2}, k=1) == 0.5
    assert recall_at_k([A1, A2, B1], {A1, A2}, k=2) == 1.0


def test_recall_without_gold_is_an_error() -> None:
    with pytest.raises(ValueError):
        recall_at_k([A1], set(), k=1)


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(None) == 0.0


class FakeRetriever:
    """Returns fixed pages per query, with decreasing scores."""

    def __init__(self, pages: dict[str, list[GoldSource]]) -> None:
        self.pages = pages

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        results = []
        for i, page in enumerate(self.pages[query][:k]):
            chunk = Chunk(
                chunk_id=f"{page.file}-{page.page}-{i}",
                source=page.file,
                title="T",
                year=2026,
                page=page.page,
                section=None,
                section_title=None,
                text="x",
            )
            results.append(SearchResult(chunk=chunk, score=0.9 - 0.01 * i))
        return results


QUESTIONS = parse_eval_set(
    {
        "questions": [
            {
                "id": "q1",
                "question": "found second",
                "type": "factual",
                "answerable": True,
                "reference_answer": "x",
                "key_facts": ["x"],
                "gold_sources": [{"file": "a.pdf", "page": 2}],
            },
            {
                "id": "q2",
                "question": "not found",
                "type": "table",
                "answerable": True,
                "reference_answer": "x",
                "key_facts": ["x"],
                "gold_sources": [{"file": "b.pdf", "page": 1}],
                "tags": ["big_guide"],
            },
            {"id": "q3", "question": "off topic", "type": "unanswerable", "answerable": False},
        ]
    }
)
RETRIEVER = FakeRetriever(
    {"found second": [A1, A2, B1], "not found": [A1, A2, A1], "off topic": [A1, A2, B1]}
)


def test_evaluate_retrieval_scores_only_answerable_questions() -> None:
    records = evaluate_retrieval(QUESTIONS, RETRIEVER, ks=(1, 3))

    assert [r.rank for r in records] == [2, None, None]
    assert records[0].hit == {1: 0.0, 3: 1.0}
    assert records[0].retrieved == ["a.pdf p.1", "a.pdf p.2", "b.pdf p.1"]
    assert records[2].hit == {}
    assert records[2].top_score == pytest.approx(0.9)


def test_summarize_retrieval() -> None:
    summary = summarize_retrieval(evaluate_retrieval(QUESTIONS, RETRIEVER, ks=(1, 3)), ks=(1, 3))

    assert summary["overall"]["n"] == 2
    assert summary["overall"]["hit@3"] == 0.5
    assert summary["overall"]["mrr@3"] == 0.25  # (1/2 + 0) / 2
    assert summary["by_type"]["table"]["hit@3"] == 0.0
    assert summary["top_score"]["unanswerable"]["max"] == pytest.approx(0.9)
    assert summary["misses"] == ["q2"]
    assert summary["by_tag"] == {}


def test_summarize_retrieval_slices_by_tag() -> None:
    records = evaluate_retrieval(QUESTIONS, RETRIEVER, ks=(1, 3))
    summary = summarize_retrieval(records, ks=(1, 3), slice_tags=["big_guide", "absent"])

    assert records[1].tags == ["big_guide"]
    big = summary["by_tag"]["big_guide"]
    assert big["with"]["n"] == 1 and big["with"]["hit@3"] == 0.0
    assert big["without"]["n"] == 1 and big["without"]["hit@3"] == 1.0
    # Unanswerable q3 is never counted; a tag no question has gives an empty side.
    assert summary["by_tag"]["absent"]["with"] is None
    assert summary["by_tag"]["absent"]["without"]["n"] == 2


def test_save_run_writes_all_files(tmp_path: Path) -> None:
    config = tmp_path / "baseline.yaml"
    config.write_text("retrieval: {top_k: 5}\n", encoding="utf-8")
    records = evaluate_retrieval(QUESTIONS, RETRIEVER, ks=(1, 3))

    run_dir = create_run_dir(tmp_path / "results", "baseline_retrieval")
    save_run(run_dir, config, {"overall": {}}, records, {"ks": [1, 3]})

    assert run_dir.name.endswith("_baseline_retrieval")
    assert (run_dir / "config.yaml").read_text(encoding="utf-8") == config.read_text("utf-8")
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["run"] == {"ks": [1, 3]}
    assert "python" in info["environment"]
    lines = (run_dir / "per_question.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["id"] == "q1"


def test_save_run_records_the_eval_set_hash(tmp_path: Path) -> None:
    config = tmp_path / "c.yaml"
    config.write_text("retrieval: {}\n", encoding="utf-8")
    eval_set = tmp_path / "questions.yaml"
    eval_set.write_text("version: 1\nquestions: []\n", encoding="utf-8")
    run_dir = create_run_dir(tmp_path / "results", "x_retrieval")

    save_run(run_dir, config, {}, [], {"eval_set": str(eval_set)})

    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert len(info["run"]["eval_set_sha1"]) == 12
