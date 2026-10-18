from pathlib import Path

import pytest

from rag_assistant.evaluation import parse_eval_set
from rag_assistant.evaluation.review import (
    build_review_items,
    cohen_kappa,
    compare_with_judge,
    dump_review,
    human_metrics,
    load_review,
)

QUESTIONS = {
    q.id: q
    for q in parse_eval_set(
        {
            "questions": [
                {
                    "id": "q1",
                    "question": "Ağırlık?",
                    "type": "table",
                    "answerable": True,
                    "reference_answer": "0,50",
                    "key_facts": ["0,50"],
                    "gold_sources": [{"file": "a.pdf", "page": 1}],
                },
                {"id": "q2", "question": "KPSS?", "type": "unanswerable", "answerable": False},
                {"id": "q3", "question": "Hava?", "type": "unanswerable", "answerable": False},
            ]
        }
    )
}
RECORDS = [
    {
        "id": "q1",
        "answerable": True,
        "abstained": False,
        "question": "Ağırlık?",
        "rewritten_question": None,
        "history": [],
        "answer": "Ağırlık 0,50'dir [1]. Sınav 5 saat sürer [2].",
        "contexts": ["ağırlık 0,50", "çok\nsatırlı metin"],
        "strict_correct": True,
    },
    {
        "id": "q2",
        "answerable": False,
        "abstained": False,
        "question": "KPSS?",
        "rewritten_question": None,
        "history": [],
        "answer": "KPSS Temmuz'da [1].",
        "contexts": ["ALES ücreti"],
        "strict_correct": False,
    },
    {"id": "q3", "answerable": False, "abstained": True, "question": "Hava?", "answer": "-"},
]


def test_review_items_are_blind_and_skip_abstentions() -> None:
    items = build_review_items(RECORDS, QUESTIONS)

    assert [item["id"] for item in items] == ["q1", "q2"]
    assert [s["text"] for s in items[0]["sentences"]] == [
        "Ağırlık 0,50'dir [1].",
        "Sınav 5 saat sürer [2].",
    ]
    assert items[0]["contexts"] == {"[1]": "ağırlık 0,50", "[2]": "çok\nsatırlı metin"}
    assert "not answerable" in items[1]["reference_answer"]
    keys = set(items[0])
    assert not keys & {"strict_correct", "key_facts", "abstained"}


def test_dump_and_load_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "review.yaml"
    dump_review(build_review_items(RECORDS, QUESTIONS), path)

    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Blind human review")
    assert "label:\n" in text  # empty fields are written blank, not "null"
    assert "|-\n" in text or "|\n" in text  # multi-line contexts as readable blocks

    items, problems = load_review(path)
    assert problems == []
    assert items[0]["sentences"][0]["label"] is None


def test_load_review_reports_invalid_labels(tmp_path: Path) -> None:
    path = tmp_path / "review.yaml"
    items = build_review_items(RECORDS, QUESTIONS)
    items[0]["sentences"][0]["label"] = "suported"
    items[0]["correctness"] = "maybe"
    dump_review(items, path)

    _, problems = load_review(path)

    assert problems == ["q1 S1: unknown label 'suported'", "q1: unknown correctness 'maybe'"]


def test_cohen_kappa() -> None:
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    # Chance-level agreement: both raters say "a" half the time, independently.
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0
    # A rater who always says "a" gets 80% raw agreement on a skewed set, but kappa 0.
    assert cohen_kappa(["a"] * 4 + ["b"], ["a"] * 5) == 0.0
    assert cohen_kappa(["a", "a"], ["a", "a"]) is None
    with pytest.raises(ValueError):
        cohen_kappa(["a"], [])


def _labelled() -> list[dict]:
    items = build_review_items(RECORDS, QUESTIONS)
    items[0]["sentences"][0]["label"] = "supported"
    items[0]["sentences"][1]["label"] = "unsupported"
    items[0]["correctness"] = "partial"
    items[1]["sentences"][0]["label"] = "unsupported"  # q2 left without correctness
    return items


JUDGED = [
    {
        "id": "q1",
        "correctness": "partial",
        "sentences": [
            {"text": "Ağırlık 0,50'dir [1].", "label": "supported"},
            {"text": "Sınav 5 saat sürer [2].", "label": "contradicted"},
        ],
    },
    {
        "id": "q2",
        "correctness": "incorrect",
        "sentences": [{"text": "KPSS Temmuz'da [1].", "label": "supported"}],
    },
]


def test_compare_with_judge() -> None:
    result = compare_with_judge(_labelled(), JUDGED)

    assert result["sentence_label"]["n"] == 3
    assert result["sentence_label"]["agreement"] == pytest.approx(1 / 3, abs=1e-4)
    # As hallucinated-or-not, the q1 disagreement disappears: unsupported ~ contradicted.
    assert result["sentence_hallucinated"]["agreement"] == pytest.approx(2 / 3, abs=1e-4)
    assert result["correctness"] == {"n": 1, "agreement": 1.0, "kappa": None}
    assert result["confusion_human_to_judge"]["unsupported -> contradicted"] == 1


def test_compare_with_judge_rejects_different_sentences() -> None:
    judged = [dict(JUDGED[0], sentences=[{"text": "başka", "label": "supported"}])]

    with pytest.raises(ValueError, match="sentences differ"):
        compare_with_judge(_labelled(), judged)


def test_human_metrics() -> None:
    metrics = human_metrics(_labelled(), RECORDS)

    assert metrics["sentences_labelled"] == 3
    assert metrics["hallucination_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert metrics["correctness"] == {"partial": 1}
    # Rule said strictly correct, human said partial.
    assert metrics["rule_based_agreement"] == 0.0
    assert metrics["rule_based_disagreements"] == ["q1"]
