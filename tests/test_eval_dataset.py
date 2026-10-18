from pathlib import Path
from typing import Any

import pytest

from rag_assistant.evaluation import (
    EvalSetError,
    GoldSource,
    check_against_corpus,
    load_eval_set,
    parse_eval_set,
)
from rag_assistant.evaluation.dataset import normalize_for_match

ALES = "ales.pdf"
PAGE_TEXTS = {
    ALES: {
        26: "| ALES Eşit Ağırlık Puanı | 0,50 | 0,50 |",
        38: "| İş Bankası | ✓ | ✓ |\nfotoğraflı nüfus\ncüzdanı",
    }
}


def answerable(**overrides: Any) -> dict[str, Any]:
    question = {
        "id": "q001",
        "question": "ALES eşit ağırlıkta sözel testin ağırlığı?",
        "type": "table",
        "answerable": True,
        "reference_answer": "0,50",
        "key_facts": ["0,50"],
        "gold_sources": [{"file": ALES, "page": 26}],
    }
    question.update(overrides)
    return question


def unanswerable(**overrides: Any) -> dict[str, Any]:
    question = {
        "id": "q002",
        "question": "2025 ALES'e kaç aday başvurdu?",
        "type": "unanswerable",
        "answerable": False,
    }
    question.update(overrides)
    return question


def problems_of(*questions: dict[str, Any]) -> list[str]:
    with pytest.raises(EvalSetError) as error:
        parse_eval_set({"questions": list(questions)})
    return error.value.problems


def test_parses_valid_questions() -> None:
    questions = parse_eval_set({"questions": [answerable(), unanswerable()]})

    assert [q.id for q in questions] == ["q001", "q002"]
    assert questions[0].gold_sources == (GoldSource(file=ALES, page=26),)
    assert questions[0].key_facts == ("0,50",)
    assert questions[1].gold_sources == ()


def test_all_problems_are_reported_at_once() -> None:
    problems = problems_of(answerable(type="unknown"), answerable(id="q009", answerable="yes"))

    assert len(problems) == 2
    assert "unknown type" in problems[0]
    assert "true or false" in problems[1]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (answerable(question=None), "missing required field"),
        (answerable(source="x"), "unknown field"),
        (answerable(reference_answer=None), "need a 'reference_answer'"),
        (answerable(gold_sources=[]), "at least one gold source"),
        (answerable(key_facts=[]), "at least one key fact"),
        (answerable(key_facts=[0.5]), "quoted string"),
        (answerable(gold_sources=[{"file": ALES}]), "exactly 'file' and 'page'"),
        (answerable(gold_sources=[{"file": ALES, "page": "26"}]), "page number"),
        (answerable(gold_sources=[{"file": ALES, "page": 0}]), "start at 1"),
        (answerable(gold_sources=[{"file": ALES, "page": 26}] * 2), "duplicate gold source"),
        (answerable(type="unanswerable"), "requires answerable: false"),
        (unanswerable(type="factual"), "requires type 'unanswerable'"),
        (unanswerable(key_facts=["x"]), "must not have gold sources"),
        (answerable(type="multi_turn"), "needs a non-empty 'history'"),
        (answerable(history=["ALES'te hangi puan türleri var?"]), "only allowed for type"),
        (answerable(origin="llm"), "unknown origin"),
        (answerable(tags="multi_hop"), "'tags' must be a list"),
    ],
)
def test_structural_rules(question: dict[str, Any], expected: str) -> None:
    problems = problems_of(question)

    assert any(expected in p for p in problems), problems


def test_duplicate_ids_are_rejected() -> None:
    problems = problems_of(answerable(), answerable())

    assert problems == ["q001: duplicate id"]


@pytest.mark.parametrize("data", [None, [], {"questions": "q001"}, {"questions": []}])
def test_rejects_malformed_files(data: Any) -> None:
    with pytest.raises(EvalSetError):
        parse_eval_set(data)


def test_normalize_for_match_uses_turkish_case_and_collapses_whitespace() -> None:
    assert normalize_for_match("  İş\n Bankası  ") == "iş bankası"
    assert normalize_for_match("KIMLIK") == "kımlık"


def test_corpus_check_accepts_matching_key_facts() -> None:
    questions = parse_eval_set(
        {
            "questions": [
                answerable(),
                # Different case and a line break in the document must still match.
                answerable(
                    id="q003",
                    type="list",
                    key_facts=["iş bankası", "Fotoğraflı nüfus cüzdanı"],
                    gold_sources=[{"file": ALES, "page": 38}],
                ),
                unanswerable(),
            ]
        }
    )

    report = check_against_corpus(questions, PAGE_TEXTS)

    assert report.errors == []
    assert report.warnings == []


def test_corpus_check_reports_unknown_file_page_and_missing_fact() -> None:
    questions = parse_eval_set(
        {
            "questions": [
                answerable(id="q001", gold_sources=[{"file": "other.pdf", "page": 1}]),
                answerable(id="q002", gold_sources=[{"file": ALES, "page": 99}]),
                answerable(id="q003", key_facts=["0,75"]),
            ]
        }
    )

    errors = check_against_corpus(questions, PAGE_TEXTS).errors

    assert len(errors) == 3
    assert "unknown or unprocessed file 'other.pdf'" in errors[0]
    assert "has no page 99" in errors[1]
    assert "key fact '0,75' not found" in errors[2]


def test_corpus_check_warns_about_gold_page_without_key_facts() -> None:
    question = answerable(gold_sources=[{"file": ALES, "page": 26}, {"file": ALES, "page": 38}])

    report = check_against_corpus(parse_eval_set({"questions": [question]}), PAGE_TEXTS)

    assert report.errors == []
    assert report.warnings == [f"q001: gold page {ALES} p.38 contains none of the key facts"]

    multi_hop = {**question, "tags": ["multi_hop"]}
    report = check_against_corpus(parse_eval_set({"questions": [multi_hop]}), PAGE_TEXTS)
    assert report.warnings == []  # the first page only leads to the answer


def test_example_set_in_repo_is_structurally_valid() -> None:
    path = Path(__file__).parents[1] / "data" / "eval" / "questions.yaml"

    assert load_eval_set(path)


def test_origin_defaults_to_human_and_tags_are_kept() -> None:
    questions = parse_eval_set(
        {"questions": [answerable(), unanswerable(origin="drafted", tags=["near_miss"])]}
    )

    assert questions[0].origin == "human" and questions[0].tags == ()
    assert questions[1].origin == "drafted" and questions[1].tags == ("near_miss",)
