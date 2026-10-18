import json
from typing import Any

import pytest

from rag_assistant.evaluation import parse_eval_set
from rag_assistant.evaluation.judge import (
    judge_answer,
    judge_schema,
    parse_judgment,
    split_sentences,
    summarize_judgments,
)
from rag_assistant.generation.ollama_client import LLMResponse


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "TYT 20 Haziran 2026'da yapılır [1]. Sınav 10.15'te başlar [1].",
            ["TYT 20 Haziran 2026'da yapılır [1].", "Sınav 10.15'te başlar [1]."],
        ),
        # Marker after the period stays with its sentence.
        (
            "Ücret 1.200 TL'dir. [2] Geç başvuruda %50 artar.",
            ["Ücret 1.200 TL'dir. [2]", "Geç başvuruda %50 artar."],
        ),
        # Abbreviations are not sentence ends.
        (
            "Fotoğraflı T.C. Kimlik Kartı gerekir. "
            "Adres: Çanaklı Mah. Şehit Şefik Uçak Sok. No. 4.",
            [
                "Fotoğraflı T.C. Kimlik Kartı gerekir.",
                "Adres: Çanaklı Mah. Şehit Şefik Uçak Sok. No. 4.",
            ],
        ),
        # Lower-case continuation is not a new sentence.
        ("Bkz. kılavuz. sonra devam.", ["Bkz. kılavuz. sonra devam."]),
        # Bullets become separate sentences without their markers; empty lines are dropped.
        (
            "Şartlar:\n\n*   Lise mezunu olmak [1].\n- Başvuru yapmak [2].\n1. Ücret ödemek.",
            [
                "Şartlar:",
                "Lise mezunu olmak [1].",
                "Başvuru yapmak [2].",
                "Ücret ödemek.",
            ],
        ),
    ],
)
def test_split_sentences(text: str, expected: list[str]) -> None:
    assert split_sentences(text) == expected


SENTENCES = ["Ağırlık 0,50'dir [1].", "Sınav 5 saat sürer [2].", "Ayrıntılar kılavuzdadır."]


def _judge_json(**overrides: Any) -> str:
    data = {
        "sentences": [  # one verdict per sentence, in order
            {"label": "supported", "sources": [1]},
            {"label": "unsupported", "sources": []},
            {"label": "no_claim", "sources": [9]},  # out-of-range source is dropped
        ],
        "correctness": "partial",
    }
    data.update(overrides)
    return json.dumps(data)


def test_parse_judgment_aligns_labels_and_citations() -> None:
    judgments, correctness, error = parse_judgment(_judge_json(), SENTENCES, n_contexts=2)

    assert [j.label for j in judgments] == ["supported", "unsupported", "no_claim"]
    assert [j.cited for j in judgments] == [[1], [2], []]
    assert judgments[2].sources == []
    assert correctness == "partial"
    assert error is None


def test_parse_judgment_reports_missing_verdicts_and_bad_values() -> None:
    text = _judge_json(
        sentences=[{"label": "supported", "sources": [1]}, {"label": "x", "sources": []}],
        correctness="maybe",
    )

    judgments, correctness, error = parse_judgment(text, SENTENCES, n_contexts=2)

    assert [j.label for j in judgments] == ["supported", "missing", "missing"]
    assert correctness is None
    assert "2 verdict(s) for 3 sentence(s)" in error
    assert "S2: bad label 'x'" in error


def test_parse_judgment_handles_invalid_json() -> None:
    judgments, correctness, error = parse_judgment("{oops", SENTENCES, n_contexts=2)

    assert error == "invalid JSON"
    assert correctness is None
    assert {j.label for j in judgments} == {"missing"}


class FakeJudge:
    def __init__(self, text: str, prompt_tokens: int = 1000) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.formats: list[Any] = []
        self.messages: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], format: Any = None) -> LLMResponse:
        self.formats.append(format)
        self.messages.append(messages)
        return LLMResponse(self.text, self.prompt_tokens, 50, 0.1)


QUESTION = parse_eval_set(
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
            }
        ]
    }
)[0]
RECORD = {
    "id": "q1",
    "type": "table",
    "answerable": True,
    "question": "Ağırlık?",
    "rewritten_question": None,
    "answer": " ".join(SENTENCES),
    "contexts": ["ağırlık 0,50", "sınav 150 dakika"],
}


def test_judge_answer_sends_schema_reference_and_numbered_inputs() -> None:
    judge = FakeJudge(_judge_json())

    result = judge_answer(RECORD, QUESTION, judge, num_ctx=4096, num_predict=768)

    assert judge.formats == [judge_schema(3)]
    assert judge.formats[0]["properties"]["sentences"]["maxItems"] == 3
    user = judge.messages[0][1]["content"]
    assert "REFERANS CEVAP: 0,50" in user
    assert "[2] sınav 150 dakika" in user
    assert "S2: Sınav 5 saat sürer [2]." in user
    assert result.correctness == "partial"
    assert result.near_context_limit is False


def test_judge_answer_flags_prompts_near_the_context_limit() -> None:
    result = judge_answer(
        RECORD,
        QUESTION,
        FakeJudge(_judge_json(), prompt_tokens=3500),
        num_ctx=4096,
        num_predict=768,
    )

    assert result.near_context_limit is True


def test_summarize_judgments() -> None:
    judged = [judge_answer(RECORD, QUESTION, FakeJudge(_judge_json()), 4096, 768)]

    summary = summarize_judgments(judged, n_answerable=2)

    # Claims: sentence 1 (supported, cites the supporting source) and 2 (unsupported).
    assert summary["hallucination_rate"] == 0.5
    assert summary["answers_with_hallucination"] == 1.0
    assert summary["citation_faithfulness"] == 0.5
    assert summary["cited_but_unsupported"] == 1
    assert summary["correctness"] == {"correct": 0, "partial": 1, "incorrect": 0}
    assert summary["semantic_accuracy_all"] == 0.0
