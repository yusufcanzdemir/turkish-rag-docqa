import pytest
from tests.test_generation import _result

from rag_assistant.generation import LLMS
from rag_assistant.generation.fewshot import (
    EXEMPLAR_SETS,
    EXEMPLARS,
    FEWSHOT_HEADER,
    build_fewshot_prompt,
    cut_at_stop,
    trim_repetition,
)
from rag_assistant.generation.prompts import NO_ANSWER, build_messages
from rag_assistant.generation.transformers_client import TransformersFewShotClient


def test_prompt_wraps_the_user_message_after_the_examples() -> None:
    messages = build_messages("Ağırlık kaç?", [_result(26, 0.9)])
    prompt = build_fewshot_prompt(messages[1]["content"])

    assert prompt.startswith(FEWSHOT_HEADER)
    assert prompt.endswith(f"{messages[1]['content']}\nCevap:")
    assert prompt.count("Bağlam:\n\n") == len(EXEMPLARS) + 1
    assert messages[0]["content"] not in prompt  # the system prompt is not used


@pytest.mark.parametrize("name", sorted(EXEMPLAR_SETS))
def test_examples_teach_citations_and_the_exact_abstention(name: str) -> None:
    answers = [e.answer for e in EXEMPLAR_SETS[name]]
    assert NO_ANSWER in answers
    assert all("[" in a for a in answers if a != NO_ANSWER)
    # Single paragraphs: "\n\n" is a stop string.
    assert all("\n" not in a for a in answers)


def test_v1_is_the_default_and_v2_ends_with_a_cited_answer() -> None:
    assert EXEMPLARS == EXEMPLAR_SETS["v1"]  # keeps the first run reproducible
    v2 = EXEMPLAR_SETS["v2"]
    assert EXEMPLARS == v2[:3]
    assert v2[-1].answer != NO_ANSWER
    assert sum(e.answer != NO_ANSWER for e in v2) == 4


def test_non_answer_requests_are_rejected() -> None:
    with pytest.raises(ValueError, match="answer requests"):
        build_fewshot_prompt("Sohbet geçmişi:\n(yok)\n\nSon soru: Ne?\n\nTek başına soru:")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (" Ağırlık 0,50'dir [1].\n\nNot: başka bir şey", ("Ağırlık 0,50'dir [1].", True)),
        ("\n\nAğırlık 0,50'dir [1].\nSoru: Yeni soru?", ("Ağırlık 0,50'dir [1].", True)),
        (" Ağırlık 0,50'dir [1].", ("Ağırlık 0,50'dir [1].", False)),
        ("", ("", False)),
    ],
)
def test_cut_at_stop_ignores_leading_whitespace(raw: str, expected: tuple[str, bool]) -> None:
    assert cut_at_stop(raw) == expected


def test_backend_is_registered() -> None:
    assert LLMS["transformers_fewshot"] is TransformersFewShotClient


def test_repetition_loop_is_cut_after_the_first_copy() -> None:
    loop = "Kimlik Kartı’nın aslı, Türkiye Cumhuriyeti Kimlik Kartı’nın aslı, "
    text = "Gerekli belge: " + loop * 6

    trimmed, looped = trim_repetition(text, window=80)

    assert looped
    assert trimmed.startswith("Gerekli belge: ")
    assert len(trimmed) < len("Gerekli belge: ") + 3 * len(loop)


@pytest.mark.parametrize("window", [0, 80])
def test_normal_answers_are_not_trimmed(window: int) -> None:
    title = "2026 Yükseköğretim Kurumları Sınavı (YKS) Kılavuzu"
    text = f"{title}'na göre başvuru 6 Şubat'ta başlar [1]. Ücret {title}'nda 1.000 TL'dir [2]."
    assert trim_repetition(text, window) == (text, False)
