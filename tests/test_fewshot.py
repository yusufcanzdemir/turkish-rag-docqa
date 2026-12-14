import pytest
from tests.test_generation import _result

from rag_assistant.generation import LLMS
from rag_assistant.generation.fewshot import (
    EXEMPLARS,
    FEWSHOT_HEADER,
    build_fewshot_prompt,
    cut_at_stop,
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


def test_examples_teach_citations_and_the_exact_abstention() -> None:
    answers = [e.answer for e in EXEMPLARS]
    assert NO_ANSWER in answers
    assert all("[" in a for a in answers if a != NO_ANSWER)
    # Single paragraphs: "\n\n" is a stop string.
    assert all("\n" not in a for a in answers)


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
