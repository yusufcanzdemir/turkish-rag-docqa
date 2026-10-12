import json

import httpx
import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation.answer import RAGPipeline, is_no_answer
from rag_assistant.generation.citations import cited_numbers, resolve_citations
from rag_assistant.generation.ollama_client import LLMResponse, OllamaClient
from rag_assistant.generation.prompts import NO_ANSWER, build_messages, format_context
from rag_assistant.vectorstore.base import SearchResult


def _result(page: int, score: float, section: str | None = "3.9") -> SearchResult:
    chunk = Chunk(
        chunk_id=f"ales-p{page:03d}-c00",
        source="ales.pdf",
        title="2026 ALES Kılavuzu",
        year=2026,
        page=page,
        section=section,
        section_title="DEĞERLENDİRME" if section else None,
        text=f"metin sayfa {page}",
    )
    return SearchResult(chunk=chunk, score=score)


class FakeRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        return self.results[:k]


class FakeLLM:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.calls.append(messages)
        return LLMResponse(text=self.text, prompt_tokens=10, completion_tokens=5, total_seconds=0.1)


# --- citations -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ağırlık 0,25'tir [1].", [1]),
        ("A [2][3]. B [2].", [2, 3]),
        ("Liste [1, 3].", [1, 3]),
        ("Kaynak yok.", []),
    ],
)
def test_cited_numbers(text: str, expected: list[int]) -> None:
    assert cited_numbers(text) == expected


def test_resolve_citations_flags_unknown_numbers() -> None:
    results = [_result(26, 0.9), _result(27, 0.8)]
    valid, invalid = resolve_citations("A [2]. B [7]. C [1].", results)
    assert [(c.number, c.result.chunk.page) for c in valid] == [(2, 27), (1, 26)]
    assert invalid == [7]


# --- prompts -------------------------------------------------------------------------------


def test_context_is_numbered_with_source_labels() -> None:
    context = format_context([_result(26, 0.9), _result(38, 0.8, section=None)])
    assert context.startswith("[1] Kaynak: 2026 ALES Kılavuzu, sayfa 26, bölüm 3.9 DEĞERLENDİRME\n")
    assert "\n\n[2] Kaynak: 2026 ALES Kılavuzu, sayfa 38\nmetin sayfa 38" in context


def test_messages_contain_rules_context_and_question() -> None:
    system, user = build_messages("Soru?", [_result(26, 0.9)])
    assert system["role"] == "system" and NO_ANSWER in system["content"]
    assert user["content"].endswith("Soru: Soru?")


# --- RAGPipeline ---------------------------------------------------------------------------


def test_answer_with_citations() -> None:
    llm = FakeLLM("Sözel testin ağırlığı 0,50'dir [1].")
    pipeline = RAGPipeline(FakeRetriever([_result(26, 0.9), _result(4, 0.8)]), llm, top_k=2)

    answer = pipeline.answer("ALES eşit ağırlık?")

    assert not answer.abstained
    assert [c.result.chunk.page for c in answer.citations] == [26]
    assert set(answer.timings) == {"retrieval", "generation", "total"}


def test_low_score_abstains_without_calling_the_llm() -> None:
    llm = FakeLLM("should not be used")
    pipeline = RAGPipeline(FakeRetriever([_result(2, 0.80)]), llm, min_score=0.85)

    answer = pipeline.answer("Kozan başvuru merkezi?")

    assert (answer.abstained, answer.abstain_reason, answer.text) == (True, "low_score", NO_ANSWER)
    assert llm.calls == []


def test_llm_abstention_is_detected_even_with_extra_words() -> None:
    llm = FakeLLM("Üzgünüm, bu bilgi dokümanlarda yer almıyor")
    answer = RAGPipeline(FakeRetriever([_result(2, 0.9)]), llm).answer("?")
    assert (answer.abstained, answer.abstain_reason, answer.text) == (True, "llm", NO_ANSWER)


# --- OllamaClient --------------------------------------------------------------------------


def test_ollama_client_sends_deterministic_options_and_parses_response() -> None:
    sent: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": "Cevap [1]."},
                "prompt_eval_count": 900,
                "eval_count": 40,
                "total_duration": 2_500_000_000,
                "done_reason": "length",
            },
        )

    client = OllamaClient("qwen3.5:4b", transport=httpx.MockTransport(handler))
    response = client.chat([{"role": "user", "content": "Soru"}])

    assert sent["think"] is False and sent["stream"] is False and sent["keep_alive"] == "30m"
    assert sent["options"] == {"temperature": 0.0, "seed": 42, "num_ctx": 8192, "num_predict": 512}
    assert response == LLMResponse("Cevap [1].", 900, 40, 2.5, truncated=True)


def test_ollama_client_reports_server_errors() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(404, text="model not found"))
    client = OllamaClient("missing", transport=transport)
    with pytest.raises(RuntimeError, match="404"):
        client.chat([])


@pytest.mark.parametrize(
    "text",
    [
        NO_ANSWER,
        "Verilen dokümanlarda 2024 YDS sonuçlarının açıklanma tarihi yer almamaktadır. [1][2]",
        "Dokümanlarda geçen yılın ALES puan ortalaması yer almamaktadır. [3] Kılavuzda ...",
        "Verilen bağlamda KPSS 2026 başvuru tarihleri yer almamaktadır.",
    ],
)
def test_paraphrased_abstentions_are_detected(text: str) -> None:
    # Real outputs of qwen3.5:4b in the Phase 4 abstention experiment.
    assert is_no_answer(text)


@pytest.mark.parametrize(
    "text",
    [
        "ALES eşit ağırlık puanında sözel testin ağırlığı 0,50'dir [1].",
        "YKS banka listesi şöyledir [3]. ALES için ayrıca ücret belirtilmemiştir [1].",
    ],
)
def test_real_answers_are_not_abstentions(text: str) -> None:
    assert not is_no_answer(text)
