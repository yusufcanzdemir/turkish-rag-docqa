"""Streamed answers: Ollama client stream, pipeline events, LLM override (no server, no models)."""

import json
from collections.abc import Iterator

import httpx
import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation.answer import AnswerEvent, RAGPipeline
from rag_assistant.generation.ollama_client import (
    LLMResponse,
    LLMUnavailableError,
    OllamaClient,
    installed_models,
)
from rag_assistant.generation.prompts import NO_ANSWER, Turn
from rag_assistant.vectorstore.base import SearchResult


def _result(score: float = 0.9) -> SearchResult:
    chunk = Chunk("ales-p026-c00", "ales.pdf", "2026 ALES Kılavuzu", 2026, 26, "3.9", None, "metin")
    return SearchResult(chunk=chunk, score=score)


class Retriever:
    def __init__(self, score: float = 0.9) -> None:
        self.score = score
        self.queries: list[str] = []

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        self.queries.append(query)
        return [_result(self.score)]


class StreamingLLM:
    """Answers with ``text`` in two pieces; records calls and whether the stream was closed."""

    def __init__(self, text: str, model: str = "fake:1b") -> None:
        self.text = text
        self.model = model
        self.chat_calls = 0
        self.stream_calls = 0
        self.closed = False

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.chat_calls += 1
        return LLMResponse(self.text, 10, 5, 0.1)

    def chat_stream(self, messages: list[dict[str, str]]) -> Iterator[str | LLMResponse]:
        self.stream_calls += 1
        try:
            half = len(self.text) // 2
            yield self.text[:half]
            yield self.text[half:]
            yield LLMResponse(self.text, 10, 5, 0.1)
        finally:
            self.closed = True


def _kinds(events: list[AnswerEvent]) -> list[str]:
    return [e.kind for e in events]


# --- pipeline events -----------------------------------------------------------------------


def test_events_stream_the_answer_and_end_with_the_same_result_as_answer() -> None:
    text = "Sözel testin ağırlığı 0,50'dir [1]."
    pipeline = RAGPipeline(Retriever(), StreamingLLM(text))

    events = list(pipeline.answer_events("ALES sözel ağırlık?"))

    assert _kinds(events) == ["stage", "stage", "token", "token", "done"]
    assert [e.text for e in events[:2]] == ["retrieval", "generation"]
    assert "".join(e.text for e in events if e.kind == "token") == text
    done = events[-1].answer
    plain = RAGPipeline(Retriever(), StreamingLLM(text)).answer("ALES sözel ağırlık?")
    assert (done.text, done.abstained, [c.number for c in done.citations]) == (
        plain.text,
        plain.abstained,
        [c.number for c in plain.citations],
    )
    assert done.model == "fake:1b"


def test_answer_does_not_stream() -> None:
    llm = StreamingLLM("Cevap [1].")
    RAGPipeline(Retriever(), llm).answer("Soru?")
    assert (llm.chat_calls, llm.stream_calls) == (1, 0)


def test_layer_one_abstention_streams_no_tokens() -> None:
    llm = StreamingLLM("Cevap [1].")
    events = list(RAGPipeline(Retriever(score=0.5), llm, min_score=0.8).answer_events("Soru?"))
    assert _kinds(events) == ["stage", "done"]
    assert events[-1].answer.abstain_reason == "low_score"
    assert events[-1].answer.model is None
    assert llm.stream_calls == 0


def test_streamed_refusal_is_reported_as_abstention() -> None:
    events = list(RAGPipeline(Retriever(), StreamingLLM(NO_ANSWER)).answer_events("Soru?"))
    assert events[-1].answer.abstained and events[-1].answer.abstain_reason == "llm"


def test_rewrite_is_announced_and_reported() -> None:
    class Rewriter(StreamingLLM):
        def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
            return LLMResponse("YKS geç başvuru günleri ne zaman?", 5, 5, 0.1)

    retriever = Retriever()
    pipeline = RAGPipeline(retriever, Rewriter("Cevap [1]."))
    events = list(pipeline.answer_events("Peki geç başvuru?", [Turn("YKS ücreti?", "700 TL [1].")]))

    assert _kinds(events)[:4] == ["stage", "rewritten", "stage", "stage"]
    assert events[0].text == "rewrite"
    assert events[1].text == retriever.queries[0] == "YKS geç başvuru günleri ne zaman?"


def test_llm_override_writes_the_answer_but_not_the_rewrite() -> None:
    class Rewriter(StreamingLLM):
        def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
            self.chat_calls += 1
            return LLMResponse("YKS geç başvuru günleri ne zaman?", 5, 5, 0.1)

    own, other = Rewriter("pipeline cevabı [1]."), StreamingLLM("diğer model [1].", "other:4b")
    pipeline = RAGPipeline(Retriever(), own)

    answer = pipeline.answer("Peki geç başvuru?", [Turn("YKS?", "Evet [1].")], llm=other)

    assert own.chat_calls == 1  # the rewrite only
    assert other.chat_calls == 1
    assert (answer.text, answer.model) == ("diğer model [1].", "other:4b")


def test_closing_the_events_stops_the_llm_stream() -> None:
    llm = StreamingLLM("Uzun bir cevap [1].")
    events = RAGPipeline(Retriever(), llm).answer_events("Soru?")
    for event in events:
        if event.kind == "token":
            break
    events.close()
    assert llm.closed


def test_llm_without_chat_stream_sends_the_answer_as_one_token() -> None:
    class PlainLLM:
        def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
            return LLMResponse("Cevap [1].", 10, 5, 0.1)

    events = list(RAGPipeline(Retriever(), PlainLLM()).answer_events("Soru?"))
    assert [e.text for e in events if e.kind == "token"] == ["Cevap [1]."]
    assert events[-1].answer.model is None


# --- Ollama client ---------------------------------------------------------------------------


def _ndjson(*objects: dict) -> bytes:
    return "".join(json.dumps(o) + "\n" for o in objects).encode()


def test_ollama_chat_stream_yields_pieces_then_the_response() -> None:
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent.update(json.loads(request.content))
        body = _ndjson(
            {"message": {"content": "Cevap "}, "done": False},
            {"message": {"content": "[1]."}, "done": False},
            {
                "message": {"content": ""},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 900,
                "eval_count": 40,
                "total_duration": 2_500_000_000,
            },
        )
        return httpx.Response(200, content=body)

    client = OllamaClient("qwen3.5:4b", transport=httpx.MockTransport(handler))
    items = list(client.chat_stream([{"role": "user", "content": "Soru"}]))

    assert sent["stream"] is True and sent["think"] is False
    assert sent["options"]["seed"] == 42  # same settings as chat()
    assert items == ["Cevap ", "[1].", LLMResponse("Cevap [1].", 900, 40, 2.5)]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404, text="model not found"),
        httpx.Response(200, content=_ndjson({"error": "out of memory"})),
        httpx.Response(200, content=_ndjson({"message": {"content": "yarım"}, "done": False})),
    ],
)
def test_ollama_chat_stream_errors(response: httpx.Response) -> None:
    client = OllamaClient("qwen3.5:4b", transport=httpx.MockTransport(lambda r: response))
    with pytest.raises(LLMUnavailableError):
        list(client.chat_stream([]))


def test_installed_models_unreachable_server() -> None:
    with pytest.raises(LLMUnavailableError):
        installed_models("http://127.0.0.1:9", timeout=0.5)
