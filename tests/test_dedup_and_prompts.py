"""Unit tests for result deduplication and the selectable system prompts."""

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation import RAGPipeline
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.generation.prompts import NO_ANSWER, SYSTEM_PROMPT, SYSTEM_PROMPTS
from rag_assistant.retrieval import DedupRetriever
from rag_assistant.vectorstore.base import SearchResult


def _result(cid: str, text: str, score: float) -> SearchResult:
    return SearchResult(Chunk(cid, "doc.pdf", "Doc", 2026, 1, None, None, text), score)


class FixedRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results
        self.depths: list[int] = []

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        self.depths.append(k)
        return self.results[:k]


def test_dedup_keeps_the_best_ranked_copy_and_fills_k() -> None:
    base = FixedRetriever(
        [
            _result("a", "Tablo 3C açıklaması", 0.9),
            _result("b", "Tablo 3C açıklaması", 0.8),
            _result("c", "Fizyoterapi | TYT", 0.7),
            _result("d", "Tablo 3C açıklaması", 0.6),
            _result("e", "Diyaliz | TYT", 0.5),
        ]
    )

    results = DedupRetriever(base).retrieve("soru", k=3)

    assert [r.chunk.chunk_id for r in results] == ["a", "c", "e"]
    assert base.depths == [6]  # twice k, so k distinct chunks usually remain


def test_strict_prompt_differs_only_in_rule_4() -> None:
    default, strict = SYSTEM_PROMPTS["default"].splitlines(), SYSTEM_PROMPTS["strict"].splitlines()

    assert SYSTEM_PROMPTS["default"] == SYSTEM_PROMPT
    changed = [i for i, (a, b) in enumerate(zip(default, strict, strict=True)) if a != b]
    assert len(changed) == 1 and strict[changed[0]].startswith("4. ")
    assert NO_ANSWER in strict[changed[0]]


class RecordingLLM:
    def __init__(self) -> None:
        self.messages: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.messages.append(messages)
        return LLMResponse("Cevap [1].", 10, 5, 0.1)


def test_pipeline_sends_the_configured_system_prompt() -> None:
    llm = RecordingLLM()
    retriever = FixedRetriever([_result("a", "metin", 0.9)])

    RAGPipeline(retriever, llm, system_prompt=SYSTEM_PROMPTS["strict"]).answer("soru")

    assert llm.messages[0][0] == {"role": "system", "content": SYSTEM_PROMPTS["strict"]}
