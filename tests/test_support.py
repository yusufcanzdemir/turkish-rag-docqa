"""Source-support indicator (D-036): bands of the top reranker score."""

import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation.answer import RAGPipeline, SupportThresholds, support_level
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.generation.prompts import NO_ANSWER
from rag_assistant.pipeline import PipelineConfig, build_rag_from_config
from rag_assistant.vectorstore.base import SearchResult

BANDS = SupportThresholds(high=0.80, low=0.15)


def _results(score: float) -> list[SearchResult]:
    chunk = Chunk("a-p001-c00", "a.pdf", "A", 2026, 1, None, None, "metin")
    return [SearchResult(chunk=chunk, score=score, gate_score=0.9)]


class FixedRetriever:
    def __init__(self, score: float) -> None:
        self.score = score

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        return _results(self.score)


class FixedLLM:
    def __init__(self, text: str) -> None:
        self.text = text

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        return LLMResponse(self.text, 10, 5, 0.1)


@pytest.mark.parametrize(
    ("score", "level"),
    [
        (0.99, "high"),
        (0.80, "high"),
        (0.79, "medium"),
        (0.15, "medium"),
        (0.149, "low"),
        (0, "low"),
    ],
)
def test_support_level_bands(score: float, level: str) -> None:
    assert support_level(score, BANDS) == level


def test_thresholds_in_wrong_order_are_rejected() -> None:
    with pytest.raises(ValueError):
        SupportThresholds(high=0.1, low=0.5)


def test_answer_carries_the_support_level_of_the_top_result() -> None:
    pipeline = RAGPipeline(FixedRetriever(0.5), FixedLLM("Cevap [1]."), support=BANDS)
    assert pipeline.answer("soru?").support == "medium"


def test_no_support_level_when_abstaining_or_disabled() -> None:
    refused = RAGPipeline(FixedRetriever(0.99), FixedLLM(NO_ANSWER), support=BANDS)
    assert refused.answer("soru?").support is None
    gated = RAGPipeline(FixedRetriever(0.99), FixedLLM("x"), min_score=0.95, support=BANDS)
    assert gated.answer("soru?").abstain_reason == "low_score"
    assert gated.answer("soru?").support is None
    disabled = RAGPipeline(FixedRetriever(0.99), FixedLLM("Cevap [1]."))
    assert disabled.answer("soru?").support is None


@pytest.mark.parametrize("name", ["final_struct_rerank", "meb_biology"])
def test_ui_configs_set_support_bands(name: str) -> None:
    config = PipelineConfig(f"configs/{name}.yaml")
    pipeline = build_rag_from_config(config, retriever=FixedRetriever(0.9))
    assert pipeline.support == BANDS


def test_support_bands_are_ignored_without_reranker(tmp_path) -> None:
    text = open("configs/final_struct_rerank.yaml", encoding="utf-8").read()
    path = tmp_path / "norerank.yaml"
    path.write_text(text.replace("reranking:\n  enabled: true", "reranking:\n  enabled: false"))
    pipeline = build_rag_from_config(PipelineConfig(path), retriever=FixedRetriever(0.9))
    assert pipeline.support is None
