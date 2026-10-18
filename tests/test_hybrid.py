import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation import RAGPipeline
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.generation.prompts import NO_ANSWER
from rag_assistant.retrieval import HybridRetriever
from rag_assistant.vectorstore.base import SearchResult, abstention_score


def _chunk(cid: str) -> Chunk:
    return Chunk(cid, "doc.pdf", "Doc", 2026, 1, None, None, f"metin {cid}")


class FixedRetriever:
    """Returns the given chunk ids in order with the given scores."""

    def __init__(self, ranked: list[tuple[str, float]]) -> None:
        self.ranked = ranked
        self.depths: list[int] = []

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        self.depths.append(k)
        return [SearchResult(_chunk(cid), score) for cid, score in self.ranked[:k]]


DENSE = FixedRetriever([("a", 0.86), ("b", 0.85), ("c", 0.84)])
SPARSE = FixedRetriever([("c", 25.0), ("d", 20.0), ("a", 5.0)])


def test_rrf_sums_reciprocal_ranks() -> None:
    hybrid = HybridRetriever(DENSE, SPARSE, candidates=3, rrf_k=60)

    results = hybrid.retrieve("soru", k=4)

    rrf = {r.chunk.chunk_id: r.score for r in results}
    assert rrf["a"] == pytest.approx(1 / 61 + 1 / 63)  # dense 1st, sparse 3rd
    assert rrf["c"] == pytest.approx(1 / 63 + 1 / 61)  # dense 3rd, sparse 1st
    assert rrf["b"] == pytest.approx(1 / 62)  # dense only
    assert rrf["d"] == pytest.approx(1 / 62)  # sparse only
    # Found by both lists beats found by one; equal scores keep the dense-first order.
    assert [r.chunk.chunk_id for r in results] == ["a", "c", "b", "d"]


def test_hybrid_takes_candidates_from_each_list() -> None:
    dense, sparse = FixedRetriever(DENSE.ranked), FixedRetriever(SPARSE.ranked)

    HybridRetriever(dense, sparse, candidates=20).retrieve("soru", k=5)

    assert dense.depths == [20] and sparse.depths == [20]


def test_gate_score_is_the_best_dense_cosine() -> None:
    results = HybridRetriever(DENSE, SPARSE, candidates=3).retrieve("soru", k=2)

    assert {r.gate_score for r in results} == {0.86}
    assert abstention_score(results) == 0.86


def test_abstention_score_falls_back_to_score() -> None:
    assert abstention_score([SearchResult(_chunk("a"), 0.83)]) == 0.83
    assert abstention_score([]) == 0.0


class OneReplyLLM:
    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.calls += 1
        return LLMResponse("Cevap [1].", 10, 5, 0.1)


@pytest.mark.parametrize(("dense_top", "abstains"), [(0.79, True), (0.86, False)])
def test_pipeline_threshold_uses_dense_score_not_rrf(dense_top: float, abstains: bool) -> None:
    # RRF scores (~0.03) are far below 0.80; only the dense cosine may decide.
    dense = FixedRetriever([("a", dense_top)])
    llm = OneReplyLLM()
    pipeline = RAGPipeline(HybridRetriever(dense, SPARSE, candidates=3), llm, min_score=0.80)

    answer = pipeline.answer("soru")

    assert answer.abstained is abstains
    assert (answer.text == NO_ANSWER) is abstains
    assert llm.calls == (0 if abstains else 1)
