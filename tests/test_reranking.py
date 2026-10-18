"""Unit tests for re-ranking, using fake retrievers and models (no download, no GPU)."""

import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.generation import RAGPipeline
from rag_assistant.generation.ollama_client import LLMResponse
from rag_assistant.reranking import RerankingRetriever, build_reranker, cross_encoder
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


class TableReranker:
    """Scores passages from a fixed table (missing passages score 0)."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.seen: list[list[str]] = []

    def score(self, query: str, passages: list[str]) -> list[float]:
        self.seen.append(passages)
        return [self.scores.get(p, 0.0) for p in passages]


BASE = [("a", 0.86), ("b", 0.85), ("c", 0.84), ("d", 0.83)]


def test_results_are_reordered_by_reranker_score() -> None:
    reranker = TableReranker({"metin c": 0.9, "metin a": 0.5, "metin d": 0.7})

    results = RerankingRetriever(FixedRetriever(BASE), reranker).retrieve("soru", k=3)

    assert [r.chunk.chunk_id for r in results] == ["c", "d", "a"]
    assert [r.score for r in results] == [0.9, 0.7, 0.5]


def test_reranker_sees_candidates_not_only_top_k() -> None:
    base = FixedRetriever(BASE)
    reranker = TableReranker({})

    RerankingRetriever(base, reranker, candidates=20).retrieve("soru", k=2)

    assert base.depths == [20]
    assert reranker.seen == [["metin a", "metin b", "metin c", "metin d"]]


def test_equal_reranker_scores_keep_base_order() -> None:
    results = RerankingRetriever(FixedRetriever(BASE), TableReranker({})).retrieve("soru", k=4)

    assert [r.chunk.chunk_id for r in results] == ["a", "b", "c", "d"]


def test_gate_score_is_kept_from_base_retriever() -> None:
    # Dense: the gate is the best cosine of the candidates, even if that chunk drops out.
    dense = RerankingRetriever(FixedRetriever(BASE), TableReranker({"metin d": 0.99}))
    assert abstention_score(dense.retrieve("soru", k=1)) == 0.86

    # Hybrid: the gate is the best dense cosine carried by the hybrid results, not the RRF score.
    hybrid = HybridRetriever(FixedRetriever(BASE), FixedRetriever([("x", 20.0)]), candidates=5)
    results = RerankingRetriever(hybrid, TableReranker({"metin x": 0.99})).retrieve("soru", k=2)
    assert results[0].chunk.chunk_id == "x"
    assert {r.gate_score for r in results} == {0.86}


def test_empty_base_results() -> None:
    reranker = TableReranker({})

    assert RerankingRetriever(FixedRetriever([]), reranker).retrieve("soru", k=5) == []
    assert reranker.seen == []


def test_invalid_candidates_rejected() -> None:
    with pytest.raises(ValueError, match="candidates"):
        RerankingRetriever(FixedRetriever(BASE), TableReranker({}), candidates=0)


class OneReplyLLM:
    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        return LLMResponse("Cevap [1].", 10, 5, 0.1)


@pytest.mark.parametrize(("dense_top", "abstains"), [(0.79, True), (0.86, False)])
def test_pipeline_threshold_ignores_reranker_score(dense_top: float, abstains: bool) -> None:
    # A confident reranker must not open the gate when the dense cosine is below the threshold.
    retriever = RerankingRetriever(
        FixedRetriever([("a", dense_top)]), TableReranker({"metin a": 0.99})
    )
    answer = RAGPipeline(retriever, OneReplyLLM(), min_score=0.80).answer("soru")

    assert answer.abstained is abstains


class FakeCrossEncoder:
    """Records constructor options and returns one fixed score per pair."""

    def __init__(self, model_name: str, **kwargs: object) -> None:
        self.model_name = model_name
        self.kwargs = kwargs
        self.predict_kwargs: dict[str, object] = {}

    def predict(self, pairs: list[tuple[str, str]], **kwargs: object) -> list[float]:
        self.pairs = pairs
        self.predict_kwargs = kwargs
        return [0.25] * len(pairs)


@pytest.fixture
def fake_cross_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cross_encoder, "CrossEncoder", FakeCrossEncoder)


@pytest.mark.usefixtures("fake_cross_encoder")
def test_cross_encoder_scores_query_passage_pairs_with_sigmoid() -> None:
    reranker = build_reranker("cross_encoder", model_name="m", revision="abc123", device="cpu")

    assert reranker.score("soru", ["p1", "p2"]) == [0.25, 0.25]
    assert reranker.model.pairs == [("soru", "p1"), ("soru", "p2")]
    assert type(reranker.model.predict_kwargs["activation_fn"]).__name__ == "Sigmoid"
    assert reranker.model.kwargs["revision"] == "abc123"
    assert reranker.score("soru", []) == []


@pytest.mark.usefixtures("fake_cross_encoder")
def test_fp16_is_ignored_on_cpu() -> None:
    reranker = build_reranker("cross_encoder", model_name="m", device="cpu", fp16=True)

    assert reranker.fp16 is False
    assert reranker.model.kwargs["model_kwargs"] == {}


def test_unknown_reranker_backend() -> None:
    with pytest.raises(ValueError, match="Unknown reranker"):
        build_reranker("nope", model_name="m")
