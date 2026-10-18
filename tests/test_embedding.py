"""Unit tests for the embedder wrapper, using a fake model (no download, no GPU)."""

import numpy as np
import pytest

from rag_assistant.embedding import sentence_transformer
from rag_assistant.embedding.sentence_transformer import SentenceTransformerEmbedder


class FakeModel:
    """Records the texts it is asked to encode."""

    max_seq_length = 512

    def __init__(self, *args: object, **kwargs: object) -> None:
        self.seen: list[str] = []
        self.kwargs = kwargs

    def get_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.seen.extend(texts)
        return np.ones((len(texts), 4), dtype=np.float32) / 2


@pytest.fixture(autouse=True)
def fake_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sentence_transformer, "SentenceTransformer", FakeModel)


def _e5() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        "intfloat/multilingual-e5-large",
        query_prefix="query: ",
        passage_prefix="passage: ",
        device="cpu",
    )


def test_prefixes_are_added_to_queries_and_passages() -> None:
    embedder = _e5()
    embedder.embed_queries(["ALES ücreti nedir?"])
    embedder.embed_passages(["Sınav ücreti 1000 TL'dir."])
    assert embedder.model.seen == [
        "query: ALES ücreti nedir?",
        "passage: Sınav ücreti 1000 TL'dir.",
    ]


def test_output_shape_and_dimension() -> None:
    embedder = _e5()
    vectors = embedder.embed_passages(["a", "b", "c"])
    assert vectors.shape == (3, embedder.dimension) == (3, 4)


def test_e5_without_prefixes_is_rejected() -> None:
    with pytest.raises(ValueError, match="prefixes"):
        SentenceTransformerEmbedder("intfloat/multilingual-e5-large", device="cpu")


def test_models_without_prefix_requirement_are_allowed() -> None:
    embedder = SentenceTransformerEmbedder("BAAI/bge-m3", device="cpu")
    embedder.embed_queries(["soru"])
    assert embedder.model.seen == ["soru"]


@pytest.mark.parametrize(
    "model_name",
    [
        "intfloat/multilingual-e5-large-instruct",
        "ytu-ce-cosmos/turkish-e5-large",
        "Qwen/Qwen3-Embedding-0.6B",
    ],
)
def test_instruct_models_need_an_instruct_query_prefix(model_name: str) -> None:
    with pytest.raises(ValueError, match="Instruct"):
        SentenceTransformerEmbedder(model_name, query_prefix="query: ", device="cpu")


def test_instruct_model_without_passage_prefix_is_accepted() -> None:
    embedder = SentenceTransformerEmbedder(
        "ytu-ce-cosmos/turkish-e5-large",
        query_prefix="Instruct: Given a Turkish search query, retrieve passages\nQuery: ",
        device="cpu",
    )
    embedder.embed_queries(["ALES ücreti nedir?"])
    embedder.embed_passages(["Sınav ücreti 1000 TL'dir."])

    assert embedder.model.seen[0].endswith("\nQuery: ALES ücreti nedir?")
    assert embedder.model.seen[1] == "Sınav ücreti 1000 TL'dir."


def test_models_without_card_prefixes_need_none() -> None:
    SentenceTransformerEmbedder("BAAI/bge-m3", device="cpu")


def test_cached_model_is_loaded_without_the_hub() -> None:
    assert _e5().model.kwargs["local_files_only"] is True


def test_missing_model_is_downloaded(monkeypatch: pytest.MonkeyPatch) -> None:
    class NotCached(FakeModel):
        def __init__(self, *args: object, **kwargs: object) -> None:
            if kwargs.get("local_files_only"):
                raise OSError("not in cache")
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(sentence_transformer, "SentenceTransformer", NotCached)
    assert "local_files_only" not in _e5().model.kwargs
