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
