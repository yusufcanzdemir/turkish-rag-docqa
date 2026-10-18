import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest

from rag_assistant.chunking.base import Chunk
from rag_assistant.pipeline import PipelineConfig, build_retriever_from_config
from rag_assistant.retrieval import BM25Retriever, TurkishTokenizer

# --- tokenizer -----------------------------------------------------------------------------


def test_tokenizer_lowercases_turkish_and_keeps_numbers_whole() -> None:
    tokenize = TurkishTokenizer(stemmer="none", stopwords=False)

    assert tokenize("ALES ücreti 1.200 TL, saat 10.15'te; ağırlık 0,50.") == [
        "ales",
        "ücreti",
        "1.200",
        "tl",
        "saat",
        "10.15",
        "ağırlık",
        "0,50",
    ]
    assert tokenize("ISPARTA İSTANBUL") == ["ısparta", "istanbul"]


@pytest.mark.parametrize("text", ["Kozan'daki", "Kozan’daki", "KOZAN'DAKİ", "Kozan"])
def test_tokenizer_drops_suffix_after_apostrophe(text: str) -> None:
    assert TurkishTokenizer(stemmer="none")(text) == ["kozan"]


def test_tokenizer_removes_stopwords_and_stems() -> None:
    question = "Sınav ücretini hangi bankalara yatırabilirim?"

    assert TurkishTokenizer(stemmer="none")(question) == [
        "sınav",
        "ücretini",
        "bankalara",
        "yatırabilirim",
    ]
    assert TurkishTokenizer(stemmer="prefix")(question) == ["sınav", "ücret", "banka", "yatır"]
    assert TurkishTokenizer(stemmer="snowball")(question)[:3] == ["sınav", "ücret", "banka"]


def test_tokenizer_rejects_unknown_stemmer() -> None:
    with pytest.raises(ValueError, match="Unknown stemmer"):
        TurkishTokenizer(stemmer="porter")


# --- BM25 ----------------------------------------------------------------------------------


def _chunk(i: int, text: str, title: str = "Doc") -> Chunk:
    return Chunk(f"c{i}", "doc.pdf", title, 2026, i + 1, None, None, text)


CHUNKS = [_chunk(0, "kozan merkez"), _chunk(1, "merkez merkez adana"), _chunk(2, "ankara")]


@pytest.fixture
def bm25() -> BM25Retriever:
    return BM25Retriever(CHUNKS, TurkishTokenizer(stemmer="none", stopwords=False), k1=1.5, b=0.75)


def test_bm25_matches_the_formula_by_hand(bm25: BM25Retriever) -> None:
    # N = 3 chunks, lengths 2, 3, 1 -> avgdl = 2.
    # "kozan": df = 1 -> idf = ln(1 + 2.5 / 1.5). Chunk 0 has average length, so its
    # length factor is 1 and tf = 1 gives exactly idf.
    [hit] = bm25.retrieve("Kozan", k=5)
    assert hit.chunk.chunk_id == "c0"
    assert hit.score == pytest.approx(math.log(1 + 2.5 / 1.5))

    # "merkez": df = 2 -> idf = ln(1.6). Chunk 1: tf = 2, length 3.
    idf = math.log(1.6)
    norm = 1.5 * (1 - 0.75 + 0.75 * 3 / 2)
    scores = bm25.scores("merkez")
    assert scores[1] == pytest.approx(idf * 2 * 2.5 / (2 + norm))
    assert scores[0] == pytest.approx(idf)


def test_bm25_ranks_and_ignores_unknown_terms(bm25: BM25Retriever) -> None:
    results = bm25.retrieve("merkez bilinmeyen", k=5)

    # Repeating the term ranks chunk 1 first, but saturation keeps the gap small (not 2x).
    assert [r.chunk.chunk_id for r in results] == ["c1", "c0"]
    assert results[0].score / results[1].score < 1.3
    assert bm25.retrieve("bilinmeyen", k=5) == []


def test_bm25_can_index_titles() -> None:
    chunks = [_chunk(0, "ücret 1.200 TL", title="ALES Kılavuzu"), _chunk(1, "ücret 700 TL")]
    tokenizer = TurkishTokenizer(stemmer="none", stopwords=False)

    assert BM25Retriever(chunks, tokenizer).retrieve("ALES", k=5) == []
    with_title = BM25Retriever(chunks, tokenizer, index_title=True).retrieve("ALES", k=5)
    assert [r.chunk.chunk_id for r in with_title] == ["c0"]


def test_bm25_needs_chunks() -> None:
    with pytest.raises(ValueError):
        BM25Retriever([], TurkishTokenizer())


def test_pipeline_builds_bm25_from_config(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    (processed / "pages").mkdir(parents=True)
    (processed / "pages" / "doc.jsonl").write_text("{}\n", encoding="utf-8")
    config_path = tmp_path / "bm25_test.yaml"
    config_path.write_text(
        f"paths: {{processed_dir: '{processed.as_posix()}'}}\n"
        "chunking: {strategy: fixed_size, chunk_size: 1000, overlap: 200}\n"
        "retrieval:\n  strategy: bm25\n  top_k: 5\n  min_score: 0.0\n"
        "  bm25: {stemmer: prefix, prefix_length: 5, stopwords: true, k1: 1.2, b: 0.75}\n",
        encoding="utf-8",
    )
    chunks_path = PipelineConfig(config_path).chunks_path
    chunks_path.parent.mkdir(parents=True)
    with chunks_path.open("w", encoding="utf-8") as f:
        for chunk in CHUNKS:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")

    retriever = build_retriever_from_config(PipelineConfig(config_path))

    assert isinstance(retriever, BM25Retriever)
    assert retriever.k1 == 1.2
    assert retriever.retrieve("Kozan'daki merkez", k=1)[0].chunk.chunk_id == "c0"
