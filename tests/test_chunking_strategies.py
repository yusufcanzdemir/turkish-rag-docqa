"""Unit tests for structure-aware and semantic chunking (fake embedder, no model download)."""

import numpy as np
import pytest

from rag_assistant.chunking import build_chunker
from rag_assistant.chunking.fixed_size import FixedSizeChunker
from rag_assistant.chunking.semantic import SemanticChunker, split_sentences
from rag_assistant.chunking.structure import StructureChunker
from rag_assistant.chunking.units import Unit, find_units, split_table
from rag_assistant.ingestion.base import PageText


def _page(text: str, page: int = 1) -> PageText:
    return PageText(source="doc.pdf", title="Doc", year=2026, page=page, text=text)


def _texts(text: str, units: list[Unit]) -> list[str]:
    return [text[u.start : u.end] for u in units]


# --- units -------------------------------------------------------------------------------


def test_find_units_paragraphs_list_items_and_tables() -> None:
    text = (
        "Giriş paragrafı\nikinci satır.\n\n"
        "1.1. Birinci madde\ndevamı.\n"
        "a) alt madde\n"
        "| İL | ADRES |\n| --- | --- |\n| ADANA | Kozan |\n"
        "Tablodan sonra metin."
    )

    units = find_units(text)

    assert _texts(text, units) == [
        "Giriş paragrafı\nikinci satır.",
        "1.1. Birinci madde\ndevamı.",
        "a) alt madde",
        "| İL | ADRES |\n| --- | --- |\n| ADANA | Kozan |",
        "Tablodan sonra metin.",
    ]
    assert [u.kind for u in units] == ["text", "text", "text", "table", "text"]


def test_split_table_repeats_header_rows() -> None:
    rows = [f"| ADANA | Adres {i:02d} uzun bir sokak adı |" for i in range(10)]
    text = "\n".join(["| İL | ADRES |", "| --- | --- |", *rows])

    pieces = split_table(text, Unit(0, len(text), "table"), max_chars=150)

    assert len(pieces) > 1
    assert all(p.text.startswith("| İL | ADRES |\n| --- | --- |\n| ADANA") for p in pieces)
    assert all(len(p.text) <= 150 for p in pieces)
    body_rows = [line for p in pieces for line in p.text.split("\n")[2:]]
    assert body_rows == rows  # every row exactly once, in order


# --- structure-aware ---------------------------------------------------------------------

TOC_PAGE = (
    "İÇİNDEKİLER\n1. GENEL BİLGİLER ........ 2\n2. BAŞVURU ........ 3\n2.1. ÜCRET ........ 3\n"
)
BODY = (
    "1. GENEL BİLGİLER\n\n"
    + "Sınav yılda bir kez yapılır ve adaylar bu kılavuza uymak zorundadır. " * 4
    + "\n\n2. BAŞVURU\n\n2.1. ÜCRET\n\n"
    + "Başvuru ücreti 1.000 TL olup başvuru süresi içinde yatırılmalıdır. " * 4
)


def test_structure_chunks_do_not_cross_sections() -> None:
    chunker = StructureChunker(max_chars=1000, min_chars=100)

    chunks = chunker.chunk([_page(TOC_PAGE, 1), _page(BODY, 2)])

    body = [c for c in chunks if c.page == 2]
    assert [c.section for c in body] == ["1", "2.1"]
    assert "ücret" not in body[0].text.lower()
    # "2. BAŞVURU" alone is shorter than min_chars and is joined with section 2.1.
    assert body[1].text.startswith("2. BAŞVURU\n\n2.1. ÜCRET")


def test_structure_packs_units_up_to_max_chars() -> None:
    paragraphs = [f"{i}. madde " + "metin " * 20 for i in range(1, 7)]
    text = "\n\n".join(paragraphs)

    chunks = StructureChunker(max_chars=300, min_chars=50).chunk([_page(text)])

    assert all(len(c.text) <= 300 for c in chunks)
    # No paragraph is cut: every chunk starts with a list number.
    assert all(c.text[0].isdigit() for c in chunks)
    assert sum(c.text.count("madde") for c in chunks) == 6


def test_prepend_section_adds_heading_from_outside_the_chunk() -> None:
    next_page = "Ücret iade edilmez ve başka bir sınava aktarılamaz. " * 4
    pages = [_page(TOC_PAGE, 1), _page(BODY, 2), _page(next_page, 3)]

    chunks = StructureChunker(min_chars=100, prepend_section=True).chunk(pages)

    page3 = [c for c in chunks if c.page == 3]
    assert page3[0].text.startswith("2.1 ÜCRET\nÜcret iade edilmez")  # section from page 2
    first = [c for c in chunks if c.page == 2][0]
    assert first.text.startswith("1. GENEL BİLGİLER")  # contains its heading: nothing added
    fixed = FixedSizeChunker(chunk_size=150, overlap=0, prepend_section=True).chunk(pages)
    assert fixed[-1].text.startswith("2.1 ÜCRET\n")


def test_invalid_structure_options() -> None:
    with pytest.raises(ValueError):
        StructureChunker(max_chars=100, min_chars=100)


# --- semantic ----------------------------------------------------------------------------


def test_split_sentences_keeps_numbers_abbreviations_and_initials() -> None:
    text = (
        "1.10. Ücret 2.000 TL'dir. T.C. Kimlik Kartı vb. belgeler geçerlidir. "
        "Adaylar (bkz. Ek 2) başvurur! Sınav 10.15'te başlar."
    )

    sentences = _texts(text, split_sentences(text, Unit(0, len(text), "text")))

    assert sentences == [
        "1.10. Ücret 2.000 TL'dir.",
        "T.C. Kimlik Kartı vb. belgeler geçerlidir.",
        "Adaylar (bkz. Ek 2) başvurur!",
        "Sınav 10.15'te başlar.",
    ]


class TopicEmbedder:
    """Embeds a text as one of two orthogonal topic vectors (ücret vs. kimlik)."""

    def __init__(self) -> None:
        self.calls = 0

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return np.array([[1.0, 0.0] if "ücret" in t.lower() else [0.0, 1.0] for t in texts])


def test_semantic_cuts_where_the_topic_changes() -> None:
    fee = "Başvuru ücreti yatırılmalıdır. " * 3
    id_card = "Kimlik kartı sınava getirilmelidir. " * 3
    embedder = TopicEmbedder()
    # Distances are 0 or 1 here (2 of 8 are 1): the 90th percentile would be 1.0 itself and no
    # distance lies above it; real embeddings give continuous distances.
    chunker = SemanticChunker(
        max_chars=1000, min_chars=50, breakpoint_percentile=70, embedder=embedder
    )

    chunks = chunker.chunk([_page(fee + id_card + fee)])

    assert [("ücret" in c.text.lower(), "kimlik" in c.text.lower()) for c in chunks] == [
        (True, False),
        (False, True),
        (True, False),
    ]
    assert embedder.calls == 1  # one batch per document


def test_semantic_respects_min_and_max_chars() -> None:
    text = "Başvuru ücreti yatırılmalıdır. Kimlik kartı getirilmelidir. " * 20
    chunker = SemanticChunker(max_chars=200, min_chars=150, embedder=TopicEmbedder())

    chunks = chunker.chunk([_page(text)])

    lengths = [len(c.text) for c in chunks]
    assert max(lengths) <= 200
    assert all(n >= 150 for n in lengths[:-1])  # every topic change is a breakpoint here


def test_semantic_needs_embedding_options() -> None:
    with pytest.raises(ValueError, match="embedding"):
        build_chunker("semantic")


def test_short_page_tail_joins_previous_chunk() -> None:
    body = "Sınav kuralları açıklanmıştır ve adaylar bunlara uymalıdır. " * 5
    text = f"{body}\n\n4. DİĞER BİLGİLER"

    pieces = StructureChunker(max_chars=1000, min_chars=200)._split_page(_page(text), [])
    assert len(pieces) == 1 and pieces[0].text.endswith("4. DİĞER BİLGİLER")

    long_body = "uzun metin " * 90  # 990 characters: body + tail exceed max_chars
    pieces = StructureChunker(max_chars=1000, min_chars=200)._split_page(
        _page(f"{long_body}\n\n4. DİĞER BİLGİLER"), []
    )
    assert [p.text for p in pieces][-1] == "4. DİĞER BİLGİLER"


def test_prepend_section_skips_chunks_starting_with_their_heading() -> None:
    chunks = StructureChunker(min_chars=100, prepend_section=True).chunk(
        [_page(TOC_PAGE, 1), _page(BODY, 2)]
    )

    second = [c for c in chunks if c.page == 2][1]
    assert second.text.startswith("2. BAŞVURU\n\n2.1. ÜCRET")  # heading not repeated


def test_prepend_title_comes_before_section_heading() -> None:
    next_page = "Ücret iade edilmez ve başka bir sınava aktarılamaz. " * 4
    pages = [_page(TOC_PAGE, 1), _page(BODY, 2), _page(next_page, 3)]

    chunks = StructureChunker(min_chars=100, prepend_section=True, prepend_title=True).chunk(pages)

    assert [c for c in chunks if c.page == 3][0].text.startswith("Doc\n2.1 ÜCRET\nÜcret iade")
    plain = FixedSizeChunker(prepend_title=True).chunk(pages)
    assert all(c.text.startswith("Doc\n") for c in plain)
