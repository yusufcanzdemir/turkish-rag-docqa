import pytest

from rag_assistant.chunking.fixed_size import FixedSizeChunker, split_text, word_ratio
from rag_assistant.chunking.sections import find_headings, parse_toc
from rag_assistant.ingestion.base import PageText

WORDS = " ".join(f"kelime{i}" for i in range(200))  # ~1600 chars, no paragraph breaks


def _pieces(text: str, size: int, overlap: int) -> list[str]:
    return [text[s:e] for s, e in split_text(text, size, overlap)]


def _page(page: int, text: str) -> PageText:
    return PageText(source="doc.pdf", title="Doc", year=2026, page=page, text=text)


# --- split_text ----------------------------------------------------------------------------


def test_spans_respect_max_size_and_cover_the_text() -> None:
    spans = split_text(WORDS, 300, 50)
    assert all(e - s <= 300 for s, e in spans)
    assert spans[0][0] == 0
    assert spans[-1][1] == len(WORDS)


def test_words_are_never_cut() -> None:
    words = set(WORDS.split())
    for piece in _pieces(WORDS, 300, 50):
        assert set(piece.split()) <= words


def test_consecutive_chunks_overlap() -> None:
    pieces = _pieces(WORDS, 300, 60)
    for first, second in zip(pieces, pieces[1:], strict=False):
        assert first.split()[-1] in second.split()


def test_no_overlap_gives_disjoint_chunks() -> None:
    pieces = _pieces(WORDS, 300, 0)
    assert sum(len(p.split()) for p in pieces) == len(WORDS.split())


def test_prefers_paragraph_break() -> None:
    text = "a" * 200 + "\n\n" + "b " * 100
    assert _pieces(text, 300, 0)[0] == "a" * 200


def test_short_text_is_a_single_chunk() -> None:
    assert split_text("kısa metin", 1000, 200) == [(0, 10)]


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        split_text(WORDS, 100, 100)


def test_word_ratio() -> None:
    # YKS p.27-29 sample answer sheets.
    assert word_ratio("A B C D E 17 17 A B C D E") == 0.0
    assert word_ratio("| ALES Sayısal Puanı | 0,75 | 0,25 |") == pytest.approx(0.6)
    assert word_ratio("| Akbank | ✓ | ✓ |") == 1.0  # symbols are ignored
    assert word_ratio("") == 0.0


# --- sections ------------------------------------------------------------------------------

TOC_PAGE = """İÇİNDEKİLER
2. BAŞVURU ..................................... 3
2.1. Sınava Kimler Başvurabilir? ............... 3
4. ORTAÖĞRETİM BAŞARI PUANI (OBP) .............. 30"""


def test_parse_toc() -> None:
    assert parse_toc([TOC_PAGE]) == {
        "2": "BAŞVURU",
        "2.1": "Sınava Kimler Başvurabilir?",
        "4": "ORTAÖĞRETİM BAŞARI PUANI (OBP)",
    }


def test_headings_must_match_toc_title() -> None:
    toc = parse_toc([TOC_PAGE])
    text = "2.1. SINAVA KİMLER BAŞVURABİLİR?\nMetin\n4. BABA ADI:\n1. Adaylar başvurur."
    assert [(h.number, h.title) for h in find_headings(text, toc)] == [
        ("2.1", "SINAVA KİMLER BAŞVURABİLİR?")
    ]


def test_heading_with_spaced_letters_matches_toc() -> None:
    toc = {"2": "B A Ş V U R U"}
    assert [h.number for h in find_headings("2. BAŞVURU", toc)] == ["2"]


def test_wrapped_toc_entries_on_toc_page_are_not_headings() -> None:
    # ALES p.3: a TOC entry wrapped onto two lines loses its dot leader.
    page = TOC_PAGE + "\n3.3. SINAVA GİRERKEN YASAK OLAN ARAÇ GEREÇ\nVE EŞYALAR ......... 16"
    assert find_headings(page, parse_toc([page])) == []


def test_uppercase_multilevel_heading_without_toc_entry() -> None:
    text = "3.3. SINAVA GİRERKEN YASAK OLAN ARAÇ GEREÇ\n3. Adaylar ..."
    assert [h.number for h in find_headings(text, {})] == ["3.3"]


@pytest.mark.parametrize(
    ("line", "number", "title"),
    [
        ("TABLO 3A Ortaöğretimdeki Bazı Alanlar", "Tablo 3A", "Ortaöğretimdeki Bazı Alanlar"),
        ("TABLO 3B.1 Mesleki ve Teknik", "Tablo 3B.1", "Mesleki ve Teknik"),
        ("Tablo 7 A Alan/Dallar ve Kodları", "Tablo 7A", "Alan/Dallar ve Kodları"),
        ("Tablo 1D", "Tablo 1D", ""),
        ("Liste 1. Sınav Merkezleri", "Liste 1", "Sınav Merkezleri"),
    ],
)
def test_appendix_table_titles_are_headings(line: str, number: str, title: str) -> None:
    assert [(h.number, h.title) for h in find_headings(line, {})] == [(number, title)]


def test_in_text_table_reference_is_not_a_heading() -> None:
    assert find_headings("Tablo 4’te belirtilen programlar", {}) == []
    assert find_headings("Tablo 4'te belirtilen programlar", {}) == []


def test_toc_lines_are_not_headings() -> None:
    assert find_headings(TOC_PAGE, parse_toc([TOC_PAGE])) == []


# --- FixedSizeChunker ----------------------------------------------------------------------


def test_chunks_carry_metadata_and_never_span_pages() -> None:
    pages = [_page(1, WORDS), _page(2, "kısa sayfa")]
    chunks = FixedSizeChunker(chunk_size=300, overlap=50).chunk(pages)

    assert {c.page for c in chunks} == {1, 2}
    assert all(c.source == "doc.pdf" and c.year == 2026 for c in chunks)
    assert chunks[0].chunk_id == "doc-p001-c00"
    assert chunks[-1].chunk_id == "doc-p002-c00"
    assert chunks[-1].text == "kısa sayfa"


def test_section_is_carried_across_pages() -> None:
    pages = [
        _page(1, TOC_PAGE),
        _page(2, "giriş\n2.1. SINAVA KİMLER BAŞVURABİLİR?\nAdaylar sınava başvurabilir."),
        _page(3, "Devam eden metin."),
    ]
    chunks = FixedSizeChunker(chunk_size=1000, overlap=0).chunk(pages)
    by_page = {c.page: c for c in chunks}

    # The heading comes before the chunk midpoint, so it covers most of the chunk.
    assert by_page[2].section == "2.1"
    assert (by_page[3].section, by_page[3].section_title) == ("2.1", "SINAVA KİMLER BAŞVURABİLİR?")


def test_heading_after_chunk_midpoint_does_not_label_the_chunk() -> None:
    toc = "2. BAŞVURU ............ 3\n3. SINAV ............ 9\n4. DİĞER ............ 12"
    text = "2. BAŞVURU\n" + "başvuru metni " * 20 + "\n3. SINAV\nkısa"
    chunks = FixedSizeChunker(chunk_size=1000, overlap=0).chunk([_page(1, toc), _page(2, text)])
    assert chunks[-1].section == "2"


def test_low_text_chunks_are_dropped() -> None:
    sheet = "A\n\nB\n\nC\n\nD\n\nE\n\n17\n\n17"  # YKS p.27-29 sample answer sheets
    chunks = FixedSizeChunker().chunk([_page(1, sheet), _page(2, "Metin")])
    assert [c.page for c in chunks] == [2]
