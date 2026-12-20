"""Marking a cited chunk on its PDF page (PyMuPDF on a generated PDF)."""

from pathlib import Path

import pymupdf
import pytest

from rag_assistant.highlight import highlight_pdf, highlight_top, text_pieces

CHUNK = (
    "2026 ALES Kılavuzu\n"
    "3.9 DEĞERLENDİRME\n"
    "| Puan Türü | Sayısal Testi | Sözel Testi |\n"
    "| --- | --- | --- |\n"
    "| ALES Eşit Ağırlık Puanı | 0,50 | 0,50 |\n"
    "Sınavdan sonra ÖSYM tarafından adayların puanları hesaplanır."
)


@pytest.fixture
def pdf(tmp_path: Path) -> Path:
    path = tmp_path / "ales.pdf"
    doc = pymupdf.open()
    doc.new_page()  # page 1: unrelated
    page = doc.new_page()  # page 2: the chunk, plus another "0,50" far below
    font = {"fontname": "helv", "fontsize": 11}
    page.insert_text((72, 100), "ALES Esit Agirlik Puani 0,50 0,50", **font)
    page.insert_text(
        (72, 120), "Sinavdan sonra OSYM tarafindan adaylarin puanlari hesaplanir.", **font
    )
    page.insert_text((72, 700), "Baska bir tablo 0,50", **font)
    doc.save(path)
    return path


def test_pieces_skip_headers_and_table_rules() -> None:
    pieces = text_pieces(CHUNK, skip=("2026 ALES Kılavuzu", "3.9 DEĞERLENDİRME"))
    assert "2026 ALES Kılavuzu" not in pieces and "3.9 DEĞERLENDİRME" not in pieces
    assert "---" not in pieces
    assert "ALES Eşit Ağırlık Puanı" in pieces and "0,50" in pieces
    assert pieces == sorted(pieces, key=len, reverse=True)
    assert len(pieces) == len(set(pieces))


def test_highlight_marks_the_chunk_page_only(pdf: Path) -> None:
    text = "ALES Esit Agirlik Puani\nSinavdan sonra OSYM tarafindan adaylarin puanlari hesaplanir."
    data = highlight_pdf(pdf, 2, text + "\n| x | 0,50 |")

    doc = pymupdf.open(stream=data)
    assert doc.page_count == 2
    assert list(doc[0].annots()) == []
    page = doc[1]  # keep the page alive while its annotation is used
    (annot,) = page.annots()
    assert annot.type[1] == "Highlight"
    # the short "0,50" is marked next to the long pieces, not at the bottom of the page
    assert annot.rect.y1 < 300


def test_nothing_found_returns_the_document_unmarked(pdf: Path) -> None:
    doc = pymupdf.open(stream=highlight_pdf(pdf, 2, "Bu metin sayfada yok, hiç geçmiyor."))
    assert list(doc[1].annots()) == []


def test_page_out_of_range(pdf: Path) -> None:
    with pytest.raises(ValueError):
        highlight_pdf(pdf, 3, "metin")


def test_top_of_the_mark_is_measured_from_the_top_of_the_page(pdf: Path) -> None:
    text = "Sinavdan sonra OSYM tarafindan adaylarin puanlari hesaplanir."
    top = highlight_top(pdf, 2, text)
    assert top is not None and 100 < top < 120  # baseline at y=120, 11 pt text
    assert highlight_top(pdf, 2, "Bu metin sayfada yok, hiç geçmiyor.") is None
