from rag_assistant.ingestion.base import Line, RawPage
from rag_assistant.ingestion.cleaning import (
    clean_text,
    lines_to_text,
    remove_repeated_margin_lines,
)

HEIGHT = 842.0  # A4 height in points


def _page(number: int, *lines: tuple[str, float]) -> RawPage:
    return RawPage(
        page=number,
        height=HEIGHT,
        lines=[Line(text=t, y0=y, y1=y + 10, block=i) for i, (t, y) in enumerate(lines)],
    )


def _texts(page: RawPage) -> list[str]:
    return [ln.text for ln in page.lines]


# --- remove_repeated_margin_lines ---------------------------------------------------------


def test_removes_running_header_and_page_numbers() -> None:
    pages = [_page(n, ("2026-YDS/2", 30), (f"Body {n}", 400), (str(n), 790)) for n in range(1, 6)]
    cleaned = remove_repeated_margin_lines(pages)
    assert [_texts(p) for p in cleaned] == [[f"Body {n}"] for n in range(1, 6)]


def test_keeps_numeric_table_cells_near_page_number() -> None:
    # Regression: YKS guide p.16 lost exam-centre codes ("231", "453") that sit in the
    # bottom band next to the page number.
    pages = [
        _page(n, ("Body", 400), ("231", 780), ("453", 780), (str(n), 810)) for n in range(1, 6)
    ]
    cleaned = remove_repeated_margin_lines(pages)
    assert all(_texts(p) == ["Body", "231", "453"] for p in cleaned)


def test_keeps_repeated_text_in_page_body() -> None:
    pages = [_page(n, ("DİKKAT", 400)) for n in range(1, 6)]
    cleaned = remove_repeated_margin_lines(pages)
    assert all(_texts(p) == ["DİKKAT"] for p in cleaned)


def test_keeps_margin_line_that_is_not_repeated_enough() -> None:
    pages = [_page(n, ("Body", 400)) for n in range(1, 6)]
    pages[0] = _page(1, ("Cover title", 30), ("Body", 400))
    cleaned = remove_repeated_margin_lines(pages)
    assert _texts(cleaned[0]) == ["Cover title", "Body"]


def test_short_documents_are_left_untouched() -> None:
    pages = [_page(n, ("Header", 30), ("Body", 400)) for n in range(1, 3)]
    assert remove_repeated_margin_lines(pages) == pages


# --- lines_to_text -----------------------------------------------------------------------


def test_lines_to_text_separates_blocks_with_blank_line() -> None:
    lines = [
        Line("a", 0, 1, block=0),
        Line("b", 1, 2, block=0),
        Line("c", 2, 3, block=1),
    ]
    assert lines_to_text(lines) == "a\nb\n\nc"


# --- clean_text --------------------------------------------------------------------------


def test_private_use_bullet_becomes_bullet_sign() -> None:
    assert clean_text("  Türk soylu yabancılar") == "• Türk soylu yabancılar"


def test_dangling_section_numbers_are_reattached() -> None:
    text = "2. \nBAŞVURU \n2.1. \nBAŞVURU KOŞULLARI"
    assert clean_text(text) == "2. BAŞVURU\n2.1. BAŞVURU KOŞULLARI"


def test_dangling_letter_item_is_reattached() -> None:
    assert clean_text("a)\n\nSınav ücreti") == "a) Sınav ücreti"


def test_plain_number_without_dot_is_not_joined() -> None:
    # Table cells like "7" must not be glued to the next cell.
    assert clean_text("7\nTYT") == "7\nTYT"


def test_spaces_and_blank_lines_are_squeezed() -> None:
    assert clean_text("  a   b \n\n\n\n c d ") == "a b\n\nc d"


def test_decomposed_characters_are_normalized() -> None:
    assert clean_text("İ") == "İ"


def test_soft_hyphen_at_line_end_joins_the_word() -> None:
    assert clean_text("omurgasız hay­\nvanlarda görülür") == "omurgasız hayvanlarda görülür"


def test_soft_hyphen_inside_a_line_is_dropped() -> None:
    assert clean_text("fotosen­tez") == "fotosentez"


def test_hyphen_at_line_end_is_kept_by_default() -> None:
    # ÖSYM guides break lines on real compounds ("e-devlet"), so nothing is joined by default.
    assert clean_text("e-\ndevlet şifresi") == "e-\ndevlet şifresi"


def test_dehyphenate_joins_syllable_breaks() -> None:
    assert clean_text("ola-\nrak ve kaynak- \nlar", dehyphenate=True) == "olarak ve kaynaklar"


def test_dehyphenate_leaves_capitals_and_digits_alone() -> None:
    # "Türk-\nİslam" and "COVID-\n19" are real hyphens.
    assert clean_text("Türk-\nİslam COVID-\n19", dehyphenate=True) == "Türk-\nİslam COVID-\n19"
