from rag_assistant.ingestion.base import Line, RawPage, RawTable
from rag_assistant.ingestion.tables import (
    TableFilter,
    duplicate_ratio,
    fill_merged_cells,
    merge_tables,
    rejection_reason,
    to_markdown,
)

FILTER = TableFilter(max_cols=8, max_duplicate_ratio=0.3)

# ALES p.26: a real grid table.
SCORE_TABLE = [
    ["Puan Türü", "Sayısal Testi", "Sözel Testi"],
    ["ALES Sayısal Puanı", "0,75", "0,25"],
    ["ALES Sözel Puanı", "0,25", "0,75"],
    ["ALES Eşit Ağırlık Puanı", "0,50", "0,50"],
]

# ALES p.38: repeated "✓" values are legitimate.
BANK_TABLE = [
    ["Banka", "Şube", "ATM", "İnternet\nBankacılığı", "Mobil Bankacılık"],
    ["Akbank**", "✓", "✓", "✓", "✓"],
    ["Halkbank", "✓", "✓", "✓", "–"],
]

# ALES p.19: a framed bullet list detected as a table, every line duplicated.
FRAMED_TEXT = [
    ["Pasaportları bulunmayan KKTC vatandaşlarının kimlik kartı", ""],
    ["T.C. Kimlik Kartı edinme sürecinde", "T.C. Kimlik Kartı edinme sürecinde"],
    ["Geçici Kimlik Belgesi", "Geçici Kimlik Belgesi"],
]


def _table(rows: list[list[str | None]]) -> RawTable:
    return RawTable(bbox=(50, 100, 550, 200), rows=rows)


# --- acceptance ----------------------------------------------------------------------------


def test_real_tables_are_accepted() -> None:
    assert rejection_reason(_table(SCORE_TABLE), FILTER) is None
    assert rejection_reason(_table(BANK_TABLE), FILTER) is None


def test_framed_text_is_rejected() -> None:
    assert rejection_reason(_table(FRAMED_TEXT), FILTER) == "empty header cell"


def test_duplicated_cells_are_rejected() -> None:
    # YKS p.16: merged cells are repeated across the columns they span.
    rows = [
        ["Kodu", "Kodu", "Sınav Merkezi", "Sınav Merkezi"],
        ["010", "010", "Adana - Merkez", "Adana - Merkez"],
        ["011", "011", "Adana - Ceyhan", "Adana - Ceyhan"],
    ]
    assert duplicate_ratio(rows) > 0.3
    assert rejection_reason(_table(rows), FILTER).startswith("duplicate ratio")


def test_wide_multi_column_list_is_rejected() -> None:
    rows = [[f"h{i}" for i in range(20)], [f"c{i}" for i in range(20)]]
    assert rejection_reason(_table(rows), FILTER) == "20 columns > 8"


def test_single_row_is_rejected() -> None:
    assert rejection_reason(_table([["a", "b"]]), FILTER) == "fewer than 2 rows"


# --- markdown ------------------------------------------------------------------------------


def test_to_markdown_joins_multiline_cells_and_pads_rows() -> None:
    md = to_markdown([["A", "B\nC"], ["1"], ["x|y", None]])
    assert md.splitlines() == [
        "| A | B C |",
        "| --- | --- |",
        "| 1 |  |",
        "| x\\|y |  |",
    ]


def test_fill_merged_cells_copies_values_down_but_not_from_header() -> None:
    # YKS p.54: school type spans several programme rows.
    rows = [
        ["Okul Türü", "Program", "Puan Türü"],
        ["Anadolu İmam Hatip Lisesi", "Arapça Öğretmenliği", "DİL"],
        [None, "İlahiyat", "SÖZ"],
        [None, "İslam Bilimleri", None],
    ]
    assert fill_merged_cells(rows)[2:] == [
        ["Anadolu İmam Hatip Lisesi", "İlahiyat", "SÖZ"],
        ["Anadolu İmam Hatip Lisesi", "İslam Bilimleri", "SÖZ"],
    ]
    assert fill_merged_cells([["A", "B"], [None, "x"]]) == [["A", "B"], [None, "x"]]


# --- merging into the page -----------------------------------------------------------------


def test_merge_replaces_table_lines_and_keeps_surrounding_text() -> None:
    lines = [
        Line("Intro paragraph", 50, 60, block=0, x0=50, x1=500),
        Line("Puan Türü", 110, 120, block=1, x0=60, x1=150),
        Line("0,75", 130, 140, block=2, x0=300, x1=330),
        Line("After the table", 300, 310, block=3, x0=50, x1=500),
    ]
    page = RawPage(page=26, height=842, lines=lines, tables=[_table(SCORE_TABLE)])

    merged, accepted, rejected = merge_tables(page, FILTER)

    assert (accepted, rejected) == (1, 0)
    texts = [ln.text for ln in merged.lines]
    assert texts[0] == "Intro paragraph"
    assert texts[1].startswith("| Puan Türü | Sayısal Testi | Sözel Testi |")
    assert texts[2] == "After the table"
    assert merged.tables == []


def test_merge_keeps_plain_text_for_rejected_tables() -> None:
    lines = [Line("Geçici Kimlik Belgesi", 150, 160, block=0, x0=60, x1=300)]
    page = RawPage(page=19, height=842, lines=lines, tables=[_table(FRAMED_TEXT)])

    merged, accepted, rejected = merge_tables(page, FILTER)

    assert (accepted, rejected) == (0, 1)
    assert [ln.text for ln in merged.lines] == ["Geçici Kimlik Belgesi"]
