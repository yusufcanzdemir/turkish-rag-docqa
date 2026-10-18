from rag_assistant.ingestion.base import Line, RawPage, RawTable
from rag_assistant.ingestion.tables import (
    RecordRenderer,
    TableFilter,
    duplicate_ratio,
    fill_merged_cells,
    is_record_table,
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


# --- wide tables as records ----------------------------------------------------------------

# Shaped like the programme tables of the YKS placement guide (here 10 columns > max_cols 8).
HEADER = [
    "PROGRAM KODU (1)",
    "PROGRAM ADI (2)",
    "ÖĞR. SÜRE (3)",
    "PUAN TÜRÜ (4)",
    "GENEL KONT. (5)",
    "OK.BİR KONT. (6)",
    "ÖZEL KOŞUL VE AÇIKLAMALAR (7)",
    "2025-YKS BAŞARI SIRASI (8)",
    "2025-YKS EN KÜÇÜK PUANI (9)",
    "AKREDİ- TASYON (10)",
]
_ = None
PAGE_1 = [
    HEADER,
    ["", "ANKARA ÜNİVERSİTESİ (Devlet Üniversitesi)", _, _, _, _, _, _, _, "YÖKAK"],
    ["", "MÜHENDİSLİK FAKÜLTESİ", _, _, _, _, _, _, _, _],
    [
        "103310176",
        "Bilgisayar Mühendisliği",
        "4",
        "SAY",
        "95",
        "3",
        "144",
        "118559",
        "384.68937",
        "",
    ],
    ["103310185", "Elektrik-Elektronik Mühendisliği", "4", "SAY", "70", "2", "22, 23,", "", "", ""],
    ["", "", _, _, _, _, "24, 144", _, _, _],
]
PAGE_2 = [
    HEADER,
    ["103310291", "Makine Mühendisliği", "4", "SAY", "60", "2", "", "177306", "348.4691", ""],
    ["", "BİLGİ ÜNİVERSİTESİ (Vakıf Üniversitesi)", _, _, _, _, _, _, _, _],
    ["203310011", "Hukuk (Burslu)", "4", "EA", "20", "", "", "5000", "450.1", ""],
]


def test_wide_programme_table_is_a_record_table() -> None:
    assert rejection_reason(_table(PAGE_1), FILTER) == "10 columns > 8"
    assert is_record_table(_table(PAGE_1), FILTER)


def test_records_carry_institution_and_unit_and_drop_empty_cells() -> None:
    text = RecordRenderer().render(PAGE_1)

    records = text.split("\n\n")
    assert records[0] == (
        "ANKARA ÜNİVERSİTESİ (Devlet Üniversitesi) YÖKAK > MÜHENDİSLİK FAKÜLTESİ > "
        "Bilgisayar Mühendisliği | PROGRAM KODU: 103310176 | ÖĞR. SÜRE: 4 | PUAN TÜRÜ: SAY | "
        "GENEL KONT.: 95 | OK.BİR KONT.: 3 | ÖZEL KOŞUL VE AÇIKLAMALAR: 144 | "
        "2025-YKS BAŞARI SIRASI: 118559 | 2025-YKS EN KÜÇÜK PUANI: 384.68937"
    )
    # The wrapped conditions cell of the continuation row joins its record.
    assert records[1].endswith("ÖZEL KOŞUL VE AÇIKLAMALAR: 22, 23, 24, 144")
    assert len(records) == 2


def test_context_carries_over_pages_and_resets_with_a_new_institution() -> None:
    renderer = RecordRenderer()
    renderer.render(PAGE_1)

    records = renderer.render(PAGE_2).split("\n\n")

    assert records[0].startswith(
        "ANKARA ÜNİVERSİTESİ (Devlet Üniversitesi) YÖKAK > "
        "MÜHENDİSLİK FAKÜLTESİ > Makine Mühendisliği |"
    )
    assert records[1].startswith("BİLGİ ÜNİVERSİTESİ (Vakıf Üniversitesi) > Hukuk (Burslu) |")


def test_merge_renders_wide_tables_only_with_a_renderer() -> None:
    lines = [Line("103310176", 120, 130, block=0, x0=60, x1=120)]
    page = RawPage(page=201, height=595, lines=lines, tables=[_table(PAGE_1)])

    plain, accepted, rejected = merge_tables(page, FILTER)
    assert (accepted, rejected) == (0, 1)
    assert [ln.text for ln in plain.lines] == ["103310176"]

    merged, accepted, rejected = merge_tables(page, FILTER, RecordRenderer())
    assert (accepted, rejected) == (1, 0)
    assert merged.lines[0].text.startswith("ANKARA ÜNİVERSİTESİ")


def test_narrow_programme_table_is_a_record_table() -> None:
    narrow = [
        ["KODU", "PROGRAM ADI", "KONTEN- JAN", "ÖZEL KOŞUL VE AÇIKLAMA"],
        ["", "MİMAR SİNAN GÜZEL SANATLAR ÜNİVERSİTESİ (İSTANBUL)", _, _],
        ["101090546", "Grafik Sanatlar", "45", ""],
    ]

    assert rejection_reason(_table(narrow), FILTER) is None  # would be Markdown otherwise
    assert is_record_table(_table(narrow), FILTER)
    assert not is_record_table(_table(SCORE_TABLE), FILTER)
    assert RecordRenderer().render(narrow) == (
        "MİMAR SİNAN GÜZEL SANATLAR ÜNİVERSİTESİ (İSTANBUL) > Grafik Sanatlar | "
        "KODU: 101090546 | KONTEN- JAN: 45"
    )


def test_header_below_an_introduction_row_is_found() -> None:
    # Tablo 5, first page: the paragraph above the grid became the first rows of the table.
    rows = [
        ["Adaylara yardımcı olmak üzere ... aşağıdaki tabloda gösterilmiştir.", _, _],
        ["KODU", "PROGRAM ADI", "KONTEN- JAN"],
        ["", "ADIYAMAN ÜNİVERSİTESİ (Devlet Üniversitesi)", _],
        ["100290051", "Müzikoloji", "20"],
    ]
    renderer = RecordRenderer()
    renderer.institution, renderer.unit = "TİRAN NEW YORK ÜNİVERSİTESİ", "MÜHENDİSLİK FAKÜLTESİ"

    assert is_record_table(_table(rows), FILTER)
    assert renderer.render(rows).split("\n\n") == [
        "Adaylara yardımcı olmak üzere ... aşağıdaki tabloda gösterilmiştir.",
        "ADIYAMAN ÜNİVERSİTESİ (Devlet Üniversitesi) > Müzikoloji | KODU: 100290051 | "
        "KONTEN- JAN: 20",
    ]
