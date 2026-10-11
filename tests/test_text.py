import pytest

from rag_assistant.utils.text import turkish_lower


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("İSTANBUL", "istanbul"),
        ("ISPARTA", "ısparta"),
        ("KILAVUZ", "kılavuz"),
        ("ÖSYM ŞARTLARI ÇĞÜ", "ösym şartları çğü"),
        ("Yükseköğretim Kurumları Sınavı", "yükseköğretim kurumları sınavı"),
        ("", ""),
    ],
)
def test_turkish_lower(text: str, expected: str) -> None:
    assert turkish_lower(text) == expected


def test_turkish_lower_handles_decomposed_dotted_i() -> None:
    # "I" + COMBINING DOT ABOVE is how some PDFs encode "İ".
    assert turkish_lower("İSTANBUL") == "istanbul"


def test_builtin_lower_is_wrong_for_turkish() -> None:
    # Documents why turkish_lower exists.
    assert "KILAVUZ".lower() == "kilavuz"
    assert "İ".lower() != "i"
