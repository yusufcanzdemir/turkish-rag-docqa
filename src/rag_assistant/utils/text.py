"""Turkish-aware text helpers."""

import unicodedata

# Python's str.lower() follows the default Unicode mapping, which is wrong for Turkish:
#   "I".lower() -> "i"   (Turkish expects dotless "ı")
#   "İ".lower() -> "i̇"   ("i" + U+0307 COMBINING DOT ABOVE, not a plain "i")
# Mapping these two letters first makes the rest of lower() safe for Turkish text.
_TURKISH_UPPER_TO_LOWER = str.maketrans({"I": "ı", "İ": "i"})


def turkish_lower(text: str) -> str:
    """Lowercase text using Turkish casing rules.

    The text is first normalized to NFC so that a decomposed "I" + U+0307
    (common in PDF extraction output) is treated as a single "İ".

    Args:
        text: Input text.

    Returns:
        The lowercased text, with "I" -> "ı" and "İ" -> "i".
    """
    text = unicodedata.normalize("NFC", text)
    return text.translate(_TURKISH_UPPER_TO_LOWER).lower()
