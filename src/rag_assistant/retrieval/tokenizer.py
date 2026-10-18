"""Turkish tokenizer for sparse (BM25) retrieval.

Turkish is agglutinative: "ücret", "ücreti", "ücretini" and "ücretleri" are four different strings
for an exact-match model like BM25. Tokens are therefore lowercased with Turkish rules, cut at the
apostrophe that separates a proper noun from its suffix ("Kozan'daki" -> "kozan") and optionally
stemmed. Numbers keep their inner separators ("0,50", "10.15", "1.200") so that they stay one
token and can be matched exactly.
"""

import re
from functools import lru_cache

from rag_assistant.utils.text import turkish_lower

STEMMERS = ("none", "prefix", "snowball")

# Apostrophe variants found in PDFs and typed questions.
_APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})
# A number with inner "." or "," separators, or a word (letters only); both may carry a suffix
# after an apostrophe ("10.15'te", "Kozan'daki"), which is dropped.
_TOKEN = re.compile(r"(?:\d+(?:[.,]\d+)*|[^\W\d_]+)(?:'[^\W\d_]+)?")

# Function words and question words that carry no topic. Kept short on purpose: words such as
# "sınav" are frequent but their IDF already gives them a low weight.
TURKISH_STOPWORDS = frozenset(
    """
    acaba ama ancak bir biri bu bunlar bunu bunun da daha de değil diye en gibi hangi hangisi
    her için ile ise kaç kadar ki mi mı mu mü na nasıl ne neden nedir nelerdir neler nerede
    nereye o olan olarak olur şu ve veya ya yani yine çok göre sonra önce
    """.split()
)


@lru_cache(maxsize=200_000)
def _snowball_stem(word: str) -> str:
    """Snowball stem of a word, memoised.

    The stemmer is pure Python and the corpus repeats the same words thousands of times: building
    the BM25 index over 14,466 chunks took 140 s without this, 8 s with it.
    """
    return _snowball().stemWord(word)


@lru_cache(maxsize=1)
def _snowball():
    """Load the Snowball Turkish stemmer once (optional dependency)."""
    import snowballstemmer

    return snowballstemmer.stemmer("turkish")


class TurkishTokenizer:
    """Split text into normalized tokens for BM25.

    Args:
        stemmer: "none", "prefix" (keep the first ``prefix_length`` letters) or "snowball".
        prefix_length: Prefix length for the "prefix" stemmer.
        stopwords: Drop :data:`TURKISH_STOPWORDS`.
    """

    def __init__(self, stemmer: str = "prefix", prefix_length: int = 5, stopwords: bool = True):
        """Validate and store the options."""
        if stemmer not in STEMMERS:
            raise ValueError(f"Unknown stemmer '{stemmer}'. Available: {list(STEMMERS)}")
        if prefix_length < 1:
            raise ValueError("prefix_length must be positive")
        self.stemmer = stemmer
        self.prefix_length = prefix_length
        self.stopwords = stopwords

    def _stem(self, word: str) -> str:
        if self.stemmer == "prefix":
            return word[: self.prefix_length]
        if self.stemmer == "snowball":
            return _snowball_stem(word)
        return word

    def __call__(self, text: str) -> list[str]:
        """Return the tokens of a text, in order (duplicates kept)."""
        tokens = []
        for match in _TOKEN.finditer(turkish_lower(text).translate(_APOSTROPHES)):
            word = match.group().split("'", 1)[0]
            if word[0].isdigit():
                tokens.append(word)
                continue
            if self.stopwords and word in TURKISH_STOPWORDS:
                continue
            tokens.append(self._stem(word))
        return tokens
