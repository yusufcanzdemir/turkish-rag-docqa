"""Sparse retrieval with BM25 over the chunk texts.

For a query q and a chunk d:

    score(q, d) = sum over distinct query terms t of
                  idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

tf = term frequency in the chunk, |d| = chunk length in tokens, avgdl = mean chunk length,
N = number of chunks, df = number of chunks containing t. k1 controls how fast repeated terms
saturate, b how strongly long chunks are penalised. This IDF (as in Lucene) is always positive,
unlike the original formula, which goes negative for terms in more than half of the chunks.
"""

import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from rag_assistant.chunking.base import Chunk
from rag_assistant.vectorstore.base import SearchResult


class BM25Retriever:
    """In-memory BM25 index over chunks (built at start-up; ~1600 chunks take well under 1 s).

    Args:
        chunks: Chunks to index.
        tokenizer: Turns a text into tokens (the same one is used for queries).
        k1: Term-frequency saturation.
        b: Length normalisation (0 = none, 1 = full).
        index_title: Also index the document title and section title of every chunk.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk],
        tokenizer: Callable[[str], list[str]],
        k1: float = 1.5,
        b: float = 0.75,
        index_title: bool = False,
    ) -> None:
        """Tokenize all chunks and build the inverted index."""
        if not chunks:
            raise ValueError("cannot build a BM25 index without chunks")
        self.chunks = list(chunks)
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b

        # term -> list of (chunk index, term frequency)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for i, chunk in enumerate(self.chunks):
            text = chunk.text
            if index_title:
                text = f"{chunk.title}\n{chunk.section_title or ''}\n{text}"
            counts = Counter(tokenizer(text))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))

        n = len(self.chunks)
        self.avgdl = sum(self.lengths) / n or 1.0
        self.idf = {
            term: math.log(1 + (n - len(docs) + 0.5) / (len(docs) + 0.5))
            for term, docs in self.postings.items()
        }

    def scores(self, query: str) -> dict[int, float]:
        """BM25 score of every chunk that contains at least one query term."""
        scores: dict[int, float] = defaultdict(float)
        for term in set(self.tokenizer(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        """Return the k highest-scoring chunks, best first (ties: index order)."""
        scores = self.scores(query)
        best = heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))
        return [SearchResult(chunk=self.chunks[i], score=score) for i, score in best]
