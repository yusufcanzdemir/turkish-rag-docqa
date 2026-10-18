"""Retrieval metrics on (document, page) level.

Gold sources are pages, not chunk ids, so the metrics stay comparable across chunking configs
(docs/decisions.md, D-007). A retrieved chunk is relevant if its (file, page) is a gold source.
Ranks are chunk ranks: they tell how many chunks the LLM must read before the first relevant one.
"""

from collections.abc import Collection, Sequence

from rag_assistant.evaluation.dataset import GoldSource


def first_hit_rank(retrieved: Sequence[GoldSource], gold: Collection[GoldSource]) -> int | None:
    """Return the 1-based rank of the first relevant chunk, or None if there is none.

    Args:
        retrieved: (file, page) of each retrieved chunk, best first.
        gold: Pages that contain the answer.
    """
    for rank, page in enumerate(retrieved, start=1):
        if page in gold:
            return rank
    return None


def hit_at_k(rank: int | None, k: int) -> float:
    """1.0 if a relevant chunk is among the first k results, else 0.0."""
    return 1.0 if rank is not None and rank <= k else 0.0


def recall_at_k(retrieved: Sequence[GoldSource], gold: Collection[GoldSource], k: int) -> float:
    """Fraction of the gold pages found among the first k results.

    Equal to :func:`hit_at_k` for questions with a single gold page; lower than it when a question
    needs several pages (e.g. an ambiguous question answered differently by each guide).
    """
    if not gold:
        raise ValueError("recall is undefined without gold sources")
    return len(set(retrieved[:k]) & set(gold)) / len(set(gold))


def reciprocal_rank(rank: int | None) -> float:
    """1 / rank of the first relevant chunk, 0.0 if none was retrieved."""
    return 1.0 / rank if rank is not None else 0.0
