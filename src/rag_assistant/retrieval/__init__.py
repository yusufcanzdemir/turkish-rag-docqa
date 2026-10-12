"""Retrieval strategies: dense now; sparse (BM25) and hybrid in Phase 7."""

from rag_assistant.retrieval.base import Retriever
from rag_assistant.retrieval.dense import DenseRetriever

__all__ = ["DenseRetriever", "Retriever"]
