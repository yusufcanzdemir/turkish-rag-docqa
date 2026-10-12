"""Dense (embedding-based) retrieval."""

from rag_assistant.embedding.base import Embedder
from rag_assistant.vectorstore.base import SearchResult, VectorStore


class DenseRetriever:
    """Embed the query and look up the nearest chunks in a vector store.

    Args:
        embedder: Model used to embed the query (must match the one used for the index).
        store: Vector store holding the chunk embeddings.
    """

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        """Store the components."""
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int) -> list[SearchResult]:
        """Return the k most similar chunks, best first."""
        return self.store.search(self.embedder.embed_queries([query])[0], k)
