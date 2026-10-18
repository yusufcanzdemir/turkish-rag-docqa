"""Build pipeline components from a config file.

Scripts and the app go through these helpers so that every component is chosen by
``configs/*.yaml`` and the naming of generated files stays consistent.
"""

import json
from pathlib import Path
from typing import Any

from rag_assistant.chunking.base import Chunk
from rag_assistant.embedding import Embedder, build_embedder
from rag_assistant.generation import LLM, RAGPipeline, build_llm
from rag_assistant.generation.ollama_server import ensure_ollama_running
from rag_assistant.retrieval import DenseRetriever, Retriever
from rag_assistant.utils.config import load_config
from rag_assistant.vectorstore import VectorStore, build_vector_store


class PipelineConfig:
    """A loaded config together with its name (the file stem, e.g. "baseline").

    Args:
        path: Path to the YAML config.
    """

    def __init__(self, path: str | Path) -> None:
        """Load the config file."""
        self.path = Path(path)
        self.name = self.path.stem
        self.data: dict[str, Any] = load_config(self.path)

    def __getitem__(self, key: str) -> Any:
        """Access a top-level config section."""
        return self.data[key]

    @property
    def chunks_path(self) -> Path:
        """JSONL file with the chunks of this config."""
        return Path(self["paths"]["processed_dir"]) / "chunks" / f"{self.name}.jsonl"


def load_chunks(path: Path) -> list[Chunk]:
    """Read chunks from a JSONL file."""
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def build_embedder_from_config(config: PipelineConfig) -> Embedder:
    """Create the embedder described in the ``embedding`` section."""
    options = dict(config["embedding"])
    return build_embedder(options.pop("backend"), **options)


def build_store_from_config(config: PipelineConfig) -> VectorStore:
    """Open the vector store of this config (one collection per config name)."""
    options = dict(config["vectorstore"])
    return build_vector_store(options.pop("backend"), collection=config.name, **options)


def index_signature(config: PipelineConfig) -> dict[str, str]:
    """Settings an index depends on; stored with the index and checked when searching."""
    embedding = config["embedding"]
    return {
        "embedding_model": embedding["model_name"],
        "passage_prefix": embedding.get("passage_prefix", ""),
        "chunks_file": config.chunks_path.as_posix(),
    }


def open_index(config: PipelineConfig) -> VectorStore:
    """Open the vector store of a config and check that it matches the config.

    Raises:
        RuntimeError: If the index is empty or was built with different settings.
    """
    store = build_store_from_config(config)
    if store.count() == 0:
        raise RuntimeError(f"Index '{config.name}' is empty. Run scripts/build_index.py first.")
    if store.index_metadata() != index_signature(config):
        raise RuntimeError(
            f"Index '{config.name}' was built with different settings "
            f"({store.index_metadata()}). Rebuild it with scripts/build_index.py."
        )
    return store


def build_retriever_from_config(config: PipelineConfig) -> Retriever:
    """Create the retriever described in the ``retrieval`` section."""
    strategy = config["retrieval"]["strategy"]
    if strategy != "dense":
        raise ValueError(f"Unknown retrieval strategy '{strategy}'. Available: ['dense']")
    return DenseRetriever(build_embedder_from_config(config), open_index(config))


def build_llm_from_config(config: PipelineConfig) -> LLM:
    """Create the LLM client described in the ``generation`` section.

    With ``auto_start: true`` a local Ollama server is started if it is not running.
    """
    options = dict(config["generation"])
    backend = options.pop("backend")
    if options.pop("auto_start", False) and backend == "ollama":
        ensure_ollama_running(options["host"])
    return build_llm(backend, **options)


def build_rag_from_config(config: PipelineConfig) -> RAGPipeline:
    """Create the full question-answering pipeline of a config."""
    retrieval = config["retrieval"]
    conversation = config.data.get("conversation", {})
    return RAGPipeline(
        retriever=build_retriever_from_config(config),
        llm=build_llm_from_config(config),
        top_k=retrieval["top_k"],
        min_score=retrieval["min_score"],
        rewrite_followups=conversation.get("rewrite_followups", False),
        max_history_turns=conversation.get("max_history_turns", 0),
    )
