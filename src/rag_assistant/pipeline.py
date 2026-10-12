"""Build pipeline components from a config file.

Scripts and the app go through these helpers so that every component is chosen by
``configs/*.yaml`` and the naming of generated files stays consistent.
"""

import json
from pathlib import Path
from typing import Any

from rag_assistant.chunking.base import Chunk
from rag_assistant.embedding import Embedder, build_embedder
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
