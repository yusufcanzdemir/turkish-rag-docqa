"""Build pipeline components from a config file.

Scripts and the app go through these helpers so that every component is chosen by
``configs/*.yaml`` and the naming of generated files stays consistent.

Generated files are content-addressed: the chunks file is named after a hash of the processed
pages, the ``chunking`` section and the chunking code, the vector index after a hash of
everything its vectors depend on. Configs with the same settings share these files whatever
their names, and a changed setting leads to a new file instead of a stale one (D-022).
"""

import gc
import hashlib
import json
import logging
import sys
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from rag_assistant.chunking import build_chunker
from rag_assistant.chunking.base import Chunk
from rag_assistant.embedding import Embedder, build_embedder
from rag_assistant.generation import LLM, RAGPipeline, build_llm
from rag_assistant.generation.answer import SupportThresholds
from rag_assistant.generation.prompts import SYSTEM_PROMPTS
from rag_assistant.ingestion.base import PageText
from rag_assistant.reranking import Reranker, RerankingRetriever, build_reranker
from rag_assistant.retrieval import (
    BM25Retriever,
    DedupRetriever,
    DenseRetriever,
    HybridRetriever,
    Retriever,
    TurkishTokenizer,
)
from rag_assistant.utils.config import load_config
from rag_assistant.vectorstore import VectorStore, build_vector_store

# Config used by the UI and the scripts when none is given: the final configuration
# (structure-aware chunks with document titles, hybrid retrieval, bge re-ranking, deduplicated
# results, strict prompt; chosen on the 148-question set, docs/decisions.md D-029).
# Experiments pass --config explicitly.
DEFAULT_CONFIG = "configs/final_struct_rerank.yaml"

logger = logging.getLogger(__name__)


def digest(value: Any) -> str:
    """Short, stable hash of a JSON-serialisable value (dictionary key order does not matter)."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


@lru_cache(maxsize=4)
def _pages_fingerprint(pages_dir: str, stamps: tuple[tuple[str, int, int], ...]) -> str:
    # Cached by (name, size, mtime) of the files: contents are read again only after a change.
    hashes = [
        (name, hashlib.sha1((Path(pages_dir) / name).read_bytes()).hexdigest())
        for name, _, _ in stamps
    ]
    return digest(hashes)


@lru_cache(maxsize=1)
def chunking_code_fingerprint() -> str:
    """Hash of the source code of the chunking package.

    Part of the chunks file name, so that a change in a chunker never reuses chunks built by
    the old code.
    """
    package = Path(__file__).parent / "chunking"
    return digest([(p.name, p.read_text(encoding="utf-8")) for p in sorted(package.glob("*.py"))])


def pages_fingerprint(pages_dir: Path) -> str:
    """Hash of the contents of all processed page files (``pages/*.jsonl``).

    Raises:
        RuntimeError: If there are no processed pages.
    """
    files = sorted(pages_dir.glob("*.jsonl"))
    if not files:
        raise RuntimeError(f"No processed pages in {pages_dir}. Run scripts/ingest.py first.")
    stamps = tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files)
    return _pages_fingerprint(str(pages_dir), stamps)


class PipelineConfig:
    """A loaded config together with its name (the file stem, e.g. "baseline").

    The name labels results; generated files are named by content (see the module docstring).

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
    def pages_dir(self) -> Path:
        """Folder with the processed pages (output of ``scripts/ingest.py``)."""
        return Path(self["paths"]["processed_dir"]) / "pages"

    @property
    def chunks_path(self) -> Path:
        """JSONL file with the chunks of this config: ``chunks/<strategy>-<hash>.jsonl``.

        The hash covers the page contents (and so the ingestion settings), the ``chunking``
        section and the chunking code.
        """
        chunking = self["chunking"]
        key = digest(
            {
                "pages": pages_fingerprint(self.pages_dir),
                "chunking": chunking,
                "code": chunking_code_fingerprint(),
            }
        )
        chunks_dir = Path(self["paths"]["processed_dir"]) / "chunks"
        return chunks_dir / f"{chunking['strategy']}-{key}.jsonl"

    @property
    def index_name(self) -> str:
        """Vector-store collection of this config: ``idx-<hash of the index signature>``."""
        return f"idx-{digest(index_signature(self))}"


def load_chunks(path: Path) -> list[Chunk]:
    """Read chunks from a JSONL file."""
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def build_chunks(config: PipelineConfig) -> list[Chunk]:
    """Chunk all processed pages with the ``chunking`` settings and write ``chunks_path``."""
    options = dict(config["chunking"])
    chunker = build_chunker(options.pop("strategy"), **options)
    chunks: list[Chunk] = []
    for pages_file in sorted(config.pages_dir.glob("*.jsonl")):
        with pages_file.open(encoding="utf-8") as f:
            pages = [PageText(**json.loads(line)) for line in f]
        chunks.extend(chunker.chunk(pages))
    path = config.chunks_path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    return chunks


def ensure_chunks(config: PipelineConfig) -> Path:
    """Build the chunks file of a config unless it already exists; return its path."""
    path = config.chunks_path
    if not path.is_file():
        chunks = build_chunks(config)
        logger.info("Built %d chunks -> %s", len(chunks), path)
    return path


def build_embedder_from_config(config: PipelineConfig) -> Embedder:
    """Create the embedder described in the ``embedding`` section."""
    options = dict(config["embedding"])
    return build_embedder(options.pop("backend"), **options)


def build_reranker_from_config(config: PipelineConfig) -> Reranker:
    """Create the reranker described in the ``reranking`` section (must be enabled)."""
    options = dict(config["reranking"])
    options.pop("enabled", None)
    options.pop("candidates", None)
    options.pop("support", None)  # source-support bands, used by the pipeline
    return build_reranker(options.pop("backend"), **options)


def build_store_from_config(config: PipelineConfig) -> VectorStore:
    """Open the vector-store collection of this config (see ``index_name``)."""
    options = dict(config["vectorstore"])
    return build_vector_store(options.pop("backend"), collection=config.index_name, **options)


def index_signature(config: PipelineConfig) -> dict[str, str]:
    """Settings an index depends on; stored with the index and checked when searching."""
    embedding = config["embedding"]
    signature = {
        "embedding_model": embedding["model_name"],
        "passage_prefix": embedding.get("passage_prefix", ""),
        "fp16": str(bool(embedding.get("fp16", False))),
        "chunks_file": config.chunks_path.as_posix(),
        # Fixed at index creation (Chroma ignores a new value for an existing collection).
        "hnsw_ef_search": str(config["vectorstore"].get("hnsw_ef_search", 100)),
    }
    if embedding.get("revision"):  # only when pinned, so existing indexes keep their names
        signature["embedding_revision"] = embedding["revision"]
    if embedding.get("bf16"):  # only when set, for the same reason
        signature["bf16"] = "True"
    return signature


def index_is_current(config: PipelineConfig) -> bool:
    """True if the index of a config exists, is not empty and matches the config."""
    store = build_store_from_config(config)
    return store.count() > 0 and store.index_metadata() == index_signature(config)


def build_index(config: PipelineConfig, embedder: Embedder | None = None) -> VectorStore:
    """Embed the chunks of a config and (re)create its index.

    Args:
        config: Pipeline config; its chunks file must exist.
        embedder: Already loaded embedder for this config (loaded here if None).

    Returns:
        The filled vector store.
    """
    chunks = load_chunks(config.chunks_path)
    embedder = embedder or build_embedder_from_config(config)
    embeddings = embedder.embed_passages([c.text for c in chunks])
    store = build_store_from_config(config)
    store.reset(metadata=index_signature(config))
    store.add(chunks, embeddings)
    return store


def open_index(config: PipelineConfig) -> VectorStore:
    """Open the vector store of a config and check that it matches the config.

    Raises:
        RuntimeError: If the index is empty or was built with different settings.
    """
    store = build_store_from_config(config)
    label = f"Index '{config.index_name}' of config '{config.name}'"
    if store.count() == 0:
        raise RuntimeError(f"{label} is empty. Run scripts/build_index.py first.")
    if store.index_metadata() != index_signature(config):
        raise RuntimeError(
            f"{label} was built with different settings ({store.index_metadata()}). "
            "Rebuild it with scripts/build_index.py."
        )
    return store


def build_bm25_from_config(config: PipelineConfig) -> BM25Retriever:
    """Build the in-memory BM25 index over the chunks of this config."""
    if not config.chunks_path.is_file():
        raise RuntimeError(f"No chunks at {config.chunks_path}. Run scripts/build_chunks.py first.")
    options = dict(config["retrieval"].get("bm25", {}))
    tokenizer = TurkishTokenizer(
        stemmer=options.pop("stemmer", "prefix"),
        prefix_length=options.pop("prefix_length", 5),
        stopwords=options.pop("stopwords", True),
    )
    return BM25Retriever(load_chunks(config.chunks_path), tokenizer, **options)


def _free_gpu_memory() -> None:
    """Release cached GPU memory after a model was dropped (no-op without torch/CUDA)."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class ModelCache:
    """Keep the most recently used embedder and reranker loaded between configs.

    An experiment matrix builds many retrievers that share models; loading E5 or a reranker takes
    seconds. Only one model of each kind is kept, so that GPU memory stays bounded: a config with
    other settings replaces it.
    """

    def __init__(self) -> None:
        """Start empty."""
        self._embedder: tuple[str, Embedder] | None = None
        self._reranker: tuple[str, Reranker] | None = None

    def embedder(self, config: PipelineConfig) -> Embedder:
        """The embedder of a config, loaded unless the cached one has the same settings."""
        key = digest(config["embedding"])
        if self._embedder is None or self._embedder[0] != key:
            self._embedder = None
            _free_gpu_memory()
            self._embedder = (key, build_embedder_from_config(config))
        return self._embedder[1]

    def reranker(self, config: PipelineConfig) -> Reranker:
        """The reranker of a config, loaded unless the cached one has the same settings."""
        key = digest(config["reranking"])
        if self._reranker is None or self._reranker[0] != key:
            self._reranker = None
            _free_gpu_memory()
            self._reranker = (key, build_reranker_from_config(config))
        return self._reranker[1]


def build_retriever_from_config(
    config: PipelineConfig, models: ModelCache | None = None
) -> Retriever:
    """Create the retriever described in the config.

    The ``retrieval`` section's retriever, re-ranked if ``reranking`` enables it and
    deduplicated if ``retrieval.dedup`` is true.

    Args:
        config: Pipeline config.
        models: Reuse loaded models across calls (experiment matrix); None loads new ones.
    """
    retriever = _build_first_stage(config, models)
    reranking = config.data.get("reranking") or {}
    if reranking.get("enabled", False):
        reranker = models.reranker(config) if models else build_reranker_from_config(config)
        candidates = reranking.get("candidates", 20)
        retriever = RerankingRetriever(retriever, reranker, candidates=candidates)
    if config["retrieval"].get("dedup", False):
        retriever = DedupRetriever(retriever)
    return retriever


def _build_first_stage(config: PipelineConfig, models: ModelCache | None) -> Retriever:
    """Create the retriever described in the ``retrieval`` section."""
    strategy = config["retrieval"]["strategy"]
    if strategy == "bm25":
        return build_bm25_from_config(config)
    if strategy not in ("dense", "hybrid"):
        raise ValueError(
            f"Unknown retrieval strategy '{strategy}'. Available: ['dense', 'bm25', 'hybrid']"
        )
    embedder = models.embedder(config) if models else build_embedder_from_config(config)
    dense = DenseRetriever(embedder, open_index(config))
    if strategy == "dense":
        return dense
    options = config["retrieval"].get("hybrid", {})
    return HybridRetriever(
        dense=dense,
        sparse=build_bm25_from_config(config),
        candidates=options.get("candidates", 20),
        rrf_k=options.get("rrf_k", 60),
    )


def build_llm_from_config(config: PipelineConfig) -> LLM:
    """Create the LLM client described in the ``generation`` section.

    The Ollama server is not started here: it must already be running (``ollama serve`` or the
    Ollama desktop app).
    """
    options = dict(config["generation"])
    backend = options.pop("backend")
    options.pop("system_prompt", None)  # used by the pipeline, not by the LLM client
    options.pop("auto_start", None)  # removed option (D-014), ignored in old saved configs
    return build_llm(backend, **options)


def build_rag_from_config(
    config: PipelineConfig, retriever: Retriever | None = None
) -> RAGPipeline:
    """Create the full question-answering pipeline of a config.

    Args:
        config: Pipeline config.
        retriever: Use this retriever instead of the config's (e.g. none is needed when
            replaying recorded contexts); None builds the config's retriever.
    """
    retrieval = config["retrieval"]
    conversation = config.data.get("conversation", {})
    prompt = config["generation"].get("system_prompt", "default")
    reranking = config.data.get("reranking") or {}
    bands = reranking.get("support") if reranking.get("enabled") else None
    if prompt not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown system prompt '{prompt}'. Available: {sorted(SYSTEM_PROMPTS)}")
    return RAGPipeline(
        retriever=retriever or build_retriever_from_config(config),
        llm=build_llm_from_config(config),
        top_k=retrieval["top_k"],
        min_score=retrieval["min_score"],
        rewrite_followups=conversation.get("rewrite_followups", False),
        max_history_turns=conversation.get("max_history_turns", 0),
        system_prompt=SYSTEM_PROMPTS[prompt],
        support=SupportThresholds(**bands) if bands else None,
    )
