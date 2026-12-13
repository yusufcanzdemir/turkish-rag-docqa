"""Embedding models loaded with sentence-transformers."""

import logging
import re

import numpy as np

logger = logging.getLogger(__name__)

# torch and sentence-transformers take ~15 s to import; they are imported when the first model
# is loaded, so that importing the package (e.g. the web server) stays fast. Tests replace this.
SentenceTransformer = None


def _model_class():
    global SentenceTransformer
    if SentenceTransformer is None:
        from sentence_transformers import SentenceTransformer as ModelClass

        _accept_legacy_normalize_config()
        SentenceTransformer = ModelClass
    return SentenceTransformer


# Config keys written by sentence-transformers < 6 that 6.x module constructors no longer accept.
# {"normalize_embeddings": true} in 2_Normalize/config.json (e.g. Bilge-embedding-1B) only
# restates what Normalize always does, so dropping it changes nothing.
_LEGACY_NORMALIZE_KEYS = ("normalize_embeddings",)


def drop_legacy_normalize_keys(config: dict) -> dict:
    """Return a Normalize module config without keys that sentence-transformers 6 rejects."""
    return {k: v for k, v in config.items() if k not in _LEGACY_NORMALIZE_KEYS}


def _accept_legacy_normalize_config() -> None:
    """Let sentence-transformers 6 load Normalize configs saved by older versions (idempotent)."""
    from sentence_transformers.base.modules.normalize import Normalize

    if getattr(Normalize, "_rag_assistant_patched", False):
        return
    original = Normalize.load_config.__func__

    def load_config(cls, *args, **kwargs):
        return drop_legacy_normalize_keys(original(cls, *args, **kwargs))

    Normalize.load_config = classmethod(load_config)
    Normalize._rag_assistant_patched = True


# Model-card requirements that are easy to forget (CLAUDE.md: always check the model card).
# E5 v1/v2 models need "query: " and "passage: "; instruction-tuned models need a task
# description in front of every query and nothing in front of passages.
_E5_WITH_PREFIXES = re.compile(r"multilingual-e5-(small|base|large)$")
_INSTRUCT = re.compile(r"e5-large-instruct|turkish-e5-large|Qwen3-Embedding", re.IGNORECASE)
# Bilge-embedding uses a Turkish instruction ("Yönerge: ...\nSorgu: ") for queries and a single
# space for documents (config_sentence_transformers.json of the model).
_BILGE = re.compile(r"Bilge-embedding", re.IGNORECASE)


class SentenceTransformerEmbedder:
    """Wrap a sentence-transformers model with model-specific text prefixes.

    Some models require prefixes, e.g. the E5 family: "query: " for questions and
    "passage: " for documents, or an "Instruct: <task>" line before "Query: " for
    instruction-tuned models (see the model card). They are added here so that callers
    cannot forget them.

    Args:
        model_name: Hugging Face model id.
        revision: Commit hash of the model repository (pinned for reproducibility).
        query_prefix: Text prepended to every query.
        passage_prefix: Text prepended to every passage.
        device: "cuda", "cpu" or "auto" (CUDA if available).
        batch_size: Number of texts encoded per forward pass.
        fp16: Run the model in half precision on CUDA (ignored on CPU). Measured on E5-large:
            3.3x faster, cosine similarity to fp32 vectors >= 0.9997.
        bf16: Run the model in bfloat16 on CUDA (ignored on CPU), for models trained in bf16
            (Bilge-embedding-1B: fp16 vectors only reach cosine >= 0.9964 to bf16 ones).
        trust_remote_code: Run the Python code shipped with the model repository. Requires a
            pinned ``revision``, so that only the code that was reviewed is ever executed.

    Raises:
        ValueError: If a model is configured without the prefixes its model card requires,
            with both ``fp16`` and ``bf16``, or with remote code but no pinned revision.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        query_prefix: str = "",
        passage_prefix: str = "",
        device: str = "auto",
        batch_size: int = 32,
        fp16: bool = False,
        bf16: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        """Load the model."""
        if _E5_WITH_PREFIXES.search(model_name) and not (query_prefix and passage_prefix):
            raise ValueError(f"{model_name} requires 'query: ' / 'passage: ' prefixes")
        if _INSTRUCT.search(model_name) and not query_prefix.startswith("Instruct:"):
            raise ValueError(f"{model_name} requires an 'Instruct: ...' query prefix")
        if _BILGE.search(model_name) and not query_prefix.startswith("Yönerge:"):
            raise ValueError(f"{model_name} requires a 'Yönerge: ...' query prefix")
        if fp16 and bf16:
            raise ValueError("Choose either fp16 or bf16, not both")
        if trust_remote_code and not revision:
            raise ValueError(f"{model_name}: trust_remote_code needs a pinned revision")
        if device == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        self.fp16 = fp16 and device == "cuda"
        self.bf16 = bf16 and device == "cuda"
        # Loading the weights directly in half precision is faster than converting afterwards.
        model_kwargs = {}
        if self.fp16 or self.bf16:
            import torch

            model_kwargs["dtype"] = torch.float16 if self.fp16 else torch.bfloat16
        kwargs = {"device": device, "revision": revision, "model_kwargs": model_kwargs}
        if trust_remote_code:
            kwargs["trust_remote_code"] = True
        # Use the local Hugging Face cache without asking the Hub first (E5-large: 8 s instead
        # of 11 s); download only if the model is not cached yet.
        try:
            self.model = _model_class()(model_name, local_files_only=True, **kwargs)
        except OSError:
            logger.info("%s is not in the local cache; downloading it", model_name)
            self.model = _model_class()(model_name, **kwargs)
        logger.info(
            "Loaded %s on %s (dim=%d, fp16=%s, bf16=%s)",
            model_name,
            device,
            self.dimension,
            self.fp16,
            self.bf16,
        )

    @property
    def dimension(self) -> int:
        """Length of the embedding vectors."""
        return self.model.get_embedding_dimension()

    @property
    def max_seq_length(self) -> int:
        """Maximum number of tokens; longer inputs are truncated."""
        return self.model.max_seq_length

    def count_tokens(self, texts: list[str], as_passages: bool = True) -> list[int]:
        """Count tokens per text as the model sees them (prefix included, no truncation)."""
        prefix = self.passage_prefix if as_passages else self.query_prefix
        encoded = self.model.tokenizer([prefix + t for t in texts], add_special_tokens=True)
        return [len(ids) for ids in encoded["input_ids"]]

    def _encode(self, texts: list[str], prefix: str, show_progress: bool) -> np.ndarray:
        return self.model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        """Embed search queries (with the query prefix)."""
        return self._encode(texts, self.query_prefix, show_progress=False)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed passages (with the passage prefix)."""
        return self._encode(texts, self.passage_prefix, show_progress=len(texts) > 100)
