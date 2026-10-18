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

        SentenceTransformer = ModelClass
    return SentenceTransformer


# Model-card requirements that are easy to forget (CLAUDE.md: always check the model card).
# E5 v1/v2 models need "query: " and "passage: "; instruction-tuned models need a task
# description in front of every query and nothing in front of passages.
_E5_WITH_PREFIXES = re.compile(r"multilingual-e5-(small|base|large)$")
_INSTRUCT = re.compile(r"e5-large-instruct|turkish-e5-large|Qwen3-Embedding", re.IGNORECASE)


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

    Raises:
        ValueError: If a model is configured without the prefixes its model card requires.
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
    ) -> None:
        """Load the model."""
        if _E5_WITH_PREFIXES.search(model_name) and not (query_prefix and passage_prefix):
            raise ValueError(f"{model_name} requires 'query: ' / 'passage: ' prefixes")
        if _INSTRUCT.search(model_name) and not query_prefix.startswith("Instruct:"):
            raise ValueError(f"{model_name} requires an 'Instruct: ...' query prefix")
        if device == "auto":
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        self.fp16 = fp16 and device == "cuda"
        # Loading the weights directly in fp16 is faster than loading fp32 and calling .half().
        model_kwargs = {}
        if self.fp16:
            import torch

            model_kwargs["dtype"] = torch.float16
        kwargs = {"device": device, "revision": revision, "model_kwargs": model_kwargs}
        # Use the local Hugging Face cache without asking the Hub first (E5-large: 8 s instead
        # of 11 s); download only if the model is not cached yet.
        try:
            self.model = _model_class()(model_name, local_files_only=True, **kwargs)
        except OSError:
            logger.info("%s is not in the local cache; downloading it", model_name)
            self.model = _model_class()(model_name, **kwargs)
        logger.info(
            "Loaded %s on %s (dim=%d, fp16=%s)", model_name, device, self.dimension, self.fp16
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
