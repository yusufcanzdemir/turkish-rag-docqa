"""Cross-encoder rerankers loaded with sentence-transformers."""

import logging

from rag_assistant.utils.device import resolve_device

logger = logging.getLogger(__name__)

# Imported on first use (slow import, see embedding.sentence_transformer). Tests replace this.
CrossEncoder = None


def _model_class():
    global CrossEncoder
    if CrossEncoder is None:
        from sentence_transformers import CrossEncoder as ModelClass

        CrossEncoder = ModelClass
    return CrossEncoder


class CrossEncoderReranker:
    """Score (query, passage) pairs with a cross-encoder.

    Works with classic encoder rerankers (e.g. BAAI/bge-reranker-v2-m3, one relevance logit) and
    with LLM rerankers that sentence-transformers wraps as cross-encoders (e.g.
    Qwen/Qwen3-Reranker-0.6B, logit of "yes" minus logit of "no"). Scores are passed through a
    sigmoid in both cases, so they are on the same 0..1 scale.

    Args:
        model_name: Hugging Face model id.
        revision: Commit hash of the model repository (pinned for reproducibility).
        device: "cuda", "mps", "cpu" or "auto" (see ``utils.device.resolve_device``).
        batch_size: Pairs scored per forward pass.
        max_length: Max tokens per (query, passage) pair; longer pairs are truncated.
        fp16: Run the model in half precision on CUDA (ignored on CPU).
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 512,
        fp16: bool = False,
    ) -> None:
        """Load the model."""
        import torch

        device = resolve_device(device)

        self.model_name = model_name
        self.batch_size = batch_size
        self.fp16 = fp16 and device == "cuda"
        model_kwargs = {"dtype": torch.float16} if self.fp16 else {}
        self.model = _model_class()(
            model_name,
            revision=revision,
            device=device,
            max_length=max_length,
            model_kwargs=model_kwargs,
        )
        logger.info(
            "Loaded reranker %s@%s on %s (max_length=%d, fp16=%s)",
            model_name,
            (revision or "main")[:7],
            device,
            max_length,
            self.fp16,
        )

    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return one relevance score per passage (sigmoid of the model output, 0..1)."""
        if not passages:
            return []
        import torch

        scores = self.model.predict(
            [(query, passage) for passage in passages],
            batch_size=self.batch_size,
            activation_fn=torch.nn.Sigmoid(),
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(s) for s in scores]
