"""LLM client, prompts, citation handling and abstention."""

from typing import Any

from rag_assistant.generation.answer import LLM, Answer, AnswerEvent, RAGPipeline
from rag_assistant.generation.ollama_client import LLMUnavailableError, OllamaClient
from rag_assistant.generation.prompts import Turn
from rag_assistant.generation.transformers_client import TransformersFewShotClient

__all__ = [
    "LLM",
    "Answer",
    "AnswerEvent",
    "LLMUnavailableError",
    "RAGPipeline",
    "Turn",
    "build_llm",
]

LLMS: dict[str, type] = {
    "ollama": OllamaClient,
    "transformers_fewshot": TransformersFewShotClient,  # base models, e.g. Bilge-9B-base (D-032)
}


def build_llm(backend: str, **options: Any) -> LLM:
    """Create the LLM client selected in the config.

    Args:
        backend: Backend name, a key of ``LLMS``.
        **options: Keyword arguments passed to the client constructor.

    Returns:
        An LLM client.

    Raises:
        ValueError: If the backend is unknown.
    """
    try:
        llm_cls = LLMS[backend]
    except KeyError:
        raise ValueError(f"Unknown LLM backend '{backend}'. Available: {sorted(LLMS)}") from None
    return llm_cls(**options)
