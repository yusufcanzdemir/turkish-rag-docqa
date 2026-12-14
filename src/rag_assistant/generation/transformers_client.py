"""Local completion LLM with Hugging Face transformers, prompted few-shot (base models).

Used for Bilge-9B-base (Phase 13, D-032): Ollama's bundled llama.cpp cannot load its GGUF files
(unknown ``bilge`` pre-tokenizer), so the official weights and tokenizer are loaded with
transformers, quantized to 4 bit (NF4, bitsandbytes) to fit next to the other models on an
8 GB GPU (~6.4 GiB).
"""

import logging
import time
from typing import Any

from rag_assistant.generation.fewshot import (
    DEFAULT_STOP,
    EXEMPLAR_SETS,
    build_fewshot_prompt,
    cut_at_stop,
    trim_repetition,
)
from rag_assistant.generation.ollama_client import LLMResponse

logger = logging.getLogger(__name__)


class TransformersFewShotClient:
    """Answer chat-style requests with a base model and a few-shot completion prompt.

    The system message is ignored (a base model does not follow instructions); the user message
    of ``prompts.build_messages`` is wrapped by ``fewshot.build_fewshot_prompt``. Decoding is
    greedy, so answers are deterministic on one machine.

    Args:
        model: Hugging Face model id, e.g. "BILGEM-AI/Bilge-9B-base".
        revision: Pinned commit of the model repository (required for reproducibility).
        quantization: "nf4" (4-bit bitsandbytes) or "none" (bfloat16 weights).
        device: Torch device, e.g. "cuda".
        max_new_tokens: Maximum number of generated tokens.
        repetition_penalty: >1 discourages repeated tokens. HF applies it to the prompt tokens
            too, which penalises copying facts from the context, so the default is off.
        stop: Generation stops at the first of these strings after the answer has started.
        exemplars: Name of the worked-example set (``fewshot.EXEMPLAR_SETS``).
        repetition_window: Stop and cut a loop when the last this many characters already
            occurred in the answer (``fewshot.trim_repetition``); 0 disables it.
        embeddings_on_cpu: Keep the input embedding table (144k x 4096 bf16, 1.1 GiB) in CPU
            memory and look tokens up there. The lookup is exact, so answers are unchanged, and
            prompts of ~4.5k tokens fit on an 8 GB GPU instead of ~3k.
        seed: Random seed (decoding is greedy; set for completeness).
    """

    def __init__(
        self,
        model: str,
        revision: str,
        quantization: str = "nf4",
        device: str = "cuda",
        max_new_tokens: int = 512,
        repetition_penalty: float = 1.0,
        stop: list[str] | tuple[str, ...] = DEFAULT_STOP,
        exemplars: str = "v1",
        repetition_window: int = 0,
        embeddings_on_cpu: bool = False,
        seed: int = 42,
    ) -> None:
        """Load the tokenizer and the (quantized) model."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if quantization not in ("nf4", "none"):
            raise ValueError(f"Unknown quantization '{quantization}'. Available: ['nf4', 'none']")
        if exemplars not in EXEMPLAR_SETS:
            raise ValueError(f"Unknown exemplars '{exemplars}'. Available: {sorted(EXEMPLAR_SETS)}")
        torch.manual_seed(seed)
        self.model_name = model
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.stop = tuple(stop)
        self.exemplars = EXEMPLAR_SETS[exemplars]
        self.repetition_window = repetition_window
        self._torch = torch

        options: dict[str, Any] = {"revision": revision, "device_map": device}
        if quantization == "nf4":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        else:
            options["dtype"] = torch.bfloat16
        start = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model, **options).eval()
        if embeddings_on_cpu:
            if self.model.config.tie_word_embeddings:  # the table is also the output layer
                raise ValueError("embeddings_on_cpu needs untied input/output embeddings")
            inner = self.model.get_decoder()
            inner.embed_tokens = _cpu_embedding(inner.embed_tokens, device)
            torch.cuda.empty_cache()
        logger.info("Loaded %s (%s) in %.0f s", model, quantization, time.perf_counter() - start)

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Answer the last user message (an answer request) with a few-shot completion.

        Raises:
            ValueError: If the request is not an answer request (see ``build_fewshot_prompt``).
        """
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        prompt = build_fewshot_prompt(user, self.exemplars)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[1]

        start = time.perf_counter()
        with self._torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=self.repetition_penalty,
                stopping_criteria=[
                    _StopAfterStart(
                        self.tokenizer, prompt_tokens, self.stop, self.repetition_window
                    )
                ],
                pad_token_id=self.tokenizer.pad_token_id,
            )
        seconds = time.perf_counter() - start

        new_tokens = output[0, prompt_tokens:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        text, stopped = cut_at_stop(raw, self.stop)
        text, looped = trim_repetition(text, self.repetition_window)
        if looped:
            logger.info("Cut a repetition loop after %d characters", len(text))
        stopped = stopped or looped
        ended = stopped or (
            len(new_tokens) > 0 and int(new_tokens[-1]) == self.tokenizer.eos_token_id
        )
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=len(new_tokens),
            total_seconds=seconds,
            truncated=not ended and len(new_tokens) >= self.max_new_tokens,
        )


class _StopAfterStart:
    """Stopping criterion: a stop string after the answer start, or a repetition loop."""

    def __init__(
        self, tokenizer: Any, prompt_tokens: int, stop: tuple[str, ...], repetition_window: int
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_tokens = prompt_tokens
        self.stop = stop
        self.repetition_window = repetition_window

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        import torch

        text = self.tokenizer.decode(input_ids[0, self.prompt_tokens :], skip_special_tokens=True)
        answer, done = cut_at_stop(text, self.stop)
        done = done or trim_repetition(answer, self.repetition_window)[1]
        # One flag per sequence, as transformers expects (batch size is 1 here).
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)


def _cpu_embedding(embedding: Any, device: str) -> Any:
    """Replace an embedding layer by a lookup in a CPU copy of its table.

    The table is kept out of the module's parameters, so ``model.device`` (used by ``generate``
    to place its tensors) stays the GPU. The original layer's accelerate hook is not kept.
    """
    import torch

    table = embedding.weight.detach().to("cpu")
    padding_idx = embedding.padding_idx

    class CpuEmbedding(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._table = (table,)  # a tuple, so that it is not registered as a parameter

        def forward(self, input_ids: Any) -> Any:
            vectors = torch.nn.functional.embedding(input_ids.cpu(), self._table[0], padding_idx)
            return vectors.to(device)

    return CpuEmbedding()
