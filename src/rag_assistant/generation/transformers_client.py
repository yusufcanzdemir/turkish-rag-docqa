"""Local completion LLM with Hugging Face transformers, prompted few-shot (base models).

Used for Bilge-9B-base (Phase 13, D-032): Ollama's bundled llama.cpp cannot load its GGUF files
(unknown ``bilge`` pre-tokenizer), so the official weights and tokenizer are loaded with
transformers, quantized to 4 bit (NF4, bitsandbytes) to fit next to the other models on an
8 GB GPU (~6.4 GiB).
"""

import logging
import time
from typing import Any

from rag_assistant.generation.fewshot import DEFAULT_STOP, build_fewshot_prompt, cut_at_stop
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
        seed: int = 42,
    ) -> None:
        """Load the tokenizer and the (quantized) model."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if quantization not in ("nf4", "none"):
            raise ValueError(f"Unknown quantization '{quantization}'. Available: ['nf4', 'none']")
        torch.manual_seed(seed)
        self.model_name = model
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.stop = tuple(stop)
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
        logger.info("Loaded %s (%s) in %.0f s", model, quantization, time.perf_counter() - start)

    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Answer the last user message (an answer request) with a few-shot completion.

        Raises:
            ValueError: If the request is not an answer request (see ``build_fewshot_prompt``).
        """
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        prompt = build_fewshot_prompt(user)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[1]

        start = time.perf_counter()
        with self._torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                repetition_penalty=self.repetition_penalty,
                stopping_criteria=[_StopAfterStart(self.tokenizer, prompt_tokens, self.stop)],
                pad_token_id=self.tokenizer.pad_token_id,
            )
        seconds = time.perf_counter() - start

        new_tokens = output[0, prompt_tokens:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        text, stopped = cut_at_stop(raw, self.stop)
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
    """Stopping criterion: a stop string appears after the (whitespace-stripped) answer start."""

    def __init__(self, tokenizer: Any, prompt_tokens: int, stop: tuple[str, ...]) -> None:
        self.tokenizer = tokenizer
        self.prompt_tokens = prompt_tokens
        self.stop = stop

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        import torch

        text = self.tokenizer.decode(input_ids[0, self.prompt_tokens :], skip_special_tokens=True)
        done = cut_at_stop(text, self.stop)[1]
        # One flag per sequence, as transformers expects (batch size is 1 here).
        return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)
