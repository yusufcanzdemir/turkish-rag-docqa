"""Client for a local Ollama server (REST API, no extra dependency besides httpx)."""

from dataclasses import dataclass
from typing import Any

import httpx

_NANOSECONDS = 1e9


@dataclass(frozen=True)
class LLMResponse:
    """Text produced by the LLM together with usage and timing information.

    Attributes:
        text: Generated message content.
        prompt_tokens: Tokens in the prompt as counted by the server.
        completion_tokens: Generated tokens.
        total_seconds: Server-side total time (model load + prompt + generation).
        truncated: True if generation stopped at ``num_predict`` (answer cut off).
    """

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_seconds: float
    truncated: bool = False


class LLMUnavailableError(RuntimeError):
    """The LLM server is not reachable or answered with an error.

    A ``RuntimeError`` subclass, so callers that catch ``RuntimeError`` keep working; the API
    uses the subclass to tell an unreachable LLM apart from other errors (e.g. GPU memory).
    """


class OllamaClient:
    """Call ``POST /api/chat`` of a local Ollama server.

    Generation is deterministic by default (temperature 0, fixed seed) so that
    experiments are reproducible. Thinking is disabled because, in the Phase 0
    smoke test, ``qwen3.5:4b`` used its whole context for reasoning (D-004).

    Args:
        model: Ollama model tag, e.g. "qwen3.5:4b".
        host: Server URL.
        temperature: Sampling temperature.
        seed: Random seed.
        num_ctx: Context window in tokens (prompt + answer).
        num_predict: Maximum number of generated tokens.
        think: Enable the model's thinking mode.
        keep_alive: How long Ollama keeps the model in memory after a request
            (default 5 minutes on the server; reloading takes ~8 s).
        timeout: Request timeout in seconds.
        transport: Optional httpx transport, used by tests.
    """

    def __init__(
        self,
        model: str,
        host: str = "http://127.0.0.1:11434",
        temperature: float = 0.0,
        seed: int = 42,
        num_ctx: int = 8192,
        num_predict: int = 512,
        think: bool = False,
        keep_alive: str = "30m",
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Store generation settings and open an HTTP client."""
        self.model = model
        self.host = host.rstrip("/")
        self.think = think
        self.keep_alive = keep_alive
        self.options = {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        self._http = httpx.Client(base_url=self.host, timeout=timeout, transport=transport)

    def chat(
        self, messages: list[dict[str, str]], format: dict[str, Any] | None = None
    ) -> LLMResponse:
        """Send a chat request and return the complete (non-streamed) answer.

        Args:
            messages: Chat messages with "role" and "content".
            format: Optional JSON schema; the server constrains the output to match it.

        Returns:
            The model's answer.

        Raises:
            LLMUnavailableError: If the server is not reachable or returns an error.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": self.options,
        }
        if format is not None:
            payload["format"] = format
        try:
            response = self._http.post("/api/chat", json=payload)
        except httpx.ConnectError as exc:
            raise LLMUnavailableError(
                f"Ollama is not reachable at {self.host}. Start it with `ollama serve`."
            ) from exc
        if response.status_code != httpx.codes.OK:
            raise LLMUnavailableError(f"Ollama error {response.status_code}: {response.text}")

        data = response.json()
        return LLMResponse(
            text=data["message"]["content"],
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            total_seconds=data.get("total_duration", 0) / _NANOSECONDS,
            truncated=data.get("done_reason") == "length",
        )


def loaded_models(host: str) -> list[dict]:
    """Models currently in memory (``GET /api/ps``), with ``size`` and ``size_vram`` in bytes."""
    response = httpx.get(f"{host.rstrip('/')}/api/ps", timeout=5)
    response.raise_for_status()
    return response.json().get("models", [])


def unload_model(host: str, model: str) -> None:
    """Free the memory of a loaded model (a request with ``keep_alive: 0``)."""
    httpx.post(
        f"{host.rstrip('/')}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30
    ).raise_for_status()
