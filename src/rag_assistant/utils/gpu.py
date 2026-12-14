"""GPU memory helpers shared by the pipeline, the API and the upload processing."""

import gc
import sys

GPU_MEMORY_MESSAGE = (
    "GPU belleği yetmedi. GPU'yu başka bir model kullanıyor olabilir (ör. değerlendirmede "
    "kullanılan qwen3.5:9b birkaç dakika bellekte kalır). `ollama ps` ile kontrol edip biraz "
    "sonra tekrar deneyin."
)


def is_gpu_out_of_memory(exc: BaseException) -> bool:
    """True for PyTorch's CUDA out-of-memory error.

    Checked by name and message so that this module does not import torch: the error class is
    ``torch.OutOfMemoryError`` (``torch.cuda.OutOfMemoryError`` in older versions), a subclass
    of ``RuntimeError``, and its message starts with "CUDA out of memory".
    """
    return type(exc).__name__ == "OutOfMemoryError" or "CUDA out of memory" in str(exc)


def free_gpu_memory() -> None:
    """Release cached GPU memory (no-op without torch or CUDA)."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
