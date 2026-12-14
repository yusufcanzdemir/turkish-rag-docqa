"""Choosing the torch device for the embedding and re-ranking models."""


def resolve_device(device: str = "auto") -> str:
    """Turn ``"auto"`` into the best available device; other values are returned unchanged.

    Order: CUDA (NVIDIA GPU), MPS (Apple silicon GPU), CPU. Half precision (``fp16``/``bf16``)
    stays CUDA-only in the model wrappers: on MPS and CPU the models run in float32.

    Args:
        device: "auto", or an explicit torch device such as "cuda", "mps" or "cpu".
    """
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"
