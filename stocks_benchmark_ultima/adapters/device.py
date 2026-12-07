"""Shared device selection for optional PyTorch model adapters."""

from importlib import import_module
import re


def resolve_device(device: str = "auto") -> str:
    """Resolve `auto` to CUDA or CPU without importing torch for explicit devices.

    Explicit devices are left to the model SDK to validate. No model-loading
    error, including CUDA out-of-memory, triggers a silent CPU fallback.
    """
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device: expected a non-empty device string")
    if device != "auto":
        if device != "cpu" and re.fullmatch(r"cuda(?::[0-9]+)?", device) is None:
            raise ValueError("device: expected cpu, cuda, cuda:N, or auto")
        return device
    torch = import_module("torch")
    return "cuda" if torch.cuda.is_available() else "cpu"
