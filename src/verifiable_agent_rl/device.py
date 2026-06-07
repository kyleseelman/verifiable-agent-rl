"""Device selection with automatic CPU fallback."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def cuda_works() -> bool:
    """Return True if CUDA matrix ops work on this machine."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        a = torch.randn(4, 4, device="cuda")
        _ = a @ a
        torch.cuda.synchronize()
        return True
    except Exception as exc:
        logger.warning("CUDA unavailable, falling back to CPU: %s", exc)
        return False


def resolve_device(cfg: dict) -> str:
    """Resolve device from config: auto | cuda | cpu."""
    requested = cfg.get("model", {}).get("device", "auto")
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not cuda_works():
            logger.warning("CUDA requested but not working; using CPU")
            return "cpu"
        return "cuda"
    return "cuda" if cuda_works() else "cpu"


def model_dtype(cfg: dict, device: str) -> str:
    if device == "cpu":
        return "float32"
    return cfg.get("model", {}).get("dtype", "bfloat16")


def use_bf16(cfg: dict, device: str) -> bool:
    if device == "cpu":
        return False
    return cfg.get("training", {}).get("bf16", True)
