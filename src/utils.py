"""Shared reproducibility, seeding, and device utilities."""

import os
import random
import numpy as np
import torch


def resolve_device(device_cfg: str = "auto") -> str:
    """Resolve config device string ('auto', 'cpu', 'cuda', 'cuda:0') to a Sionna/PyTorch-compatible device."""
    dev = (device_cfg or "auto").strip().lower()
    if dev == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda:"):
        if not torch.cuda.is_available():
            return "cpu"
        return dev
    return "cpu"


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set Python, NumPy, PyTorch, and Sionna seeds with optional deterministic CUDA flags."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import sionna.phy
        sionna.phy.config.seed = seed
    except ImportError:
        pass
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
