"""One call that makes every random number generator in the project repeatable.

Usage (first cell of every notebook / top of every script):
    from src.seeds import set_seed
    set_seed(42)

Smoke test (Setup step 6): `python -m src.seeds` prints a fingerprint.
Both team members must get the identical fingerprint.
"""
import os
import random

import numpy as np

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy and PyTorch, and put cuDNN in deterministic mode."""
    # Python's hash() randomisation: only fully effective for *child* processes
    # (e.g. DataLoader workers); the current interpreter already chose its hash seed.
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:  # lets data-only scripts run even without torch
        return
    torch.manual_seed(seed)           # CPU generator
    torch.cuda.manual_seed_all(seed)  # every GPU (no-op on a CPU runtime)
    # cuDNN picks the fastest convolution algorithm per run; some are
    # non-deterministic. These two lines trade a little speed for repeatability.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fingerprint(seed: int = DEFAULT_SEED) -> str:
    """Draw a few numbers from each generator after seeding; equal strings = equal setup."""
    set_seed(seed)
    parts = [f"python={random.random():.10f}", f"numpy={np.random.rand():.10f}"]
    try:
        import torch
        parts.append(f"torch={torch.rand(1).item():.10f}")
    except ImportError:
        parts.append("torch=not-installed")
    return " ".join(parts)


if __name__ == "__main__":
    print("seed fingerprint:", fingerprint())
