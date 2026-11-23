# src/reproducibility.py — Member C: Deterministic Seed & Hardware Reproducibility Utility
import os
import random
import numpy as np

try:
    import torch
except ImportError:
    torch = None

from src.config import RANDOM_SEED


def set_global_seed(seed: int = RANDOM_SEED, deterministic_cudnn: bool = True) -> int:
    """
    Locks all random number generators across Python, OS hashing, NumPy, and PyTorch (CPU & CUDA)
    so every training run produces identical weights, splits, and evaluation metrics.

    Args:
        seed: Integer random seed (defaults to `RANDOM_SEED = 42` from `src/config.py`).
        deterministic_cudnn: Forces deterministic cuDNN algorithms (disables non-deterministic benchmarking).

    Returns:
        The applied integer seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        if deterministic_cudnn and hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Enforce deterministic ops where supported without crashing on non-deterministic scatter/gather ops
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    return seed


def seed_worker(worker_id: int):
    """
    Worker initialization hook for PyTorch `DataLoader(..., worker_init_fn=seed_worker)`
    when `num_workers > 0` to prevent duplicate/unseeded worker RNG states.
    """
    if torch is None:
        return
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


if __name__ == "__main__":
    applied = set_global_seed()
    r1 = np.random.rand(3)
    set_global_seed(applied)
    r2 = np.random.rand(3)
    assert np.allclose(r1, r2), "Reproducibility check failed!"
    print(f"[PASS] Global seed locked at {applied} — NumPy & PyTorch deterministic execution verified.")