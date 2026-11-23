# src/timing.py — High-Precision Timing Decorator & Context Manager for Train & Inference Benchmarking
import os
import time
import functools
import pandas as pd

try:
    import torch
except ImportError:
    torch = None

TIMING_LOG_CSV = os.path.join("reports", "runtime_benchmarks.csv")


def _sync_device():
    """Synchronizes CUDA device if available to ensure accurate GPU timing."""
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def measure_time(
    stage: str = "train",
    model_name: str | None = None,
    return_duration: bool = False,
    log_to_csv: bool = False,
    n_samples: int | None = None,
):
    """
    Decorator to measure execution duration (in seconds and milliseconds) for training or inference.

    Usage:
        @measure_time(stage="train", model_name="LightGBM", log_to_csv=True)
        def train_model(X, y):
            ...

        # Or with return_duration=True to capture (result, elapsed_seconds):
        @measure_time(stage="inference", return_duration=True)
        def predict_model(model, X_test):
            return model.predict(X_test)
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            label = model_name or kwargs.get("model_name") or func.__qualname__
            sample_count = n_samples or kwargs.get("n_samples")

            _sync_device()
            t_start = time.perf_counter()

            result = func(*args, **kwargs)

            _sync_device()
            elapsed_sec = time.perf_counter() - t_start
            elapsed_ms = elapsed_sec * 1000.0

            ms_per_sample = (elapsed_ms / sample_count) if (sample_count and sample_count > 0) else None
            latency_str = f" | Latency: {ms_per_sample:.4f} ms/sample" if ms_per_sample is not None else ""

            print(
                f"[TIME] {label:<24} | Stage: {stage:<10} | "
                f"Duration: {elapsed_sec:.4f}s ({elapsed_ms:.2f} ms){latency_str}"
            )

            if log_to_csv:
                _upsert_timing_log(
                    model_name=label,
                    stage=stage,
                    duration_sec=round(elapsed_sec, 6),
                    duration_ms=round(elapsed_ms, 3),
                    n_samples=sample_count,
                    ms_per_sample=round(ms_per_sample, 6) if ms_per_sample is not None else None,
                )

            if return_duration:
                return result, round(elapsed_sec, 6)
            return result

        return wrapper
    return decorator


class Timer:
    """Context manager alternative for inline timing blocks."""

    def __init__(self, label: str, stage: str = "train"):
        self.label = label
        self.stage = stage
        self.elapsed_sec = 0.0

    def __enter__(self):
        _sync_device()
        self.t_start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _sync_device()
        self.elapsed_sec = time.perf_counter() - self.t_start
        print(
            f"[TIME] {self.label:<24} | Stage: {self.stage:<10} | "
            f"Duration: {self.elapsed_sec:.4f}s ({self.elapsed_sec * 1000.0:.2f} ms)"
        )


def _upsert_timing_log(
    model_name: str,
    stage: str,
    duration_sec: float,
    duration_ms: float,
    n_samples: int | None = None,
    ms_per_sample: float | None = None,
):
    os.makedirs("reports", exist_ok=True)
    row = {
        "Model": model_name,
        "Stage": stage,
        "Duration (s)": duration_sec,
        "Duration (ms)": duration_ms,
        "Samples": n_samples if n_samples is not None else "",
        "Latency (ms/sample)": ms_per_sample if ms_per_sample is not None else "",
    }
    if os.path.exists(TIMING_LOG_CSV):
        df = pd.read_csv(TIMING_LOG_CSV)
        df = df[~((df["Model"] == model_name) & (df["Stage"] == stage))]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df.to_csv(TIMING_LOG_CSV, index=False)


if __name__ == "__main__":
    @measure_time(stage="train", model_name="DummyBaseline", return_duration=True)
    def dummy_train():
        time.sleep(0.05)
        return "trained_model"

    @measure_time(stage="inference", model_name="DummyBaseline", return_duration=True, n_samples=100)
    def dummy_infer():
        time.sleep(0.01)
        return [0.0] * 100

    _, t_tr = dummy_train()
    _, t_inf = dummy_infer()
    print(f"Returned durations -> train: {t_tr}s | inference: {t_inf}s")