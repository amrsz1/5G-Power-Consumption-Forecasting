# src/metrics.py — Unified Evaluation Metrics (MAE, RMSE, sMAPE, R²) & Leaderboard Logger
import os
import numpy as np
import pandas as pd

LEADERBOARD_CSV = os.path.join("reports", "model_leaderboard.csv")
LEADERBOARD_MD = os.path.join("reports", "model_leaderboard.md")


def _to_numpy(arr) -> np.ndarray:
    """Safely converts numpy arrays, pandas Series/DataFrames, or PyTorch tensors to float64 numpy array."""
    if hasattr(arr, "detach"):  # PyTorch Tensor
        arr = arr.detach().cpu().numpy()
    elif hasattr(arr, "to_numpy"):  # Pandas Series / DataFrame
        arr = arr.to_numpy()
    return np.asarray(arr, dtype=np.float64)


def evaluate(y_true, y_pred, eps: float = 1e-8) -> dict[str, float]:
    """
    Unified evaluation function shared across ALL models (Baselines, ML, Deep Learning).
    Computes MAE, RMSE, sMAPE (%), and R² on unscaled original units (kWh).

    Args:
        y_true: Ground-truth array-like of shape (N,) or (samples, 24).
        y_pred: Predicted array-like of identical shape to y_true.
        eps: Small constant to prevent zero-division in sMAPE.

    Returns:
        dict with keys: {'MAE', 'RMSE', 'sMAPE', 'R2'}
    """
    yt = _to_numpy(y_true).ravel()
    yp = _to_numpy(y_pred).ravel()

    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch in evaluate(): y_true {yt.shape} vs y_pred {yp.shape}")

    # Filter out any residual NaNs defensively
    valid_mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[valid_mask]
    yp = yp[valid_mask]

    errors = yt - yp
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    # Symmetric Mean Absolute Percentage Error (0% to 200%)
    denominator = (np.abs(yt) + np.abs(yp)) / 2.0 + eps
    smape = float(np.mean(abs_errors / denominator) * 100.0)

    # Coefficient of Determination (R²)
    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    r2 = float(1.0 - (ss_res / (ss_tot + eps)))

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "sMAPE": round(smape, 4),
        "R2": round(r2, 4),
    }


def evaluate_per_horizon(y_true_2d, y_pred_2d) -> pd.DataFrame:
    """
    Evaluates multi-step 24-hour forecasts step-by-step (h = 1 .. 24)
    to inspect error growth across the forecast horizon.
    """
    yt = _to_numpy(y_true_2d)
    yp = _to_numpy(y_pred_2d)

    if yt.ndim != 2 or yp.ndim != 2 or yt.shape != yp.shape:
        raise ValueError(f"Expected 2D arrays (samples, horizon), got {yt.shape} and {yp.shape}")

    rows = []
    for h in range(yt.shape[1]):
        m = evaluate(yt[:, h], yp[:, h])
        m["horizon_hour"] = h + 1
        rows.append(m)

    cols = ["horizon_hour", "MAE", "RMSE", "sMAPE", "R2"]
    return pd.DataFrame(rows)[cols]


def log_model_results(
    model_name: str,
    split_name: str,
    y_true,
    y_pred,
    notes: str = "",
) -> dict[str, float]:
    """
    Evaluates predictions using `evaluate()` and upserts the score into
    `reports/model_leaderboard.csv` and `reports/model_leaderboard.md`.
    """
    os.makedirs("reports", exist_ok=True)
    scores = evaluate(y_true, y_pred)

    row = {
        "Model": model_name,
        "Split": split_name,
        "MAE": scores["MAE"],
        "RMSE": scores["RMSE"],
        "sMAPE (%)": scores["sMAPE"],
        "R2": scores["R2"],
        "Notes": notes,
    }

    if os.path.exists(LEADERBOARD_CSV):
        lb = pd.read_csv(LEADERBOARD_CSV)
        # Replace previous entry for same (Model, Split) if re-run
        lb = lb[~((lb["Model"] == model_name) & (lb["Split"] == split_name))]
        lb = pd.concat([lb, pd.DataFrame([row])], ignore_index=True)
    else:
        lb = pd.DataFrame([row])

    lb = lb.sort_values(["Split", "RMSE"], ascending=[True, True]).reset_index(drop=True)
    lb.to_csv(LEADERBOARD_CSV, index=False)

    with open(LEADERBOARD_MD, "w", encoding="utf-8") as f:
        f.write("# 5G Power Consumption Forecasting — Unified Model Leaderboard\n\n")
        f.write(lb.to_markdown(index=False))
        f.write("\n")

    print(
        f"[EVAL] {model_name:<22} | Split: {split_name:<15} | "
        f"MAE: {scores['MAE']:.4f} | RMSE: {scores['RMSE']:.4f} | "
        f"sMAPE: {scores['sMAPE']:.2f}% | R2: {scores['R2']:.4f}"
    )
    return scores


if __name__ == "__main__":
    # Quick sanity self-test
    rng = np.random.default_rng(42)
    y_t = rng.uniform(10.0, 50.0, size=(100, 24))
    y_p = y_t + rng.normal(0.0, 1.5, size=(100, 24))
    res = evaluate(y_t, y_p)
    print("Self-Test Output:", res)