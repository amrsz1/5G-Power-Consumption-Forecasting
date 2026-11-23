# src/metrics.py — Standardized Evaluation Metrics & Seasonal Naive Baseline
import numpy as np


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error across all samples and forecast horizons."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error across all samples and forecast horizons."""
    return float(np.mean(np.abs(y_true - y_pred)))


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Symmetric Mean Absolute Percentage Error (%)."""
    numerator = 2.0 * np.abs(y_true - y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred) + eps
    return float(100.0 * np.mean(numerator / denominator))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model") -> dict:
    """Compute and print all agreed project metrics in a standardized dictionary."""
    results = {
        "Model": model_name,
        "RMSE": round(compute_rmse(y_true, y_pred), 4),
        "MAE": round(compute_mae(y_true, y_pred), 4),
        "sMAPE (%)": round(compute_smape(y_true, y_pred), 4),
    }
    print(f"[{model_name}] RMSE: {results['RMSE']} | MAE: {results['MAE']} | sMAPE: {results['sMAPE (%)']}%")
    return results


def seasonal_naive_24h_baseline(X_energy_history: np.ndarray, horizon: int = 24) -> np.ndarray:
    """
    Seasonal Naive Baseline (24-hour persistence).
    Parameters:
        X_energy_history: Array of shape (Batch_Size, Input_Window) containing historical Energy values
                          (must have Input_Window >= 24, e.g., 48 hours).
        horizon: Forecast horizon (default=24 hours).
    Returns:
        y_pred: Array of shape (Batch_Size, 24) repeating the last 24 hours of the input window.
    """
    if X_energy_history.shape[1] < horizon:
        raise ValueError(f"Input window ({X_energy_history.shape[1]}) must be >= horizon ({horizon}).")
    return X_energy_history[:, -horizon:]