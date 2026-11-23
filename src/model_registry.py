# src/model_registry.py — Member C: Self-Contained Model + Scaler Serialization (.pt Bundle) & Registry
import json
import os
from datetime import datetime
import joblib
import numpy as np
import torch
import torch.nn as nn

from src.scaling import SCALER_BUNDLE_PATH
from src.windowing import WINDOWS_DIR

MODELS_DIR = "models"
BUNDLES_DIR = os.path.join(MODELS_DIR, "deployment_bundles")
REGISTRY_JSON = os.path.join(MODELS_DIR, "model_registry.json")


def _load_feature_schema(windows_dir: str = WINDOWS_DIR) -> list[str]:
    """Reads exact ordered input feature names from `window_metadata.json` if available."""
    meta_path = os.path.join(windows_dir, "window_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f).get("feature_cols", [])
    return []


def save_dl_deployment_bundle(
    model: nn.Module,
    model_name: str,
    arch_type: str,
    model_kwargs: dict,
    scaler_path: str = SCALER_BUNDLE_PATH,
    metrics_summary: dict | None = None,
) -> str:
    """
    Packages a trained PyTorch model (`.pt`) together with its exact `StandardScaler`
    objects (feature_scaler + target_scaler), architecture hyperparameters, and ordered
    feature column schema into a single self-contained `.pt` deployment bundle.

    Args:
        model: Trained PyTorch `nn.Module`.
        model_name: Unique identifier (e.g., 'LSTM_2L_H128', 'GRU_2L_H128', 'Transformer_2L_4H_W48').
        arch_type: Architecture key ('LSTM', 'GRU', 'Transformer').
        model_kwargs: Constructor kwargs needed to instantiate the architecture cleanly on load.
        scaler_path: Path to fitted `scalers.joblib` produced by `src/scaling.py`.
        metrics_summary: Optional dict of validation/test scores (MAE, RMSE, sMAPE, R2).

    Returns:
        Path to the saved `.pt` deployment bundle.
    """
    os.makedirs(BUNDLES_DIR, exist_ok=True)

    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"Fitted scaler bundle not found at '{scaler_path}'. Run `python src/scaling.py` first."
        )

    scaler_bundle = joblib.load(scaler_path)
    feature_cols = _load_feature_schema() or scaler_bundle.get("feature_cols", [])

    # Move weights to CPU before serialization so bundle loads cleanly on both CPU and GPU machines
    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    bundle_payload = {
        "model_name": model_name,
        "arch_type": arch_type,
        "model_kwargs": model_kwargs,
        "model_state_dict": cpu_state_dict,
        "feature_cols": feature_cols,
        "feature_scaler": scaler_bundle["feature_scaler"],
        "target_scaler": scaler_bundle["target_scaler"],
        "scaled_feature_cols": scaler_bundle.get("scaled_feature_cols", []),
        "metrics_summary": metrics_summary or {},
        "saved_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    bundle_path = os.path.join(BUNDLES_DIR, f"{model_name}_with_scaler.pt")
    torch.save(bundle_payload, bundle_path)

    _update_registry_index(
        model_name=model_name,
        arch_type=arch_type,
        bundle_path=bundle_path,
        num_features=len(feature_cols),
        metrics_summary=metrics_summary or {},
    )

    size_kb = os.path.getsize(bundle_path) / 1024.0
    print(f"[BUNDLE SAVED] {bundle_path} ({size_kb:.1f} KB) — Includes .pt weights + StandardScaler + feature schema")
    return bundle_path


def load_dl_deployment_bundle(bundle_path: str, device: torch.device | None = None) -> tuple[nn.Module, dict]:
    """
    Restores a trained PyTorch model directly from a `.pt` deployment bundle along with
    its fitted `feature_scaler`, `target_scaler`, and ordered `feature_cols`.
    """
    from src.models_lstm import LSTMForecaster
    from src.models_gru import GRUForecaster
    from src.models_transformer import TimeSeriesTransformerForecaster

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # weights_only=False required because bundle embeds sklearn StandardScaler objects alongside tensors
    payload = torch.load(bundle_path, map_location=device, weights_only=False)
    arch = payload["arch_type"].upper()
    kwargs = payload["model_kwargs"]

    arch_map = {
        "LSTM": LSTMForecaster,
        "GRU": GRUForecaster,
        "TRANSFORMER": TimeSeriesTransformerForecaster,
    }
    if arch not in arch_map:
        raise ValueError(f"Unknown architecture type '{arch}' in bundle '{bundle_path}'.")

    model = arch_map[arch](**kwargs)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()

    return model, payload


def predict_from_bundle(bundle_path: str, raw_window_3d: np.ndarray) -> np.ndarray:
    """
    End-to-end production inference helper:
    Accepts unscaled raw 3D window `(samples, 48, num_features)`, applies the embedded
    `feature_scaler`, runs forward pass, and inverse-transforms predictions back to kWh.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_dl_deployment_bundle(bundle_path, device=device)

    f_scaler = payload["feature_scaler"]
    t_scaler = payload["target_scaler"]
    feature_cols = payload["feature_cols"]
    scaled_cols = set(payload.get("scaled_feature_cols", []))

    x_scaled = raw_window_3d.astype(np.float32).copy()
    scale_indices = [i for i, col in enumerate(feature_cols) if col in scaled_cols]

    if scale_indices and f_scaler is not None:
        n_s, seq_len, _ = x_scaled.shape
        flat_sub = x_scaled[:, :, scale_indices].reshape(-1, len(scale_indices))
        x_scaled[:, :, scale_indices] = f_scaler.transform(flat_sub).reshape(n_s, seq_len, len(scale_indices))

    with torch.no_grad():
        tensor_x = torch.tensor(x_scaled, dtype=torch.float32, device=device)
        pred_scaled = model(tensor_x).cpu().numpy()

    pred_kwh = t_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).reshape(pred_scaled.shape)
    return np.maximum(0.0, pred_kwh)


def _update_registry_index(
    model_name: str,
    arch_type: str,
    bundle_path: str,
    num_features: int,
    metrics_summary: dict,
):
    """Maintains a centralized `models/model_registry.json` manifest of all saved model+scaler artifacts."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    if os.path.exists(REGISTRY_JSON):
        with open(REGISTRY_JSON, "r", encoding="utf-8") as f:
            registry = json.load(f)
    else:
        registry = {"models": {}}

    registry["models"][model_name] = {
        "arch_type": arch_type,
        "bundle_path": bundle_path.replace("\\", "/"),
        "scaler_reference": SCALER_BUNDLE_PATH.replace("\\", "/"),
        "num_features": num_features,
        "metrics": metrics_summary,
        "updated_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    with open(REGISTRY_JSON, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)


def package_all_trained_checkpoints():
    """
    Scans `models/checkpoints/*.pt` and packages every trained DL checkpoint with
    its fitted `StandardScaler` into `models/deployment_bundles/*_with_scaler.pt`.
    """
    from src.models_lstm import LSTMForecaster
    from src.models_gru import GRUForecaster
    from src.models_transformer import TimeSeriesTransformerForecaster

    feature_cols = _load_feature_schema()
    num_features = len(feature_cols)
    if num_features == 0:
        raise RuntimeError("`window_metadata.json` not found or empty. Generate windows first.")

    candidates = [
        ("LSTM_2L_H128", "LSTM", LSTMForecaster, {"num_features": num_features, "hidden_size": 128, "num_layers": 2, "dropout": 0.2}),
        ("GRU_2L_H128", "GRU", GRUForecaster, {"num_features": num_features, "hidden_size": 128, "num_layers": 2, "dropout": 0.2}),
        ("Transformer_2L_4H_W48", "Transformer", TimeSeriesTransformerForecaster, {"num_features": num_features, "d_model": 64, "nhead": 4, "num_layers": 2, "max_seq_len": 48}),
        ("Transformer_2L_4H_W24_Compact", "Transformer", TimeSeriesTransformerForecaster, {"num_features": num_features, "d_model": 64, "nhead": 4, "num_layers": 2, "max_seq_len": 24}),
    ]

    packaged_count = 0
    for m_name, arch, cls, kwargs in candidates:
        ckpt_file = os.path.join(MODELS_DIR, "checkpoints", f"{m_name}_best.pt")
        if not os.path.exists(ckpt_file):
            continue

        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        model = cls(**kwargs)
        model.load_state_dict(ckpt["model_state_dict"])

        save_dl_deployment_bundle(
            model=model,
            model_name=m_name,
            arch_type=arch,
            model_kwargs=kwargs,
            metrics_summary={"best_val_loss_scaled": round(float(ckpt.get("val_loss", np.nan)), 6)},
        )
        packaged_count += 1

    print(f"\n[DONE] Packaged {packaged_count} DL model(s) with StandardScaler into '{BUNDLES_DIR}/'.")
    print(f"[SAVED] Model registry manifest: {REGISTRY_JSON}")


if __name__ == "__main__":
    package_all_trained_checkpoints()