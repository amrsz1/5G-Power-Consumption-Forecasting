# src/register_dl_results.py — Member C: Consolidates & Logs All DL Model Results into the Unified Leaderboard Matrix
import json
import os
import re
import numpy as np
import pandas as pd
import torch

from src.config import RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import WINDOWS_DIR
from src.dataset import create_dataloaders
from src.scaling import inverse_transform_target, SCALER_BUNDLE_PATH
from src.metrics import log_model_results
from src.timing import Timer, TIMING_LOG_CSV, _upsert_timing_log
from src.models_lstm import LSTMForecaster
from src.models_gru import GRUForecaster
from src.models_transformer import TimeSeriesTransformerForecaster
from src.tune_dl_optuna import TunableRecurrentForecaster
from src.dl_trainer import DL_REPORTS_DIR
from src.generate_results_table import build_preliminary_results_table

MODELS_DIR = "models"
CKPT_DIR = os.path.join(MODELS_DIR, "checkpoints")


def _get_recorded_train_time(model_name: str) -> float:
    """Retrieves logged training duration (in seconds) from `runtime_benchmarks.csv` if available."""
    if not os.path.exists(TIMING_LOG_CSV):
        return 0.0
    t_df = pd.read_csv(TIMING_LOG_CSV)
    match = t_df[(t_df["Model"] == model_name) & (t_df["Stage"].str.lower() == "train")]
    if not match.empty:
        return round(float(match["Duration (s)"].iloc[-1]), 3)
    return 0.0


def _discover_trained_dl_models(num_features: int) -> list[tuple[str, torch.nn.Module]]:
    """
    Discovers all trained DL checkpoints in `models/checkpoints/` and instantiates
    each corresponding architecture cleanly.
    """
    discovered = []

    fixed_specs = [
        ("LSTM_2L_H128", LSTMForecaster, {"num_features": num_features, "hidden_size": 128, "num_layers": 2, "dropout": 0.2}),
        ("GRU_2L_H128", GRUForecaster, {"num_features": num_features, "hidden_size": 128, "num_layers": 2, "dropout": 0.2}),
        ("Transformer_2L_4H_W48", TimeSeriesTransformerForecaster, {"num_features": num_features, "d_model": 64, "nhead": 4, "num_layers": 2, "max_seq_len": 48}),
        ("Transformer_2L_4H_W24_Compact", TimeSeriesTransformerForecaster, {"num_features": num_features, "d_model": 64, "nhead": 4, "num_layers": 2, "max_seq_len": 24}),
    ]

    for m_name, cls, kwargs in fixed_specs:
        ckpt_path = os.path.join(CKPT_DIR, f"{m_name}_best.pt")
        if os.path.exists(ckpt_path):
            model = cls(**kwargs)
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt["model_state_dict"])
            discovered.append((m_name, model))

    # Also detect any Optuna-tuned DL checkpoints (e.g., GRU_Optuna_Tuned_W48_H128_best.pt)
    if os.path.exists(CKPT_DIR):
        for fname in sorted(os.listdir(CKPT_DIR)):
            match = re.match(r"^(GRU|LSTM)_Optuna_Tuned_W(\d+)_H(\d+)_best\.pt$", fname)
            if match:
                cell_type, w_str, h_str = match.group(1), int(match.group(2)), int(match.group(3))
                m_name = f"{cell_type}_Optuna_Tuned_W{w_str}_H{h_str}"
                best_json = os.path.join(DL_REPORTS_DIR, "best_dl_params.json")
                dropout_val = 0.2
                if os.path.exists(best_json):
                    with open(best_json, "r", encoding="utf-8") as f:
                        dropout_val = json.load(f).get("best_params", {}).get("dropout", 0.2)

                model = TunableRecurrentForecaster(
                    num_features=num_features,
                    cell_type=cell_type,
                    hidden_size=h_str,
                    num_layers=2,
                    dropout=dropout_val,
                    window_len=w_str,
                )
                ckpt = torch.load(os.path.join(CKPT_DIR, fname), map_location="cpu", weights_only=True)
                model.load_state_dict(ckpt["model_state_dict"])
                discovered.append((m_name, model))

    return discovered


def register_all_dl_results():
    set_global_seed(RANDOM_SEED)

    dataloaders = create_dataloaders(windows_dir=WINDOWS_DIR, batch_size=64, seed=RANDOM_SEED)
    if "val" not in dataloaders:
        raise RuntimeError("Validation DataLoader missing. Generate sliding windows first.")

    sample_X, _, _ = next(iter(dataloaders["val"]))
    num_features = sample_X.shape[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_list = _discover_trained_dl_models(num_features=num_features)
    if not models_list:
        raise FileNotFoundError(
            f"No trained DL checkpoints found in '{CKPT_DIR}'. "
            "Run `models_lstm.py`, `models_gru.py`, and `models_transformer.py` first."
        )

    print("=" * 85)
    print(f"REGISTERING {len(models_list)} DEEP LEARNING MODELS INTO UNIFIED LEADERBOARD (MEMBER C)")
    print("=" * 85)

    for model_name, model in models_list:
        model = model.to(device)
        model.eval()
        train_sec = _get_recorded_train_time(model_name)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        for split_name in ["val", "test_seen", "test_unseen"]:
            if split_name not in dataloaders:
                continue

            loader = dataloaders[split_name]
            preds_scaled, trues_raw = [], []

            with Timer(label=f"{model_name}_{split_name}", stage="inference") as t_inf:
                with torch.no_grad():
                    for batch in loader:
                        xb = batch[0].to(device)
                        yb_raw = batch[2].numpy()
                        out_s = model(xb).cpu().numpy()
                        preds_scaled.append(out_s)
                        trues_raw.append(yb_raw)

            y_pred_s = np.vstack(preds_scaled)
            y_true_kwh = np.vstack(trues_raw)
            y_pred_kwh = np.maximum(0.0, inverse_transform_target(y_pred_s, scaler_path=SCALER_BUNDLE_PATH))

            n_samples = len(y_true_kwh)
            lat_ms = (t_inf.elapsed_sec * 1000.0) / max(1, n_samples)

            _upsert_timing_log(
                model_name=f"{model_name}_{split_name}",
                stage="inference",
                duration_sec=round(t_inf.elapsed_sec, 6),
                duration_ms=round(t_inf.elapsed_sec * 1000.0, 3),
                n_samples=n_samples,
                ms_per_sample=round(lat_ms, 6),
            )

            log_model_results(
                model_name=model_name,
                split_name=split_name,
                y_true=y_true_kwh,
                y_pred=y_pred_kwh,
                notes=f"params={n_params:,} | train={train_sec:.1f}s | infer={t_inf.elapsed_sec:.3f}s",
            )

    print("\n[SYNC] Rebuilding unified cross-team results matrix (Baselines + Statistical + ML + DL)...")
    build_preliminary_results_table()


if __name__ == "__main__":
    register_all_dl_results()