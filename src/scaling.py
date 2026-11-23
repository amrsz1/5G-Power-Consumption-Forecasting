# src/scaling.py — Leak-Free Feature & Target Scaling (Fit on Train Only + Save Scaler)
import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.config import ENTITY_COL, TIME_COL, TARGET_COL

SPLITS_DIR = os.path.join("data", "processed", "splits")
MODELS_DIR = "models"
SCALER_BUNDLE_PATH = os.path.join(MODELS_DIR, "scalers_bundle.joblib")
SCALED_COLS_JSON = os.path.join("reports", "scaled_columns.json")

# Columns that must NOT be standardized (IDs, timestamps, categorical indices, binary flags, bounded [-1, 1] cyclical)
NON_SCALED_COLS = {
    TIME_COL,
    ENTITY_COL,
    "bs_idx",
    TARGET_COL,
    "ru_type",
    "duplex_mode",
    "is_weekend",
    "is_anomaly_candidate",
    "hour",
    "dow",
    "month",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
}


def get_continuous_feature_cols(df: pd.DataFrame) -> list[str]:
    """Selects continuous numerical input features eligible for StandardScaler."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c not in NON_SCALED_COLS]


def fit_and_save_scalers(
    train_df: pd.DataFrame,
    scaler_path: str = SCALER_BUNDLE_PATH,
) -> dict:
    """
    Fits StandardScaler strictly on `train_df` (both input features and target `energy_kwh`)
    and saves the fitted scalers + column order to disk to prevent data leakage.
    """
    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    feature_cols = get_continuous_feature_cols(train_df)

    # 1. Fit feature scaler strictly on Train
    feature_scaler = StandardScaler()
    feature_scaler.fit(train_df[feature_cols].fillna(0.0))

    # 2. Fit separate target scaler strictly on Train (useful for Neural Networks / LSTMs)
    target_scaler = StandardScaler()
    target_scaler.fit(train_df[[TARGET_COL]])

    bundle = {
        "feature_scaler": feature_scaler,
        "target_scaler": target_scaler,
        "feature_cols": feature_cols,
        "target_col": TARGET_COL,
    }
    joblib.dump(bundle, scaler_path)

    with open(SCALED_COLS_JSON, "w", encoding="utf-8") as f:
        json.dump({"scaled_feature_columns": feature_cols, "target_column": TARGET_COL}, f, indent=2)

    print(f"[OK] Fitted StandardScaler on Train ({len(train_df):,} rows) across {len(feature_cols)} continuous features.")
    print(f"[SAVED] Scaler bundle written to: {scaler_path}")
    return bundle


def transform_split(df: pd.DataFrame, bundle: dict, scale_target: bool = True) -> pd.DataFrame:
    """Applies pre-fitted Train scalers to any dataset split without refitting."""
    df = df.copy()
    feat_cols = bundle["feature_cols"]
    feat_scaler = bundle["feature_scaler"]
    tgt_scaler = bundle["target_scaler"]

    # Fill any leading NaNs in lags with feature train mean before transforming
    train_means = dict(zip(feat_cols, feat_scaler.mean_))
    df[feat_cols] = df[feat_cols].fillna(value=train_means)
    df[feat_cols] = feat_scaler.transform(df[feat_cols]).astype("float32")

    if scale_target and TARGET_COL in df.columns:
        # Keep raw target in `energy_kwh_raw` for direct metric evaluation, and store scaled version in `energy_kwh_scaled`
        df[f"{TARGET_COL}_raw"] = df[TARGET_COL].astype("float32")
        df[f"{TARGET_COL}_scaled"] = tgt_scaler.transform(df[[TARGET_COL]]).astype("float32")

    return df


def inverse_transform_target(y_scaled: np.ndarray, scaler_path: str = SCALER_BUNDLE_PATH) -> np.ndarray:
    """Converts model predictions back to original kWh units for RMSE/MAE/sMAPE evaluation."""
    bundle = joblib.load(scaler_path)
    tgt_scaler = bundle["target_scaler"]
    orig_shape = y_scaled.shape
    y_unscaled = tgt_scaler.inverse_transform(y_scaled.reshape(-1, 1)).reshape(orig_shape)
    return y_unscaled


def run_scaling_pipeline():
    train_path = os.path.join(SPLITS_DIR, "train_features.parquet")
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Training features not found at '{train_path}'. Run feature_engineering.py first.")

    train_df = pd.read_parquet(train_path)
    bundle = fit_and_save_scalers(train_df, scaler_path=SCALER_BUNDLE_PATH)

    for split_name in ["train", "val", "test_seen", "test_unseen"]:
        in_path = os.path.join(SPLITS_DIR, f"{split_name}_features.parquet")
        if os.path.exists(in_path):
            df_split = pd.read_parquet(in_path)
            df_scaled = transform_split(df_split, bundle=bundle, scale_target=True)
            out_path = os.path.join(SPLITS_DIR, f"{split_name}_scaled.parquet")
            df_scaled.to_parquet(out_path, index=False)
            print(f"[SAVED] {out_path} -> Shape: {df_scaled.shape}")
        else:
            print(f"[SKIP] {in_path} not found.")


if __name__ == "__main__":
    run_scaling_pipeline()