# src/models_lightgbm.py — Global LightGBM Regressor across All Base Stations with Early Stopping
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import lightgbm as lgb
except ImportError as exc:
    raise ImportError("lightgbm is required. Install via: pip install lightgbm") from exc

from src.config import ENTITY_COL, TIME_COL, TARGET_COL, RANDOM_SEED
from src.metrics import log_model_results
from src.timing import measure_time

READY_DIR = os.path.join("data", "processed", "ready")
MODELS_DIR = "models"
RESULTS_DIR = os.path.join("reports", "lightgbm")
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "lightgbm_global.joblib")

# Columns excluded from tabular features X (IDs, target variants, and contemporaneous unshifted telemetry)
CONTEMPORANEOUS_PREFIXES = ("load_mean", "load_sum", "load_max", "esmode")
STRICT_EXCLUDE_COLS = {
    TIME_COL,
    ENTITY_COL,
    TARGET_COL,
    f"{TARGET_COL}_raw",
    f"{TARGET_COL}_scaled",
    "is_anomaly_candidate",
}

CATEGORICAL_CANDIDATES = ["bs_idx", "ru_type", "duplex_mode", "hour", "dow", "month", "is_weekend"]


def select_tabular_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """
    Selects leak-free tabular predictors X:
    - Keeps all calendar/cyclical features, static hardware specs, per-station lags, and shift(1) rolling stats.
    - Excludes contemporaneous unshifted telemetry (e.g., current-hour `load_mean`, `esmode*`)
      while keeping lagged versions (e.g., `load_mean_lag_1h`, `load_mean_lag_24h`).
    """
    feature_cols = []
    for col in df.columns:
        if col in STRICT_EXCLUDE_COLS:
            continue
        c_low = col.lower()
        if c_low.startswith(CONTEMPORANEOUS_PREFIXES) and "_lag_" not in c_low and "_roll_" not in c_low:
            continue
        feature_cols.append(col)

    cat_cols = [c for c in CATEGORICAL_CANDIDATES if c in feature_cols]
    return feature_cols, cat_cols


@measure_time(stage="train", model_name="LightGBM_Global", return_duration=True, log_to_csv=True)
def train_lightgbm_global(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cat_cols: list[str],
) -> lgb.LGBMRegressor:
    """Trains a Global LightGBM Regressor with early stopping on validation RMSE."""
    model = lgb.LGBMRegressor(
        objective="regression",
        metric="rmse",
        boosting_type="gbdt",
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=-1,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        categorical_feature=cat_cols,
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )
    return model


@measure_time(stage="inference", model_name="LightGBM_Global", return_duration=True, log_to_csv=True)
def predict_lightgbm(model: lgb.LGBMRegressor, X: pd.DataFrame, n_samples: int | None = None) -> np.ndarray:
    """Runs fast vectorized inference and enforces physical non-negativity (>= 0 kWh)."""
    preds = model.predict(X, num_iteration=model.best_iteration_)
    return np.maximum(0.0, np.asarray(preds, dtype=np.float64))


def plot_feature_importance(model: lgb.LGBMRegressor, feature_cols: list[str], save_path: str, top_n: int = 20):
    """Exports top-N Gain feature importance chart for the technical report."""
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance_gain": model.booster_.feature_importance(importance_type="gain"),
        "importance_split": model.booster_.feature_importance(importance_type="split"),
    }).sort_values("importance_gain", ascending=False)

    imp_df.to_csv(save_path.replace(".png", ".csv"), index=False)

    top_df = imp_df.head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_df, x="importance_gain", y="feature", palette="viridis")
    plt.title(f"LightGBM Global Model — Top {top_n} Most Important Features (by Gain)")
    plt.xlabel("Total Gain Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def run_lightgbm_pipeline():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_path = os.path.join(READY_DIR, "train.parquet")
    val_path = os.path.join(READY_DIR, "val.parquet")
    test_path = os.path.join(READY_DIR, "test.parquet")
    unseen_path = os.path.join(READY_DIR, "unseen_stations.parquet")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(f"Ready datasets not found in '{READY_DIR}'. Run export_ready_datasets.py first.")

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    target_col = f"{TARGET_COL}_raw" if f"{TARGET_COL}_raw" in train_df.columns else TARGET_COL
    feature_cols, cat_cols = select_tabular_features(train_df)

    # Ensure integer dtype for categorical features
    for df_part in [train_df, val_df]:
        for c in cat_cols:
            df_part[c] = df_part[c].astype("int32")

    X_train, y_train = train_df[feature_cols], train_df[target_col].to_numpy(dtype=np.float64)
    X_val, y_val = val_df[feature_cols], val_df[target_col].to_numpy(dtype=np.float64)

    print("=" * 78)
    print(f"TRAINING GLOBAL LIGHTGBM REGRESSOR (EARLY STOPPING = 50 ROUNDS)")
    print(f"Train Shape: {X_train.shape} | Val Shape: {X_val.shape} | Categorical Features: {cat_cols}")
    print("=" * 78)

    model, train_sec = train_lightgbm_global(X_train, y_train, X_val, y_val, cat_cols)
    print(f"[INFO] Best Iteration: {model.best_iteration_} | Best Val RMSE: {model.best_score_['valid_0']['rmse']:.4f}")

    # Save trained model + feature metadata
    joblib.dump(
        {
            "model": model,
            "feature_cols": feature_cols,
            "cat_cols": cat_cols,
            "best_iteration": model.best_iteration_,
        },
        MODEL_SAVE_PATH,
    )
    print(f"[SAVED] Trained LightGBM model saved to: {MODEL_SAVE_PATH}")

    # Export Feature Importance chart & CSV
    fi_png = os.path.join(RESULTS_DIR, "lgbm_feature_importance.png")
    plot_feature_importance(model, feature_cols, save_path=fi_png, top_n=20)
    print(f"[SAVED] Feature importance plot & CSV saved to: {fi_png}")

    # Evaluate across Val, Test (Seen), and Unseen Stations
    eval_files = {
        "val": val_path,
        "test_seen": test_path,
        "test_unseen": unseen_path,
    }

    for split_name, fpath in eval_files.items():
        if not os.path.exists(fpath):
            continue
        df_eval = pd.read_parquet(fpath)
        for c in cat_cols:
            df_eval[c] = df_eval[c].astype("int32")

        X_eval = df_eval[feature_cols]
        y_eval = df_eval[target_col].to_numpy(dtype=np.float64)

        y_pred, infer_sec = predict_lightgbm(model, X_eval, n_samples=len(X_eval))

        log_model_results(
            model_name="LightGBM_Global",
            split_name=split_name,
            y_true=y_eval,
            y_pred=y_pred,
            notes=f"best_iter={model.best_iteration_} | train={train_sec:.2f}s | infer={infer_sec:.3f}s",
        )

        # Save predictions for error analysis & residual diagnostics
        out_preds = pd.DataFrame({
            ENTITY_COL: df_eval[ENTITY_COL],
            TIME_COL: df_eval[TIME_COL],
            "y_true": y_eval,
            "y_pred": y_pred,
        })
        out_preds.to_parquet(os.path.join(RESULTS_DIR, f"lgbm_preds_{split_name}.parquet"), index=False)


if __name__ == "__main__":
    run_lightgbm_pipeline()