# src/models_xgboost.py — Global XGBoost Regressor on Identical Features for Fair Comparison vs. LightGBM
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import xgboost as xgb
except ImportError as exc:
    raise ImportError("xgboost is required. Install via: pip install xgboost") from exc

from src.config import ENTITY_COL, TIME_COL, TARGET_COL, RANDOM_SEED
from src.metrics import log_model_results, LEADERBOARD_CSV
from src.timing import measure_time
from src.models_lightgbm import select_tabular_features

READY_DIR = os.path.join("data", "processed", "ready")
MODELS_DIR = "models"
RESULTS_DIR = os.path.join("reports", "xgboost")
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, "xgboost_global.joblib")


def prepare_xgb_dataframe(df: pd.DataFrame, feature_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    """Casts categorical columns to pandas `category` dtype for native XGBoost histogram partitioning."""
    X = df[feature_cols].copy()
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype("int32").astype("category")
    return X


@measure_time(stage="train", model_name="XGBoost_Global", return_duration=True, log_to_csv=True)
def train_xgboost_global(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> xgb.XGBRegressor:
    """Trains a Global XGBoost Regressor with histogram binning, native categoricals, and early stopping."""
    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        enable_categorical=True,
        n_estimators=2000,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=30,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        early_stopping_rounds=50,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )
    return model


@measure_time(stage="inference", model_name="XGBoost_Global", return_duration=True, log_to_csv=True)
def predict_xgboost(model: xgb.XGBRegressor, X: pd.DataFrame, n_samples: int | None = None) -> np.ndarray:
    """Runs fast inference using best_iteration and enforces physical non-negativity (>= 0 kWh)."""
    preds = model.predict(X)
    return np.maximum(0.0, np.asarray(preds, dtype=np.float64))


def plot_xgb_feature_importance(model: xgb.XGBRegressor, feature_cols: list[str], save_path: str, top_n: int = 20):
    """Exports top-N Gain feature importance chart and CSV for XGBoost."""
    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")

    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance_gain": [gain_scores.get(col, 0.0) for col in feature_cols],
    }).sort_values("importance_gain", ascending=False)

    imp_df.to_csv(save_path.replace(".png", ".csv"), index=False)

    top_df = imp_df.head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=top_df, x="importance_gain", y="feature", palette="magma")
    plt.title(f"XGBoost Global Model — Top {top_n} Most Important Features (by Gain)")
    plt.xlabel("Average Gain Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def generate_lgbm_vs_xgb_summary():
    """Creates a head-to-head Markdown comparison table between LightGBM_Global and XGBoost_Global."""
    if not os.path.exists(LEADERBOARD_CSV):
        return

    lb = pd.read_csv(LEADERBOARD_CSV)
    comp = lb[lb["Model"].isin(["LightGBM_Global", "XGBoost_Global"])].sort_values(["Split", "RMSE"])
    if comp.empty:
        return

    md_path = os.path.join(RESULTS_DIR, "lgbm_vs_xgboost_comparison.md")
    lines = [
        "# Head-to-Head Comparison: LightGBM vs. XGBoost (Identical Feature Set)",
        "",
        "Both models were trained globally across all training Base Stations on the exact same leak-free feature set with `early_stopping_rounds=50`:",
        "",
        comp.to_markdown(index=False),
        "",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SAVED] Head-to-head comparison written to: {md_path}")


def run_xgboost_pipeline():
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
    # Use the exact same feature selection function as LightGBM for strict apples-to-apples comparison
    feature_cols, cat_cols = select_tabular_features(train_df)

    X_train = prepare_xgb_dataframe(train_df, feature_cols, cat_cols)
    y_train = train_df[target_col].to_numpy(dtype=np.float64)

    X_val = prepare_xgb_dataframe(val_df, feature_cols, cat_cols)
    y_val = val_df[target_col].to_numpy(dtype=np.float64)

    print("=" * 78)
    print("TRAINING GLOBAL XGBOOST REGRESSOR (IDENTICAL FEATURES TO LIGHTGBM)")
    print(f"Train Shape: {X_train.shape} | Val Shape: {X_val.shape} | Categorical Features: {cat_cols}")
    print("=" * 78)

    model, train_sec = train_xgboost_global(X_train, y_train, X_val, y_val)
    best_iter = getattr(model, "best_iteration", model.n_estimators)
    best_score = getattr(model, "best_score", float("nan"))
    print(f"[INFO] Best Iteration: {best_iter} | Best Val RMSE: {best_score:.4f}")

    # Save trained model + feature metadata
    joblib.dump(
        {
            "model": model,
            "feature_cols": feature_cols,
            "cat_cols": cat_cols,
            "best_iteration": best_iter,
        },
        MODEL_SAVE_PATH,
    )
    print(f"[SAVED] Trained XGBoost model saved to: {MODEL_SAVE_PATH}")

    # Export Feature Importance chart & CSV
    fi_png = os.path.join(RESULTS_DIR, "xgb_feature_importance.png")
    plot_xgb_feature_importance(model, feature_cols, save_path=fi_png, top_n=20)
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
        X_eval = prepare_xgb_dataframe(df_eval, feature_cols, cat_cols)
        y_eval = df_eval[target_col].to_numpy(dtype=np.float64)

        y_pred, infer_sec = predict_xgboost(model, X_eval, n_samples=len(X_eval))

        log_model_results(
            model_name="XGBoost_Global",
            split_name=split_name,
            y_true=y_eval,
            y_pred=y_pred,
            notes=f"best_iter={best_iter} | train={train_sec:.2f}s | infer={infer_sec:.3f}s",
        )

        out_preds = pd.DataFrame({
            ENTITY_COL: df_eval[ENTITY_COL],
            TIME_COL: df_eval[TIME_COL],
            "y_true": y_eval,
            "y_pred": y_pred,
        })
        out_preds.to_parquet(os.path.join(RESULTS_DIR, f"xgb_preds_{split_name}.parquet"), index=False)

    generate_lgbm_vs_xgb_summary()


if __name__ == "__main__":
    run_xgboost_pipeline()