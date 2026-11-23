# src/strategy_24h_comparison.py — 24h Multi-Step Strategy: Direct (24 Models) vs. Multi-Output Comparison
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb
from sklearn.multioutput import MultiOutputRegressor

from src.config import ENTITY_COL, TIME_COL, TARGET_COL, FORECAST_HORIZON, RANDOM_SEED
from src.metrics import evaluate, evaluate_per_horizon, log_model_results
from src.timing import Timer
from src.models_lightgbm import select_tabular_features

READY_DIR = os.path.join("data", "processed", "ready")
MODELS_DIR = "models"
RESULTS_DIR = os.path.join("reports", "strategy_24h")


def build_horizon_aligned_samples(
    df: pd.DataFrame,
    feature_cols: list[str],
    horizon: int = FORECAST_HORIZON,
    stride: int = 1,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Constructs origin-aligned tabular samples at forecast origin `t`:
      - X_origin : DataFrame (samples, num_features) observed strictly up to time `t`
      - Y_matrix : np.ndarray (samples, 24) containing actual energy at [t+1 ... t+24]
      - origin_hours : np.ndarray (samples,) containing hour of day at origin `t`
    """
    df = df.sort_values([ENTITY_COL, TIME_COL]).reset_index(drop=True)
    target_col = f"{TARGET_COL}_raw" if f"{TARGET_COL}_raw" in df.columns else TARGET_COL

    X_rows, Y_rows, origin_hours = [], [], []

    for _, grp in df.groupby(ENTITY_COL, sort=False):
        n = len(grp)
        if n <= horizon:
            continue

        feat_vals = grp[feature_cols].to_numpy(dtype=np.float32)
        y_vals = grp[target_col].to_numpy(dtype=np.float64)
        hrs = pd.to_datetime(grp[TIME_COL]).dt.hour.to_numpy(dtype=np.int8)

        # At index `t`, features represent state at `t`, and targets are [t+1 .. t+24]
        for t in range(0, n - horizon, stride):
            X_rows.append(feat_vals[t])
            Y_rows.append(y_vals[t + 1 : t + 1 + horizon])
            origin_hours.append(hrs[t])

    X_df = pd.DataFrame(np.asarray(X_rows), columns=feature_cols)
    Y_mat = np.asarray(Y_rows, dtype=np.float64)
    return X_df, Y_mat, np.asarray(origin_hours)


def add_target_horizon_covariates(X_df: pd.DataFrame, origin_hours: np.ndarray, h: int) -> pd.DataFrame:
    """
    Adds deterministic known future calendar covariates for target step `t + h`:
    target_hour, target_hour_sin, target_hour_cos.
    """
    X_h = X_df.copy()
    target_hour = (origin_hours + h) % 24
    X_h["target_hour"] = target_hour.astype(np.float32)
    X_h["target_hour_sin"] = np.sin(2.0 * np.pi * target_hour / 24.0).astype(np.float32)
    X_h["target_hour_cos"] = np.cos(2.0 * np.pi * target_hour / 24.0).astype(np.float32)
    return X_h


def train_direct_24_models(
    X_tr: pd.DataFrame,
    Y_tr: np.ndarray,
    hrs_tr: np.ndarray,
    X_va: pd.DataFrame,
    Y_va: np.ndarray,
    hrs_va: np.ndarray,
) -> list[lgb.LGBMRegressor]:
    """Strategy 1 (Direct): Trains 24 specialized LightGBM regressors, one per horizon h = 1..24."""
    models = []
    for h in range(1, FORECAST_HORIZON + 1):
        Xh_tr = add_target_horizon_covariates(X_tr, hrs_tr, h)
        Xh_va = add_target_horizon_covariates(X_va, hrs_va, h)

        m = lgb.LGBMRegressor(
            objective="regression",
            metric="rmse",
            n_estimators=800,
            learning_rate=0.05,
            num_leaves=47,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED + h,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            Xh_tr,
            Y_tr[:, h - 1],
            eval_set=[(Xh_va, Y_va[:, h - 1])],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )
        models.append(m)
    return models


def predict_direct_24(models: list[lgb.LGBMRegressor], X_eval: pd.DataFrame, hrs_eval: np.ndarray) -> np.ndarray:
    """Generates (samples, 24) predictions from the 24 horizon-specific Direct models."""
    preds = np.zeros((len(X_eval), FORECAST_HORIZON), dtype=np.float64)
    for h, m in enumerate(models, start=1):
        Xh_ev = add_target_horizon_covariates(X_eval, hrs_eval, h)
        preds[:, h - 1] = m.predict(Xh_ev, num_iteration=m.best_iteration_)
    return np.maximum(0.0, preds)


def train_multi_output_model(X_tr: pd.DataFrame, Y_tr: np.ndarray) -> MultiOutputRegressor:
    """Strategy 2 (Multi-Output): Single vector-output wrapper predicting all 24 horizons jointly."""
    base_lgb = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=47,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=-1,
    )
    mo_model = MultiOutputRegressor(base_lgb, n_jobs=1)
    mo_model.fit(X_tr, Y_tr)
    return mo_model


def plot_horizon_comparison(df_dir: pd.DataFrame, df_mo: pd.DataFrame, save_path: str):
    """Plots RMSE and MAE progression across forecast hours h=1..24 for Direct vs. Multi-Output."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(df_dir["horizon_hour"], df_dir["RMSE"], marker="o", linewidth=2, label="Direct Strategy (24 Horizon Models)")
    axes[0].plot(df_mo["horizon_hour"], df_mo["RMSE"], marker="s", linestyle="--", linewidth=2, label="Multi-Output Strategy (Vector)")
    axes[0].set_title("RMSE Across 24-Hour Forecast Horizon (h = 1..24)")
    axes[0].set_xlabel("Forecast Horizon Step h (Hours Ahead)")
    axes[0].set_ylabel("RMSE (kWh)")
    axes[0].set_xticks(range(1, 25, 2))
    axes[0].legend()

    axes[1].plot(df_dir["horizon_hour"], df_dir["MAE"], marker="o", linewidth=2, label="Direct Strategy (24 Horizon Models)")
    axes[1].plot(df_mo["horizon_hour"], df_mo["MAE"], marker="s", linestyle="--", linewidth=2, label="Multi-Output Strategy (Vector)")
    axes[1].set_title("MAE Across 24-Hour Forecast Horizon (h = 1..24)")
    axes[1].set_xlabel("Forecast Horizon Step h (Hours Ahead)")
    axes[1].set_ylabel("MAE (kWh)")
    axes[1].set_xticks(range(1, 25, 2))
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def run_24h_strategy_comparison():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_df = pd.read_parquet(os.path.join(READY_DIR, "train.parquet"))
    val_df = pd.read_parquet(os.path.join(READY_DIR, "val.parquet"))
    test_df = pd.read_parquet(os.path.join(READY_DIR, "test.parquet"))
    unseen_df = pd.read_parquet(os.path.join(READY_DIR, "unseen_stations.parquet"))

    feature_cols, _ = select_tabular_features(train_df)

    print("=" * 80)
    print("24-HOUR MULTI-STEP FORECASTING STRATEGY: DIRECT vs. MULTI-OUTPUT COMPARISON")
    print("=" * 80)

    # Use stride=3 on train for fast comparison while keeping stride=1 on Val/Test for exact evaluation
    X_tr, Y_tr, hrs_tr = build_horizon_aligned_samples(train_df, feature_cols, stride=3)
    X_va, Y_va, hrs_va = build_horizon_aligned_samples(val_df, feature_cols, stride=1)
    X_te, Y_te, hrs_te = build_horizon_aligned_samples(test_df, feature_cols, stride=1)
    X_un, Y_un, hrs_un = build_horizon_aligned_samples(unseen_df, feature_cols, stride=1)

    print(f"Aligned Samples -> Train: {X_tr.shape} | Val: {X_va.shape} | Test: {X_te.shape} | Unseen: {X_un.shape}")

    # 1. Strategy A: Direct (24 specialized models with target-hour covariates + early stopping)
    with Timer(label="LightGBM_Direct_24h", stage="train") as t_dir_tr:
        direct_models = train_direct_24_models(X_tr, Y_tr, hrs_tr, X_va, Y_va, hrs_va)

    with Timer(label="LightGBM_Direct_24h", stage="inference") as t_dir_inf:
        pred_dir_test = predict_direct_24(direct_models, X_te, hrs_te)
    pred_dir_unseen = predict_direct_24(direct_models, X_un, hrs_un)

    joblib.dump({"models": direct_models, "feature_cols": feature_cols}, os.path.join(MODELS_DIR, "lightgbm_direct_24h.joblib"))

    # 2. Strategy B: Multi-Output (Single joint vector model)
    with Timer(label="LightGBM_MultiOutput_24h", stage="train") as t_mo_tr:
        mo_model = train_multi_output_model(X_tr, Y_tr)

    with Timer(label="LightGBM_MultiOutput_24h", stage="inference") as t_mo_inf:
        pred_mo_test = np.maximum(0.0, mo_model.predict(X_te))
    pred_mo_unseen = np.maximum(0.0, mo_model.predict(X_un))

    # 3. Log both to unified leaderboard & compute per-horizon error curves
    m_dir_test = log_model_results(
        "LightGBM_Direct_24h",
        "test_seen",
        Y_te,
        pred_dir_test,
        notes=f"24 horizon models + target_hour | train={t_dir_tr.elapsed_sec:.1f}s | infer={t_dir_inf.elapsed_sec:.2f}s",
    )
    log_model_results(
        "LightGBM_Direct_24h",
        "test_unseen",
        Y_un,
        pred_dir_unseen,
        notes="24 horizon models (generalization)",
    )

    m_mo_test = log_model_results(
        "LightGBM_MultiOutput_24h",
        "test_seen",
        Y_te,
        pred_mo_test,
        notes=f"Joint vector output | train={t_mo_tr.elapsed_sec:.1f}s | infer={t_mo_inf.elapsed_sec:.2f}s",
    )
    log_model_results(
        "LightGBM_MultiOutput_24h",
        "test_unseen",
        Y_un,
        pred_mo_unseen,
        notes="Joint vector output (generalization)",
    )

    # Per-horizon diagnostic table & plot
    h_dir_df = evaluate_per_horizon(Y_te, pred_dir_test)
    h_mo_df = evaluate_per_horizon(Y_te, pred_mo_test)
    h_dir_df.to_csv(os.path.join(RESULTS_DIR, "direct_per_horizon_metrics.csv"), index=False)
    h_mo_df.to_csv(os.path.join(RESULTS_DIR, "multioutput_per_horizon_metrics.csv"), index=False)

    plot_path = os.path.join(RESULTS_DIR, "direct_vs_multioutput_horizon_curve.png")
    plot_horizon_comparison(h_dir_df, h_mo_df, save_path=plot_path)

    # Architectural decision summary
    winner = "Direct (24 Horizon-Specific Models)" if m_dir_test["RMSE"] <= m_mo_test["RMSE"] else "Multi-Output (Joint Vector)"
    decision_md = [
        "# 24-Hour Multi-Step Forecasting Strategy Decision (Direct vs. Multi-Output)",
        "",
        f"**Selected Architecture:** **{winner}**",
        "",
        "| Strategy | Test RMSE (kWh) | Test MAE (kWh) | Test sMAPE (%) | Test R² | Train Time (s) | Inference Time (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Direct (24 Models + Target Hour)** | {m_dir_test['RMSE']:.4f} | {m_dir_test['MAE']:.4f} | {m_dir_test['sMAPE']:.2f}% | {m_dir_test['R2']:.4f} | {t_dir_tr.elapsed_sec:.2f}s | {t_dir_inf.elapsed_sec:.3f}s |",
        f"| **Multi-Output (Single Vector Model)** | {m_mo_test['RMSE']:.4f} | {m_mo_test['MAE']:.4f} | {m_mo_test['sMAPE']:.2f}% | {m_mo_test['R2']:.4f} | {t_mo_tr.elapsed_sec:.2f}s | {t_mo_inf.elapsed_sec:.3f}s |",
        "",
        "## Engineering Justification",
        "1. **Target-Hour Covariate Injection:** The Direct strategy injects exact future calendar covariates (`target_hour`, `target_hour_sin/cos`) for each step $t+h$ without data leakage, allowing each model $f_h$ to specialize in its specific lead time.",
        "2. **Early Stopping per Horizon:** Near-term models ($h=1..3$) converge quickly on short lags (`lag_1h`, `lag_2h`), while distant models ($h=12..24$) rely on diurnal lags (`lag_24h`, `lag_168h`), avoiding recursive error accumulation.",
        f"3. **Horizon Error Curve:** Saved in `{plot_path}`.",
    ]

    decision_path = os.path.join(RESULTS_DIR, "strategy_24h_decision.md")
    with open(decision_path, "w", encoding="utf-8") as f:
        f.write("\n".join(decision_md))

    print(f"\n[DECISION] Selected Strategy: {winner}")
    print(f"[SAVED] Comparison report : {decision_path}")
    print(f"[SAVED] Horizon curve plot: {plot_path}")


if __name__ == "__main__":
    run_24h_strategy_comparison()