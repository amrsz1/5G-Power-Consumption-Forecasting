# src/tune_lightgbm_optuna.py — Hyperparameter Optimization for Global LightGBM via Optuna (40 Trials on Temporal Val)
import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import lightgbm as lgb

try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import MedianPruner
    from optuna.importance import get_param_importances
except ImportError as exc:
    raise ImportError("optuna is required. Install via: pip install optuna") from exc

from src.config import ENTITY_COL, TIME_COL, TARGET_COL, RANDOM_SEED
from src.metrics import evaluate, log_model_results
from src.timing import Timer, measure_time
from src.models_lightgbm import select_tabular_features

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

READY_DIR = os.path.join("data", "processed", "ready")
MODELS_DIR = "models"
RESULTS_DIR = os.path.join("reports", "optuna")
TUNED_MODEL_PATH = os.path.join(MODELS_DIR, "lightgbm_tuned.joblib")
BEST_PARAMS_JSON = os.path.join(RESULTS_DIR, "best_lgbm_params.json")

N_TRIALS = 40  # Within requested 30-50 trials range


def plot_optuna_diagnostics(study: optuna.Study, out_dir: str):
    """Generates publication-ready Optimization History & Parameter Importance plots."""
    trials_df = study.trials_dataframe()
    completed = trials_df[trials_df["state"] == "COMPLETE"].copy()
    completed["best_so_far"] = completed["value"].cummin()

    # 1. Optimization History Plot
    plt.figure(figsize=(11, 5))
    plt.scatter(
        completed["number"],
        completed["value"],
        color="#1f77b4",
        alpha=0.65,
        s=45,
        label="Trial Validation RMSE",
    )
    plt.plot(
        completed["number"],
        completed["best_so_far"],
        color="#d62728",
        linewidth=2.3,
        label=f"Best Value So Far (Min RMSE = {study.best_value:.4f})",
    )
    plt.title(f"Optuna Optimization History — Global LightGBM ({len(completed)} Completed Trials)")
    plt.xlabel("Trial Number")
    plt.ylabel("Temporal Validation RMSE (kWh)")
    plt.legend()
    plt.tight_layout()
    hist_path = os.path.join(out_dir, "optuna_optimization_history.png")
    plt.savefig(hist_path, dpi=180)
    plt.close()

    # 2. Hyperparameter Importance Plot
    try:
        importances = get_param_importances(study)
        imp_series = pd.Series(importances).sort_values(ascending=True)

        plt.figure(figsize=(10, 4.8))
        imp_series.plot(kind="barh", color="#2ca02c")
        plt.title("Optuna Hyperparameter Importance (fANOVA)")
        plt.xlabel("Relative Importance")
        plt.ylabel("Hyperparameter")
        plt.tight_layout()
        imp_path = os.path.join(out_dir, "optuna_param_importances.png")
        plt.savefig(imp_path, dpi=180)
        plt.close()
    except Exception as e:
        print(f"[WARN] Could not compute fANOVA parameter importances: {e}")

    print(f"[SAVED] Optimization history plot saved to: {hist_path}")


@measure_time(stage="inference", model_name="LightGBM_Optuna_Tuned", return_duration=True, log_to_csv=True)
def predict_tuned_lgbm(model: lgb.LGBMRegressor, X: pd.DataFrame, n_samples: int | None = None) -> np.ndarray:
    preds = model.predict(X, num_iteration=model.best_iteration_)
    return np.maximum(0.0, np.asarray(preds, dtype=np.float64))


def run_optuna_tuning():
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

    for df_part in [train_df, val_df]:
        for c in cat_cols:
            df_part[c] = df_part[c].astype("int32")

    X_train, y_train = train_df[feature_cols], train_df[target_col].to_numpy(dtype=np.float64)
    X_val, y_val = val_df[feature_cols], val_df[target_col].to_numpy(dtype=np.float64)

    print("=" * 80)
    print(f"OPTUNA HYPERPARAMETER TUNING FOR GLOBAL LIGHTGBM ({N_TRIALS} TRIALS ON TEMPORAL VAL)")
    print("=" * 80)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "regression",
            "metric": "rmse",
            "boosting_type": "gbdt",
            "n_estimators": 2000,
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 150),
            "max_depth": trial.suggest_int("max_depth", 5, 14),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbose": -1,
        }

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="rmse",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )

        val_preds = np.maximum(0.0, model.predict(X_val, num_iteration=model.best_iteration_))
        val_rmse = float(np.sqrt(np.mean((y_val - val_preds) ** 2)))
        trial.set_user_attr("best_iteration", int(model.best_iteration_))
        return val_rmse

    sampler = TPESampler(seed=RANDOM_SEED)
    pruner = MedianPruner(n_startup_trials=8, n_warmup_steps=0)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner, study_name="LightGBM_5G_Energy")

    with Timer(label="Optuna_LightGBM_Study", stage="train") as t_study:
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    print(f"\n[OPTUNA COMPLETE] Best Trial #{study.best_trial.number} | Best Val RMSE: {study.best_value:.4f} kWh")
    print("[BEST PARAMS]:", json.dumps(study.best_params, indent=2))

    # Save study trials CSV, best params JSON, and diagnostic charts
    study.trials_dataframe().to_csv(os.path.join(RESULTS_DIR, "optuna_trials_log.csv"), index=False)
    with open(BEST_PARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_trial_number": study.best_trial.number,
                "best_val_rmse": round(study.best_value, 5),
                "best_iteration": study.best_trial.user_attrs.get("best_iteration"),
                "best_params": study.best_params,
                "tuning_duration_sec": round(t_study.elapsed_sec, 2),
            },
            f,
            indent=2,
        )

    plot_optuna_diagnostics(study, out_dir=RESULTS_DIR)

    # Retrain final Tuned LightGBM model using best hyperparameters
    final_params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "n_estimators": 2500,
        "subsample_freq": 1,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
        **study.best_params,
    }

    with Timer(label="LightGBM_Optuna_Tuned", stage="train") as t_final_tr:
        best_model = lgb.LGBMRegressor(**final_params)
        best_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="rmse",
            categorical_feature=cat_cols,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

    joblib.dump(
        {
            "model": best_model,
            "feature_cols": feature_cols,
            "cat_cols": cat_cols,
            "best_params": study.best_params,
            "best_iteration": best_model.best_iteration_,
        },
        TUNED_MODEL_PATH,
    )
    print(f"[SAVED] Tuned LightGBM model saved to: {TUNED_MODEL_PATH}")

    # Evaluate Tuned Model on Val, Test (Seen), and Unseen Stations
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

        y_pred, infer_sec = predict_tuned_lgbm(best_model, X_eval, n_samples=len(X_eval))

        log_model_results(
            model_name="LightGBM_Optuna_Tuned",
            split_name=split_name,
            y_true=y_eval,
            y_pred=y_pred,
            notes=f"40 Optuna trials | best_iter={best_model.best_iteration_} | fit={t_final_tr.elapsed_sec:.2f}s | infer={infer_sec:.3f}s",
        )

        out_preds = pd.DataFrame({
            ENTITY_COL: df_eval[ENTITY_COL],
            TIME_COL: df_eval[TIME_COL],
            "y_true": y_eval,
            "y_pred": y_pred,
        })
        out_preds.to_parquet(os.path.join(RESULTS_DIR, f"lgbm_tuned_preds_{split_name}.parquet"), index=False)


if __name__ == "__main__":
    run_optuna_tuning()