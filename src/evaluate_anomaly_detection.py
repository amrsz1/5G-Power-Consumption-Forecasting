import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from src.config import RANDOM_SEED
from src.anomaly_detector import load_calibrated_thresholds, get_bounds_for_ru
from src.synthetic_anomaly_injection import inject_synthetic_anomalies

METADATA_PARQUET = os.path.join("data", "processed", "clean.parquet")
ANOMALY_DIR = os.path.join("reports", "anomaly_detection")
RESULTS_DIR = "results"

RESIDUALS_NPZ = os.path.join(ANOMALY_DIR, "normal_residuals_all_splits.npz")
THRESHOLDS_JSON = os.path.join(ANOMALY_DIR, "calibrated_thresholds.json")

EVAL_OVERALL_CSV = os.path.join(ANOMALY_DIR, "task_9_6_precision_recall_f1_overall.csv")
EVAL_BY_TYPE_CSV = os.path.join(ANOMALY_DIR, "task_9_6_precision_recall_f1_by_type.csv")
EVAL_BY_RU_CSV = os.path.join(ANOMALY_DIR, "task_9_6_precision_recall_f1_by_ru.csv")
EVAL_PNG = os.path.join(ANOMALY_DIR, "task_9_6_precision_recall_f1_comparison.png")


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    fpr = float(fp / max(1, (fp + tn)))
    roc_auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1_Score": round(f1, 4),
        "FPR_pct": round(fpr * 100.0, 2),
        "ROC_AUC": round(roc_auc, 4),
        "PR_AUC": round(pr_auc, 4),
    }


def main():
    os.makedirs(ANOMALY_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    archive = np.load(RESIDUALS_NPZ, allow_pickle=True)
    thresholds_cfg = load_calibrated_thresholds(THRESHOLDS_JSON)

    meta_df = pd.read_parquet(METADATA_PARQUET)[["bs_id", "ru_type"]].drop_duplicates(subset=["bs_id"])
    station_ru_map = dict(zip(meta_df["bs_id"].astype(str), meta_df["ru_type"].astype(str)))

    y_clean = archive["test_unseen_actual"]
    y_pred_model = archive["test_unseen_pred"]
    bs_ids = archive["test_unseen_bs_ids"].astype(str)
    start_times = archive["test_unseen_start_times"].astype(str)

    # Inject standardized synthetic anomalies (1% Point + 1% Contextual + 1% Collective = 3% total)
    y_inj, y_true, anom_type = inject_synthetic_anomalies(
        y_actual=y_clean,
        start_times=start_times,
        bs_ids=bs_ids,
        station_ru_map=station_ru_map,
        thresholds_cfg=thresholds_cfg,
        point_ratio=0.01,
        contextual_ratio=0.01,
        collective_ratio=0.01,
        seed=RANDOM_SEED,
    )

    n_win, horizon = y_inj.shape
    ru_arr = np.array([station_ru_map.get(str(bs), "Unknown") for bs in bs_ids])
    by_ru = thresholds_cfg["by_ru_type"]
    global_th = thresholds_cfg["global_validation_thresholds"]

    # Method 1: Hybrid Residual-Based Detector (3-sigma hardware-adaptive)
    res_inj = y_inj - y_pred_model
    res_pred_bin = np.zeros_like(y_true)
    res_score = np.zeros_like(res_inj, dtype=np.float32)

    for idx in range(n_win):
        th_entry = by_ru.get(ru_arr[idx], global_th)
        low, high, mu, sd = get_bounds_for_ru(th_entry, method="3sigma")
        r_row = res_inj[idx]
        res_pred_bin[idx] = ((r_row < low) | (r_row > high)).astype(np.int32)
        res_score[idx] = np.abs((r_row - mu) / sd)

    # Method 2: Isolation Forest Baseline on Core Features
    def build_if_matrix(y_mat: np.ndarray, times_arr: np.ndarray, ru_vec: np.ndarray) -> np.ndarray:
        _, hz = y_mat.shape
        bt = pd.to_datetime(times_arr)
        hrs = np.column_stack([(bt + pd.Timedelta(hours=h)).hour.values for h in range(hz)])
        hr_sin = np.sin(2.0 * np.pi * hrs / 24.0).ravel()
        hr_cos = np.cos(2.0 * np.pi * hrs / 24.0).ravel()
        ru_rep = np.repeat(ru_vec, hz)
        ru_codes = pd.Categorical(ru_rep, categories=sorted(by_ru.keys())).codes.astype(np.float32)
        return np.column_stack([y_mat.ravel(), hr_sin, hr_cos, ru_codes])

    X_val_clean = build_if_matrix(
        archive["val_actual"],
        archive["val_start_times"].astype(str),
        np.array([station_ru_map.get(str(bs), "Unknown") for bs in archive["val_bs_ids"].astype(str)]),
    )
    X_test_inj = build_if_matrix(y_inj, start_times, ru_arr)

    scaler = StandardScaler()
    X_val_sc = scaler.fit_transform(X_val_clean)
    X_test_sc = scaler.transform(X_test_inj)

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.03,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso.fit(X_val_sc)
    if_pred_bin = (iso.predict(X_test_sc) == -1).astype(np.int32).reshape(n_win, horizon)
    if_score = (-iso.decision_function(X_test_sc)).reshape(n_win, horizon)

    # 1. Overall Precision, Recall, F1 Comparison
    yt_flat = y_true.ravel()
    overall_rows = [
        {
            "Method": "Hybrid_Residual_Detector (Ours)",
            **compute_binary_metrics(yt_flat, res_pred_bin.ravel(), res_score.ravel()),
        },
        {
            "Method": "Isolation_Forest (Core Features)",
            **compute_binary_metrics(yt_flat, if_pred_bin.ravel(), if_score.ravel()),
        },
    ]
    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(EVAL_OVERALL_CSV, index=False)
    overall_df.to_csv(os.path.join(RESULTS_DIR, "task_9_6_precision_recall_f1_overall.csv"), index=False)

    # 2. Precision, Recall, F1 Breakdown by Anomaly Category
    type_flat = anom_type.ravel()
    type_rows = []
    for cat in ["point", "contextual", "collective"]:
        eval_mask = (type_flat == "normal") | (type_flat == cat)
        y_sub_true = (type_flat[eval_mask] == cat).astype(int)
        for m_name, pred_arr, sc_arr in [
            ("Hybrid_Residual_Detector", res_pred_bin.ravel()[eval_mask], res_score.ravel()[eval_mask]),
            ("Isolation_Forest", if_pred_bin.ravel()[eval_mask], if_score.ravel()[eval_mask]),
        ]:
            m_stats = compute_binary_metrics(y_sub_true, pred_arr, sc_arr)
            type_rows.append(
                {
                    "Anomaly_Type": cat.upper(),
                    "Method": m_name,
                    "Precision": m_stats["Precision"],
                    "Recall": m_stats["Recall"],
                    "F1_Score": m_stats["F1_Score"],
                    "PR_AUC": m_stats["PR_AUC"],
                }
            )
    by_type_df = pd.DataFrame(type_rows)
    by_type_df.to_csv(EVAL_BY_TYPE_CSV, index=False)
    by_type_df.to_csv(os.path.join(RESULTS_DIR, "task_9_6_precision_recall_f1_by_type.csv"), index=False)

    # 3. Precision, Recall, F1 Breakdown by Hardware RU Type
    ru_expanded = np.repeat(ru_arr, horizon)
    ru_rows = []
    for ru in sorted(np.unique(ru_arr).tolist()):
        rmask = ru_expanded == ru
        for m_name, pred_arr, sc_arr in [
            ("Hybrid_Residual_Detector", res_pred_bin.ravel()[rmask], res_score.ravel()[rmask]),
            ("Isolation_Forest", if_pred_bin.ravel()[rmask], if_score.ravel()[rmask]),
        ]:
            m_stats = compute_binary_metrics(yt_flat[rmask], pred_arr, sc_arr)
            ru_rows.append(
                {
                    "RU_Type": ru,
                    "Method": m_name,
                    "Precision": m_stats["Precision"],
                    "Recall": m_stats["Recall"],
                    "F1_Score": m_stats["F1_Score"],
                }
            )
    by_ru_df = pd.DataFrame(ru_rows)
    by_ru_df.to_csv(EVAL_BY_RU_CSV, index=False)
    by_ru_df.to_csv(os.path.join(RESULTS_DIR, "task_9_6_precision_recall_f1_by_ru.csv"), index=False)

    print("=" * 96)
    print("TASK 9.6: FINAL ANOMALY DETECTION EVALUATION (PRECISION, RECALL, F1-SCORE)")
    print("=" * 96)
    print(overall_df.to_string(index=False))

    print("\n" + "=" * 96)
    print("PRECISION / RECALL / F1-SCORE BY ANOMALY CATEGORY")
    print("=" * 96)
    print(by_type_df.to_string(index=False))

    print("\n" + "=" * 96)
    print("PRECISION / RECALL / F1-SCORE BY HARDWARE RU TYPE")
    print("=" * 96)
    print(by_ru_df.to_string(index=False))

    # Plot 2-Panel Precision / Recall / F1 Comparison Chart
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Panel A: Overall Precision, Recall, F1, PR-AUC Comparison
    metrics_names = ["Precision", "Recall", "F1_Score", "PR_AUC"]
    res_vals = [overall_df.loc[0, m] for m in metrics_names]
    if_vals = [overall_df.loc[1, m] for m in metrics_names]

    x = np.arange(len(metrics_names))
    b1 = axes[0].bar(x - 0.18, res_vals, width=0.35, color="#2ca02c", label="Hybrid Residual Detector (Ours)")
    b2 = axes[0].bar(x + 0.18, if_vals, width=0.35, color="#756bb1", label="Isolation Forest (Baseline)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Precision", "Recall", "F1-Score", "PR-AUC"])
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("Score (0.0 – 1.0) — Higher is Better")
    axes[0].set_title("A. Overall Detection Performance Comparison", fontweight="bold")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    # Panel B: F1-Score Across Anomaly Types (Point vs Contextual vs Collective)
    cats = ["POINT", "CONTEXTUAL", "COLLECTIVE"]
    res_f1s = [
        by_type_df[(by_type_df["Anomaly_Type"] == c) & (by_type_df["Method"] == "Hybrid_Residual_Detector")]["F1_Score"].values[0]
        for c in cats
    ]
    if_f1s = [
        by_type_df[(by_type_df["Anomaly_Type"] == c) & (by_type_df["Method"] == "Isolation_Forest")]["F1_Score"].values[0]
        for c in cats
    ]

    x_c = np.arange(len(cats))
    b3 = axes[1].bar(x_c - 0.18, res_f1s, width=0.35, color="#1f77b4", label="Hybrid Residual Detector (Ours)")
    b4 = axes[1].bar(x_c + 0.18, if_f1s, width=0.35, color="#ff7f0e", label="Isolation Forest (Baseline)")
    axes[1].set_xticks(x_c)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("F1-Score — Higher is Better")
    axes[1].set_title("B. F1-Score Breakdown by Anomaly Category", fontweight="bold")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2.0, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)

    plt.suptitle("Phase 9 — Task 9.6: Precision, Recall, and F1-Score Evaluation", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(EVAL_PNG, dpi=220)
    plt.close()
    print(f"\n[SAVED] Final Evaluation Chart -> {EVAL_PNG}")


if __name__ == "__main__":
    main()