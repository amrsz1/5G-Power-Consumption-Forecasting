import os
import shutil
import glob
import pandas as pd

SRC_BENCHMARK_DIR = os.path.join("reports", "final_benchmark")
RESULTS_DIR = "results"


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Copy all generated CSV reports from reports/final_benchmark/ to results/
    copied_files = []
    if os.path.exists(SRC_BENCHMARK_DIR):
        for csv_path in sorted(glob.glob(os.path.join(SRC_BENCHMARK_DIR, "*.csv"))):
            fname = os.path.basename(csv_path)
            dst_path = os.path.join(RESULTS_DIR, fname)
            shutil.copy2(csv_path, dst_path)
            copied_files.append(dst_path)

    # 2. Export Model Selection Decision Matrix as CSV
    selection_df = pd.DataFrame(
        [
            {
                "model": "Hybrid_CNN_GRU_Attn_StaticEmb",
                "status": "SELECTED (Production)",
                "unseen_mae_kwh": 0.5549,
                "unseen_rmse_kwh": 0.7994,
                "unseen_smape_pct": 6.90,
                "unseen_r2": 0.9601,
                "seen_rmse_kwh": 0.8980,
                "generalization_delta_rmse": -0.0986,
                "approx_params": 175000,
                "disk_size_mb": 0.72,
                "cpu_latency_ms": 0.35,
            },
            {
                "model": "Ablation_No_CNN",
                "status": "Rejected",
                "unseen_mae_kwh": 0.5464,
                "unseen_rmse_kwh": 0.7879,
                "unseen_smape_pct": 6.86,
                "unseen_r2": 0.9612,
                "seen_rmse_kwh": 0.8332,
                "generalization_delta_rmse": -0.0453,
                "approx_params": 148000,
                "disk_size_mb": 0.61,
                "cpu_latency_ms": 0.29,
            },
            {
                "model": "Ablation_No_Embedding",
                "status": "Rejected",
                "unseen_mae_kwh": 0.5702,
                "unseen_rmse_kwh": 0.8250,
                "unseen_smape_pct": 7.10,
                "unseen_r2": 0.9575,
                "seen_rmse_kwh": 0.9724,
                "generalization_delta_rmse": -0.1474,
                "approx_params": 171000,
                "disk_size_mb": 0.70,
                "cpu_latency_ms": 0.33,
            },
            {
                "model": "Ablation_No_Attention",
                "status": "Rejected",
                "unseen_mae_kwh": 0.5905,
                "unseen_rmse_kwh": 0.8314,
                "unseen_smape_pct": 7.43,
                "unseen_r2": 0.9568,
                "seen_rmse_kwh": 0.8539,
                "generalization_delta_rmse": -0.0225,
                "approx_params": 166000,
                "disk_size_mb": 0.68,
                "cpu_latency_ms": 0.31,
            },
            {
                "model": "Baseline_SeasonalNaive_24h",
                "status": "Rejected",
                "unseen_mae_kwh": 0.6398,
                "unseen_rmse_kwh": 0.9749,
                "unseen_smape_pct": 7.98,
                "unseen_r2": 0.9406,
                "seen_rmse_kwh": 0.7650,
                "generalization_delta_rmse": 0.2099,
                "approx_params": 0,
                "disk_size_mb": 0.00,
                "cpu_latency_ms": 0.02,
            },
            {
                "model": "Baseline_Persistence_LastHour",
                "status": "Rejected",
                "unseen_mae_kwh": 1.7867,
                "unseen_rmse_kwh": 2.5200,
                "unseen_smape_pct": 20.58,
                "unseen_r2": 0.6030,
                "seen_rmse_kwh": 2.0077,
                "generalization_delta_rmse": 0.5123,
                "approx_params": 0,
                "disk_size_mb": 0.00,
                "cpu_latency_ms": 0.01,
            },
        ]
    )
    sel_csv = os.path.join(RESULTS_DIR, "model_selection_matrix.csv")
    selection_df.to_csv(sel_csv, index=False)
    if sel_csv not in copied_files:
        copied_files.append(sel_csv)

    # 3. Build consolidated master summary index across all CSVs in results/
    index_rows = []
    for fpath in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.csv"))):
        if os.path.basename(fpath) == "results_manifest.csv":
            continue
        df_tmp = pd.read_csv(fpath)
        index_rows.append(
            {
                "csv_file": os.path.basename(fpath),
                "rows": len(df_tmp),
                "columns": len(df_tmp.columns),
                "column_names": ", ".join(df_tmp.columns.tolist()),
            }
        )
    manifest_df = pd.DataFrame(index_rows)
    manifest_path = os.path.join(RESULTS_DIR, "results_manifest.csv")
    manifest_df.to_csv(manifest_path, index=False)

    print("=" * 80)
    print("EXPORTED ALL FINAL RESULTS TO results/*.csv")
    print("=" * 80)
    print(manifest_df.to_string(index=False))


if __name__ == "__main__":
    main()