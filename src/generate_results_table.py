# src/generate_results_table.py — Member B: Unified Preliminary Results Matrix (Model × Metrics × Runtime)
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.metrics import LEADERBOARD_CSV
from src.timing import TIMING_LOG_CSV

OUT_MATRIX_CSV = os.path.join("reports", "preliminary_results_matrix.csv")
OUT_MATRIX_MD = os.path.join("reports", "preliminary_results_matrix.md")
OUT_CHART_PNG = os.path.join("reports", "preliminary_results_comparison.png")

sns.set_theme(style="whitegrid", context="notebook")


def _extract_time_from_notes(notes_str: str, key: str) -> float | None:
    """Fallback parser to extract `train=12.3s` or `infer=0.45s` from leaderboard notes if not in runtime CSV."""
    if not isinstance(notes_str, str):
        return None
    match = re.search(rf"{key}\s*=\s*([0-9.]+)s", notes_str)
    return float(match.group(1)) if match else None


def build_preliminary_results_table():
    os.makedirs("reports", exist_ok=True)

    if not os.path.exists(LEADERBOARD_CSV):
        raise FileNotFoundError(
            f"Leaderboard file not found at '{LEADERBOARD_CSV}'. Run baselines and models first."
        )

    lb_df = pd.read_csv(LEADERBOARD_CSV)

    # Load runtime benchmarks if available
    train_time_map = {}
    infer_time_map = {}
    latency_map = {}

    if os.path.exists(TIMING_LOG_CSV):
        t_df = pd.read_csv(TIMING_LOG_CSV)
        for _, row in t_df.iterrows():
            m_name = str(row["Model"])
            stage = str(row["Stage"]).lower()
            dur_s = float(row["Duration (s)"])
            lat_ms = row.get("Latency (ms/sample)", np.nan)

            if stage == "train":
                train_time_map[m_name] = dur_s
            elif stage == "inference":
                infer_time_map[m_name] = dur_s
                if pd.notna(lat_ms) and str(lat_ms).strip() != "":
                    latency_map[m_name] = float(lat_ms)

    # Merge metrics with train & inference runtimes per (Model, Split)
    enriched_rows = []
    for _, r in lb_df.iterrows():
        model = str(r["Model"])
        split = str(r["Split"])
        notes = r.get("Notes", "")

        # Match exact model or model+split key in timing logs
        tr_sec = train_time_map.get(model, train_time_map.get(f"{model}_{split}"))
        if tr_sec is None:
            tr_sec = _extract_time_from_notes(notes, "train") or _extract_time_from_notes(notes, "fit")
        if tr_sec is None and "Naive" in model:
            tr_sec = 0.0  # Parameter-free statistical baseline

        inf_sec = infer_time_map.get(f"{model}_{split}", infer_time_map.get(model))
        if inf_sec is None:
            inf_sec = _extract_time_from_notes(notes, "infer")

        lat_ms = latency_map.get(f"{model}_{split}", latency_map.get(model))

        enriched_rows.append({
            "Model": model,
            "Split": split,
            "MAE (kWh)": round(float(r["MAE"]), 4),
            "RMSE (kWh)": round(float(r["RMSE"]), 4),
            "sMAPE (%)": round(float(r["sMAPE (%)"]), 2),
            "R2": round(float(r["R2"]), 4),
            "Train Time (s)": round(tr_sec, 3) if tr_sec is not None else np.nan,
            "Inference Time (s)": round(inf_sec, 4) if inf_sec is not None else np.nan,
            "Latency (ms/sample)": round(lat_ms, 5) if lat_ms is not None else np.nan,
            "Notes": notes,
        })

    master_df = pd.DataFrame(enriched_rows)
    master_df.to_csv(OUT_MATRIX_CSV, index=False)

    # Create clean pivot/grouped tables per Split for clear presentation
    md_sections = [
        "# Preliminary Results Matrix: Model × Evaluation Metrics × Runtime",
        "",
        "All models were evaluated using the unified `evaluate()` function on unscaled energy consumption (**kWh**) and benchmarked with `@measure_time`.",
        "",
    ]

    split_titles = {
        "val": "1. Temporal Validation Set (`val.parquet`)",
        "test_seen": "2. In-Distribution Temporal Test Set (`test.parquet` — Seen Stations)",
        "test_unseen": "3. Out-of-Sample Generalization Set (`unseen_stations.parquet` — 20% Unseen Stations)",
    }

    for sp_key in ["test_seen", "test_unseen", "val"]:
        sub = master_df[master_df["Split"] == sp_key].sort_values("RMSE (kWh)", ascending=True)
        if sub.empty:
            continue

        # Compute % RMSE improvement over SeasonalNaive_24h baseline if present
        naive_row = sub[sub["Model"] == "SeasonalNaive_24h"]
        if not naive_row.empty:
            base_rmse = float(naive_row["RMSE (kWh)"].iloc[0])
            sub = sub.copy()
            sub["vs. Naive24h (%)"] = ((base_rmse - sub["RMSE (kWh)"]) / base_rmse * 100.0).map(lambda x: f"{x:+.1f}%")

        display_cols = [
            c for c in [
                "Model", "MAE (kWh)", "RMSE (kWh)", "sMAPE (%)", "R2",
                "vs. Naive24h (%)", "Train Time (s)", "Inference Time (s)"
            ] if c in sub.columns
        ]
        md_sections.extend([
            f"## {split_titles.get(sp_key, sp_key)}",
            "",
            sub[display_cols].to_markdown(index=False),
            "",
        ])

    with open(OUT_MATRIX_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_sections))

    # Plot Accuracy vs. Runtime visual comparison on `test_seen` (or best available split)
    plot_split = "test_seen" if "test_seen" in master_df["Split"].values else master_df["Split"].iloc[0]
    plot_df = master_df[master_df["Split"] == plot_split].sort_values("RMSE (kWh)", ascending=True).copy()

    if not plot_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))

        sns.barplot(data=plot_df, x="RMSE (kWh)", y="Model", palette="viridis", ax=axes[0])
        axes[0].set_title(f"Model Accuracy Comparison — {plot_split} RMSE (Lower is Better)")
        axes[0].set_xlabel("RMSE (kWh)")
        axes[0].set_ylabel("")
        for idx, val in enumerate(plot_df["RMSE (kWh)"]):
            axes[0].text(val + 0.02, idx, f"{val:.3f}", va="center", fontsize=9)

        # Runtime comparison (Train vs. Inference)
        time_valid = plot_df.dropna(subset=["Train Time (s)"]).copy()
        if not time_valid.empty:
            y_pos = np.arange(len(time_valid))
            axes[1].barh(y_pos, time_valid["Train Time (s)"], color="#dd8452", label="Train / Fit Time (s)")
            axes[1].set_yticks(y_pos)
            axes[1].set_yticklabels(time_valid["Model"])
            axes[1].invert_yaxis()
            axes[1].set_xlabel("Training / Fitting Time (Seconds)")
            axes[1].set_title("Computational Cost: Model Training Time (s)")
            for idx, val in enumerate(time_valid["Train Time (s)"]):
                axes[1].text(val + 0.1, idx, f"{val:.2f}s", va="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(OUT_CHART_PNG, dpi=180)
        plt.close()

    print("=" * 85)
    print("UNIFIED PRELIMINARY RESULTS MATRIX (MODEL × METRICS × RUNTIME)")
    print("=" * 85)
    print(master_df.drop(columns=["Notes"]).to_string(index=False))
    print(f"\n[SAVED] Markdown Report : {OUT_MATRIX_MD}")
    print(f"[SAVED] CSV Matrix      : {OUT_MATRIX_CSV}")
    print(f"[SAVED] Visual Chart    : {OUT_CHART_PNG}")


if __name__ == "__main__":
    build_preliminary_results_table()