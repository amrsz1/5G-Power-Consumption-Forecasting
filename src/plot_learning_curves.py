# src/plot_learning_curves.py — Member C: Learning Curves & Automated Overfitting Diagnostics for All DL Models
import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.dl_trainer import DL_REPORTS_DIR

DIAG_SUBDIR = os.path.join(DL_REPORTS_DIR, "diagnostics")
COMBINED_PNG = os.path.join(DL_REPORTS_DIR, "all_dl_learning_curves.png")
DIAG_REPORT_MD = os.path.join(DL_REPORTS_DIR, "overfitting_diagnosis_report.md")
DIAG_SUMMARY_CSV = os.path.join(DL_REPORTS_DIR, "overfitting_diagnosis_summary.csv")

sns.set_theme(style="whitegrid", context="notebook")


def diagnose_fit_regime(hist_df: pd.DataFrame) -> dict:
    """
    Analyzes train vs. validation loss trajectories to diagnose overfitting,
    underfitting, or well-regularized convergence.
    """
    best_idx = int(hist_df["val_loss"].idxmin())
    best_row = hist_df.loc[best_idx]
    final_row = hist_df.iloc[-1]

    best_epoch = int(best_row["epoch"])
    total_epochs = int(final_row["epoch"])
    best_val_loss = float(best_row["val_loss"])
    train_at_best = float(best_row["train_loss"])

    final_val_loss = float(final_row["val_loss"])
    final_train_loss = float(final_row["train_loss"])

    # Generalization gap at best checkpoint & at final epoch
    gap_at_best = best_val_loss - train_at_best
    rel_gap_best_pct = (gap_at_best / (train_at_best + 1e-12)) * 100.0

    # Post-best validation rebound measures how much val_loss diverged before early stopping triggered
    val_rebound_pct = ((final_val_loss - best_val_loss) / (best_val_loss + 1e-12)) * 100.0
    train_drop_pct = ((float(hist_df["train_loss"].iloc[0]) - train_at_best) / (float(hist_df["train_loss"].iloc[0]) + 1e-12)) * 100.0

    if train_drop_pct < 10.0 and best_val_loss > train_at_best * 1.15:
        status = "Potential Underfitting (Slow Convergence)"
        note = "Training loss decreased by less than 10%; consider higher learning rate or slightly larger capacity."
    elif rel_gap_best_pct > 25.0 or val_rebound_pct > 12.0:
        status = "Overfitting Detected (Caught by Early Stopping)"
        note = f"Val loss diverged after Epoch {best_epoch} (+{val_rebound_pct:.1f}% rebound); checkpoint restoration prevented degradation."
    elif rel_gap_best_pct > 10.0:
        status = "Healthy Fit with Mild Gap (Well-Regularized)"
        note = "Dropout, Weight Decay, and ReduceLROnPlateau kept the generalization gap bounded."
    else:
        status = "Optimal Generalization (Tight Train/Val Alignment)"
        note = "Train and validation losses converged smoothly with minimal generalization gap."

    return {
        "best_epoch": best_epoch,
        "total_epochs": total_epochs,
        "train_loss_at_best": round(train_at_best, 5),
        "best_val_loss": round(best_val_loss, 5),
        "generalization_gap": round(gap_at_best, 5),
        "rel_gap_pct": round(rel_gap_best_pct, 2),
        "post_best_val_rebound_pct": round(val_rebound_pct, 2),
        "diagnosis": status,
        "engineering_note": note,
    }


def plot_single_model_diagnostic(model_name: str, hist_df: pd.DataFrame, diag: dict, save_path: str):
    """Generates a 2-panel diagnostic figure: (Top) Train/Val Loss + Gap shading, (Bottom) LR schedule."""
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)

    epochs = hist_df["epoch"]
    tr = hist_df["train_loss"]
    va = hist_df["val_loss"]

    # Panel 1: Loss Curves & Generalization Gap Shading
    axes[0].plot(epochs, tr, marker="o", markersize=3.5, linewidth=2.0, color="#1f77b4", label="Train Loss")
    axes[0].plot(epochs, va, marker="s", markersize=3.5, linewidth=2.0, color="#d62728", label="Validation Loss")
    axes[0].fill_between(
        epochs,
        tr,
        va,
        where=(va >= tr),
        color="#d62728",
        alpha=0.12,
        interpolate=True,
        label=f"Generalization Gap (At Best = {diag['generalization_gap']:+.4f})",
    )

    axes[0].axvline(
        diag["best_epoch"],
        color="#2ca02c",
        linestyle="--",
        linewidth=1.6,
        label=f"Best Checkpoint: Epoch {diag['best_epoch']} (Val={diag['best_val_loss']:.4f})",
    )
    axes[0].set_ylabel("Huber / MAE Loss (Scaled)")
    axes[0].set_title(f"{model_name} — Learning Curve & Overfitting Diagnosis\n[{diag['diagnosis']}]", fontsize=12)
    axes[0].legend(loc="upper right", fontsize=9)

    # Panel 2: Learning Rate Decay Trajectory
    if "lr" in hist_df.columns:
        axes[1].step(epochs, hist_df["lr"], where="post", color="#9467bd", linewidth=1.8, label="Learning Rate (ReduceLROnPlateau)")
        axes[1].set_yscale("log")
        axes[1].set_ylabel("LR (log)")
        axes[1].legend(loc="upper right", fontsize=8.5)

    axes[1].set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def plot_combined_dl_learning_curves(models_data: dict[str, pd.DataFrame], save_path: str):
    """Plots side-by-side learning curves across all trained Deep Learning architectures on a shared y-axis."""
    n_models = len(models_data)
    if n_models == 0:
        return

    fig, axes = plt.subplots(1, n_models, figsize=(6.2 * n_models, 4.8), sharey=True)
    if n_models == 1:
        axes = [axes]

    for ax, (m_name, df) in zip(axes, models_data.items()):
        best_ep = int(df.loc[df["val_loss"].idxmin(), "epoch"])
        best_v = float(df["val_loss"].min())

        ax.plot(df["epoch"], df["train_loss"], marker="o", markersize=3, linewidth=1.8, color="#1f77b4", label="Train Loss")
        ax.plot(df["epoch"], df["val_loss"], marker="s", markersize=3, linewidth=1.8, color="#d62728", label="Val Loss")
        ax.axvline(best_ep, color="#2ca02c", linestyle="--", linewidth=1.4, label=f"Best Ep {best_ep} ({best_v:.4f})")
        ax.set_title(m_name, fontsize=11.5)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8.5)

    axes[0].set_ylabel("Loss (Scaled Target)")
    plt.suptitle("Deep Learning Architectures — Train vs. Validation Learning Curves Comparison", y=1.03, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()


def run_learning_curves_diagnostics():
    os.makedirs(DIAG_SUBDIR, exist_ok=True)

    history_files = sorted(glob.glob(os.path.join(DL_REPORTS_DIR, "*_loss_history.csv")))
    if not history_files:
        raise FileNotFoundError(
            f"No '*_loss_history.csv' files found in '{DL_REPORTS_DIR}'. "
            "Train at least one DL model (models_lstm.py, models_gru.py, models_transformer.py) first."
        )

    print("=" * 80)
    print(f"GENERATING LEARNING CURVES & OVERFITTING DIAGNOSTICS ({len(history_files)} DL MODELS)")
    print("=" * 80)

    models_data = {}
    summary_rows = []

    for fpath in history_files:
        fname = os.path.basename(fpath)
        model_name = fname.replace("_loss_history.csv", "")
        hist_df = pd.read_csv(fpath)

        diag = diagnose_fit_regime(hist_df)
        diag_fig_path = os.path.join(DIAG_SUBDIR, f"{model_name}_learning_curve_diag.png")
        plot_single_model_diagnostic(model_name, hist_df, diag, save_path=diag_fig_path)

        models_data[model_name] = hist_df
        summary_rows.append({"Model": model_name, **diag})
        print(
            f"[DIAG] {model_name:<26} | Best Ep: {diag['best_epoch']:02d}/{diag['total_epochs']:02d} | "
            f"Best Val: {diag['best_val_loss']:.5f} | Gap: {diag['rel_gap_pct']:+.1f}% | {diag['diagnosis']}"
        )

    # Combined side-by-side plot
    plot_combined_dl_learning_curves(models_data, save_path=COMBINED_PNG)

    # Export summary table & Markdown report
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(DIAG_SUMMARY_CSV, index=False)

    md_lines = [
        "# Deep Learning Curves & Overfitting Diagnosis Report (Member C)",
        "",
        "## 1. Convergence & Generalization Summary Table",
        summary_df.drop(columns=["engineering_note"]).to_markdown(index=False),
        "",
        "## 2. Per-Model Diagnostic Interpretation",
    ]
    for _, r in summary_df.iterrows():
        md_lines.extend([
            f"- **`{r['Model']}` ({r['diagnosis']}):** Converged at Epoch `{r['best_epoch']}` (Train Loss = `{r['train_loss_at_best']}`, Best Val Loss = `{r['best_val_loss']}`, Relative Gap = `{r['rel_gap_pct']:+.2f}%`). {r['engineering_note']}",
        ])

    md_lines.extend([
        "",
        "## 3. Exported Visual Figures",
        f"- **Combined DL Comparison Panel:** `{COMBINED_PNG}`",
        f"- **Individual Diagnostic Charts:** `{DIAG_SUBDIR}/<model>_learning_curve_diag.png`",
    ])

    with open(DIAG_REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n[SAVED] Combined learning curves : {COMBINED_PNG}")
    print(f"[SAVED] Individual diagnostics   : {DIAG_SUBDIR}/")
    print(f"[SAVED] Diagnosis report MD      : {DIAG_REPORT_MD}")


if __name__ == "__main__":
    run_learning_curves_diagnostics()