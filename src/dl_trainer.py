# src/dl_trainer.py — Member C: Unified PyTorch Training & Evaluation Framework for Deep Learning Models
import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import RANDOM_SEED
from src.scaling import inverse_transform_target, SCALER_BUNDLE_PATH
from src.metrics import log_model_results
from src.timing import Timer

CHECKPOINTS_DIR = os.path.join("models", "checkpoints")
DL_REPORTS_DIR = os.path.join("reports", "dl_training")

sns.set_theme(style="whitegrid", context="notebook")


def seed_everything(seed: int = RANDOM_SEED):
    """Enforces deterministic reproducibility across Python, NumPy, and PyTorch CPU/CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_loss_function(loss_type: str = "huber", huber_delta: float = 1.0) -> nn.Module:
    """Returns standardized PyTorch regression criterion ('huber', 'mae', or 'mse')."""
    lt = loss_type.strip().lower()
    if lt in {"huber", "smooth_l1"}:
        return nn.HuberLoss(delta=huber_delta)
    if lt in {"mae", "l1"}:
        return nn.L1Loss()
    if lt in {"mse", "l2"}:
        return nn.MSELoss()
    raise ValueError(f"Unsupported loss_type '{loss_type}'. Choose from: 'huber', 'mae', 'mse'.")


def plot_training_history(history_df: pd.DataFrame, model_name: str, save_path: str):
    """Exports Train vs. Validation Loss convergence curve for the technical report."""
    plt.figure(figsize=(10, 4.8))
    plt.plot(history_df["epoch"], history_df["train_loss"], marker="o", markersize=3.5, linewidth=1.8, label="Train Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], marker="s", markersize=3.5, linewidth=1.8, label="Validation Loss")

    best_epoch = int(history_df.loc[history_df["val_loss"].idxmin(), "epoch"])
    best_val = float(history_df["val_loss"].min())
    plt.axvline(best_epoch, color="green", linestyle="--", alpha=0.75, label=f"Best Checkpoint (Epoch {best_epoch}: {best_val:.4f})")

    plt.title(f"{model_name} — Training & Validation Loss Convergence")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (Scaled Target)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str = "DL_Model",
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    loss_type: str = "huber",
    huber_delta: float = 1.0,
    patience: int = 8,
    scheduler_patience: int = 3,
    scheduler_factor: float = 0.5,
    grad_clip: float = 1.0,
    device: torch.device | None = None,
    seed: int = RANDOM_SEED,
) -> tuple[nn.Module, pd.DataFrame, float]:
    """
    Unified Deep Learning training loop with:
      - Adam optimizer + weight decay
      - Configurable MAE or Huber loss
      - ReduceLROnPlateau learning rate scheduler
      - Gradient norm clipping (prevents RNN/Transformer gradient spikes)
      - Early stopping & automatic best checkpoint saving/reloading
      - Per-epoch loss logging (CSV + PNG learning curve)

    Returns:
      (best_model, history_df, total_train_seconds)
    """
    seed_everything(seed)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(DL_REPORTS_DIR, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    criterion = get_loss_function(loss_type=loss_type, huber_delta=huber_delta)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=scheduler_factor,
        patience=scheduler_patience,
        min_lr=1e-6,
    )

    ckpt_path = os.path.join(CHECKPOINTS_DIR, f"{model_name}_best.pt")
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history_records = []

    print("=" * 80)
    print(f"TRAINING {model_name} | Device: {device} | Loss: {loss_type.upper()} | LR: {lr} | Patience: {patience}")
    print("=" * 80)

    with Timer(label=model_name, stage="train") as t_train:
        for epoch in range(1, epochs + 1):
            # --- Training Phase ---
            model.train()
            train_loss_sum = 0.0
            train_samples = 0

            for batch in train_loader:
                X_b, y_b = batch[0].to(device), batch[1].to(device)

                optimizer.zero_grad()
                preds = model(X_b)
                loss = criterion(preds, y_b)
                loss.backward()

                if grad_clip is not None and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

                optimizer.step()

                bs = X_b.size(0)
                train_loss_sum += loss.item() * bs
                train_samples += bs

            avg_train_loss = train_loss_sum / max(1, train_samples)

            # --- Validation Phase ---
            model.eval()
            val_loss_sum = 0.0
            val_samples = 0

            with torch.no_grad():
                for batch in val_loader:
                    X_v, y_v = batch[0].to(device), batch[1].to(device)
                    val_preds = model(X_v)
                    v_loss = criterion(val_preds, y_v)

                    bs_v = X_v.size(0)
                    val_loss_sum += v_loss.item() * bs_v
                    val_samples += bs_v

            avg_val_loss = val_loss_sum / max(1, val_samples)
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(avg_val_loss)

            history_records.append({
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 6),
                "val_loss": round(avg_val_loss, 6),
                "lr": current_lr,
            })

            # --- Checkpoint & Early Stopping Check ---
            improved_flag = ""
            if avg_val_loss < best_val_loss - 1e-6:
                best_val_loss = avg_val_loss
                epochs_no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_name": model_name,
                        "model_state_dict": model.state_dict(),
                        "val_loss": best_val_loss,
                        "loss_type": loss_type,
                    },
                    ckpt_path,
                )
                improved_flag = "  <-- [BEST SAVED]"
            else:
                epochs_no_improve += 1

            print(
                f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.5f} | "
                f"Val Loss: {avg_val_loss:.5f} | LR: {current_lr:.2e}{improved_flag}"
            )

            if epochs_no_improve >= patience:
                print(f"\n[EARLY STOPPING] No validation improvement for {patience} consecutive epochs. Stopping at epoch {epoch}.")
                break

    # Load best checkpoint weights back into model before returning
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"[LOADED] Restored best checkpoint from Epoch {checkpoint['epoch']} (Val Loss: {checkpoint['val_loss']:.5f})")

    history_df = pd.DataFrame(history_records)
    hist_csv = os.path.join(DL_REPORTS_DIR, f"{model_name}_loss_history.csv")
    hist_png = os.path.join(DL_REPORTS_DIR, f"{model_name}_loss_curve.png")
    history_df.to_csv(hist_csv, index=False)
    plot_training_history(history_df, model_name=model_name, save_path=hist_png)

    print(f"[SAVED] Loss history CSV : {hist_csv}")
    print(f"[SAVED] Loss curve PNG   : {hist_png}")
    return model, history_df, t_train.elapsed_sec


def evaluate_dl_model(
    model: nn.Module,
    dataloaders: dict[str, DataLoader],
    model_name: str,
    train_sec: float = 0.0,
    scaler_path: str = SCALER_BUNDLE_PATH,
    device: torch.device | None = None,
):
    """
    Evaluates a trained PyTorch forecasting model across `val`, `test_seen`, and `test_unseen`
    loaders, unscales predictions back to kWh, and logs metrics into `reports/model_leaderboard.md`.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    for split_name in ["val", "test_seen", "test_unseen"]:
        if split_name not in dataloaders:
            continue

        loader = dataloaders[split_name]
        preds_list, trues_raw_list = [], []

        with Timer(label=f"{model_name}_{split_name}", stage="inference") as t_inf:
            with torch.no_grad():
                for batch in loader:
                    X_b = batch[0].to(device)
                    y_raw_b = batch[2].numpy()
                    out_scaled = model(X_b).cpu().numpy()

                    preds_list.append(out_scaled)
                    trues_raw_list.append(y_raw_b)

        y_pred_scaled = np.vstack(preds_list)
        y_true_kwh = np.vstack(trues_raw_list)

        # Convert scaled model outputs back to original kWh units and enforce >= 0
        y_pred_kwh = np.maximum(0.0, inverse_transform_target(y_pred_scaled, scaler_path=scaler_path))

        log_model_results(
            model_name=model_name,
            split_name=split_name,
            y_true=y_true_kwh,
            y_pred=y_pred_kwh,
            notes=f"DL 24h sequence | train={train_sec:.1f}s | infer={t_inf.elapsed_sec:.3f}s",
        )