# src/models_gru.py — Member C: 2-Layer Stacked GRU Forecaster (Identical Setup to LSTM for Fair Comparison)
import os
import pandas as pd
import torch
import torch.nn as nn

from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import build_and_save_all_windows, WINDOWS_DIR
from src.dataset import create_dataloaders
from src.dl_trainer import train_model, evaluate_dl_model, DL_REPORTS_DIR
from src.metrics import LEADERBOARD_CSV


class GRUForecaster(nn.Module):
    """
    2-Layer Stacked GRU architecture matching `LSTMForecaster` hyperparameters:
      Input : (batch, 48, num_features)
      GRU   : 2 layers, hidden_size=128, inter-layer dropout=0.2
      Head  : LayerNorm -> Dropout(0.2) -> Linear(128, 24)
      Output: (batch, 24)
    """

    def __init__(
        self,
        num_features: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        horizon: int = FORECAST_HORIZON,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head_dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gru_out, _ = self.gru(x)
        last_hidden = gru_out[:, -1, :]
        normed = self.norm(last_hidden)
        dropped = self.head_dropout(normed)
        return self.fc_out(dropped)


def generate_lstm_vs_gru_summary(gru_params: int):
    """Creates a direct head-to-head comparison table between LSTM_2L_H128 and GRU_2L_H128."""
    if not os.path.exists(LEADERBOARD_CSV):
        return

    lb = pd.read_csv(LEADERBOARD_CSV)
    comp = lb[lb["Model"].isin(["LSTM_2L_H128", "GRU_2L_H128"])].sort_values(["Split", "RMSE"])
    if comp.empty:
        return

    os.makedirs(DL_REPORTS_DIR, exist_ok=True)
    md_path = os.path.join(DL_REPORTS_DIR, "lstm_vs_gru_comparison.md")
    lines = [
        "# Head-to-Head Deep Learning Comparison: LSTM vs. GRU (Identical Setup)",
        "",
        f"- **Architecture Parity:** Both models use `2 layers`, `hidden_size = 128`, `dropout = 0.2`, `LayerNorm`, `Linear(128, 24)`, `Adam(lr=1e-3, weight_decay=1e-5)`, `HuberLoss`, `batch_size = 64`, and `seed = {RANDOM_SEED}`.",
        f"- **GRU Trainable Parameters:** `{gru_params:,}` (~25% fewer parameters than LSTM due to 3 gates vs. 4 gates).",
        "",
        comp.to_markdown(index=False),
        "",
    ]
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[SAVED] LSTM vs. GRU comparison summary written to: {md_path}")


def run_gru_pipeline():
    set_global_seed(RANDOM_SEED)

    # 1. Ensure 3D sliding windows exist
    train_npz = os.path.join(WINDOWS_DIR, "train_windows.npz")
    if not os.path.exists(train_npz):
        print("[INFO] Sliding windows not found. Generating (samples, 48, features) -> (samples, 24)...")
        build_and_save_all_windows()

    # 2. Load PyTorch DataLoaders with identical batch_size & seed
    dataloaders = create_dataloaders(windows_dir=WINDOWS_DIR, batch_size=64, seed=RANDOM_SEED)
    if "train" not in dataloaders or "val" not in dataloaders:
        raise RuntimeError("Missing 'train' or 'val' DataLoader. Ensure ready datasets and windows exist.")

    sample_X, _, _ = next(iter(dataloaders["train"]))
    num_features = sample_X.shape[-1]

    # 3. Initialize 2-Layer GRU with identical dimensions to LSTM_2L_H128
    model = GRUForecaster(
        num_features=num_features,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        horizon=FORECAST_HORIZON,
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] GRU_2L_H128 initialized | Input Features: {num_features} | Trainable Params: {total_params:,}")

    # 4. Train with identical optimizer, loss, scheduler, and early stopping
    best_model, _, train_sec = train_model(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        model_name="GRU_2L_H128",
        epochs=45,
        lr=1e-3,
        weight_decay=1e-5,
        loss_type="huber",
        patience=8,
        seed=RANDOM_SEED,
    )

    # 5. Evaluate on Val, Test_Seen, and Test_Unseen & log to Leaderboard
    evaluate_dl_model(
        model=best_model,
        dataloaders=dataloaders,
        model_name="GRU_2L_H128",
        train_sec=train_sec,
    )

    generate_lstm_vs_gru_summary(gru_params=total_params)


if __name__ == "__main__":
    run_gru_pipeline()