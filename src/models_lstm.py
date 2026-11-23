# src/models_lstm.py — Member C: 2-Layer Stacked LSTM Forecaster (hidden=128, dropout=0.2, 24h Dense Output)
import os
import torch
import torch.nn as nn

from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import build_and_save_all_windows, WINDOWS_DIR
from src.dataset import create_dataloaders
from src.dl_trainer import train_model, evaluate_dl_model


class LSTMForecaster(nn.Module):
    """
    2-Layer Stacked LSTM architecture for multi-step 24-hour 5G power forecasting:
      Input : (batch, 48, num_features)
      LSTM  : 2 layers, hidden_size=128 (within 64-128 spec), inter-layer dropout=0.2
      Head  : LayerNorm -> Dropout -> Linear(128, 24)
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
        self.lstm = nn.LSTM(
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
        # lstm_out shape: (batch_size, seq_len=48, hidden_size)
        lstm_out, _ = self.lstm(x)
        # Extract final time-step representation h_T
        last_hidden = lstm_out[:, -1, :]
        normed = self.norm(last_hidden)
        dropped = self.head_dropout(normed)
        return self.fc_out(dropped)


def run_lstm_pipeline():
    set_global_seed(RANDOM_SEED)

    # 1. Build 3D sliding windows if not already exported
    train_npz = os.path.join(WINDOWS_DIR, "train_windows.npz")
    if not os.path.exists(train_npz):
        print("[INFO] Sliding windows not found. Generating (samples, 48, features) -> (samples, 24)...")
        build_and_save_all_windows()

    # 2. Load PyTorch DataLoaders (shuffle=True on train windows only)
    dataloaders = create_dataloaders(windows_dir=WINDOWS_DIR, batch_size=64, seed=RANDOM_SEED)
    if "train" not in dataloaders or "val" not in dataloaders:
        raise RuntimeError("Missing 'train' or 'val' DataLoader. Ensure ready datasets and windows exist.")

    sample_X, _, _ = next(iter(dataloaders["train"]))
    num_features = sample_X.shape[-1]

    # 3. Initialize 2-Layer LSTM (hidden=128, dropout=0.2, Dense 24)
    model = LSTMForecaster(
        num_features=num_features,
        hidden_size=128,
        num_layers=2,
        dropout=0.2,
        horizon=FORECAST_HORIZON,
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] LSTM_2L_H128 initialized | Input Features: {num_features} | Trainable Params: {total_params:,}")

    # 4. Train using unified trainer (Adam + Huber Loss + ReduceLROnPlateau + Early Stopping)
    best_model, _, train_sec = train_model(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        model_name="LSTM_2L_H128",
        epochs=45,
        lr=1e-3,
        weight_decay=1e-5,
        loss_type="huber",
        patience=8,
        seed=RANDOM_SEED,
    )

    # 5. Evaluate on Val, Test_Seen, and Test_Unseen (unscaled kWh) & log to Leaderboard
    evaluate_dl_model(
        model=best_model,
        dataloaders=dataloaders,
        model_name="LSTM_2L_H128",
        train_sec=train_sec,
    )


if __name__ == "__main__":
    run_lstm_pipeline()