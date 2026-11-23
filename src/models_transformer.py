# src/models_transformer.py — Member C: Time-Series Transformer (Positional Encoding + 2 Encoder Layers + 4 Heads + Dense 24)
import gc
import math
import os
import torch
import torch.nn as nn

from src.config import INPUT_WINDOW, FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import build_and_save_all_windows, WINDOWS_DIR
from src.dataset import create_dataloaders
from src.dl_trainer import train_model, evaluate_dl_model


class SinusoidalPositionalEncoding(nn.Module):
    """Injects deterministic sinusoidal positional information into (batch, seq_len, d_model) embeddings."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Register as buffer so it moves automatically with .to(device) without being a learnable parameter
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class TimeSeriesTransformerForecaster(nn.Module):
    """
    Encoder-Only Transformer for 24-hour multi-step 5G energy forecasting:
      1. Input Linear Projection : (batch, seq_len, num_features) -> (batch, seq_len, d_model=64)
      2. Sinusoidal Positional Encoding
      3. TransformerEncoder      : 2 layers (configurable 2-3), nhead=4, Pre-LayerNorm, dropout=0.2
      4. Dense Forecast Head     : LayerNorm -> Dropout -> Linear(64, 24)
      * Includes `max_seq_len` slicing to shrink lookback window (e.g., 48 -> 24) on memory-constrained devices.
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        horizon: int = FORECAST_HORIZON,
        max_seq_len: int = INPUT_WINDOW,
    ):
        super().__init__()
        assert d_model % nhead == 0, f"d_model ({d_model}) must be divisible by nhead ({nhead})"
        self.max_seq_len = max_seq_len

        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model=d_model, max_len=max(128, max_seq_len + 16), dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-LN stabilizes training on time-series windows
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head_norm = nn.LayerNorm(d_model)
        self.head_dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dynamically slice lookback window to `max_seq_len` if memory-reduced mode is active
        if x.size(1) > self.max_seq_len:
            x = x[:, -self.max_seq_len :, :]

        h = self.input_proj(x)
        h = self.pos_encoder(h)
        enc_out = self.transformer_encoder(h)

        # Combine final time step representation with global temporal average pooling
        pooled = 0.5 * enc_out[:, -1, :] + 0.5 * enc_out.mean(dim=1)
        out = self.head_dropout(self.head_norm(pooled))
        return self.fc_out(out)


def run_transformer_pipeline(initial_seq_len: int = INPUT_WINDOW, initial_batch_size: int = 64):
    set_global_seed(RANDOM_SEED)

    # 1. Ensure 3D sliding windows exist
    train_npz = os.path.join(WINDOWS_DIR, "train_windows.npz")
    if not os.path.exists(train_npz):
        print("[INFO] Sliding windows not found. Generating (samples, 48, features) -> (samples, 24)...")
        build_and_save_all_windows()

    # Adaptive retry configurations: Full 48h window first, fallback to compact 24h window if RAM/VRAM is tight
    configs_to_try = [
        {"seq_len": initial_seq_len, "batch_size": initial_batch_size, "tag": f"Transformer_2L_4H_W{initial_seq_len}"},
        {"seq_len": 24, "batch_size": 32, "tag": "Transformer_2L_4H_W24_Compact"},
    ]

    for attempt_idx, cfg in enumerate(configs_to_try):
        try:
            dataloaders = create_dataloaders(
                windows_dir=WINDOWS_DIR,
                batch_size=cfg["batch_size"],
                seed=RANDOM_SEED,
            )
            if "train" not in dataloaders or "val" not in dataloaders:
                raise RuntimeError("Missing 'train' or 'val' DataLoader.")

            sample_X, _, _ = next(iter(dataloaders["train"]))
            num_features = sample_X.shape[-1]

            model = TimeSeriesTransformerForecaster(
                num_features=num_features,
                d_model=64,
                nhead=4,
                num_layers=2,
                dim_feedforward=128,
                dropout=0.2,
                horizon=FORECAST_HORIZON,
                max_seq_len=cfg["seq_len"],
            )

            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(
                f"[MODEL] {cfg['tag']} initialized | Lookback Window: {cfg['seq_len']}h | "
                f"Heads: 4 | Layers: 2 | Trainable Params: {total_params:,}"
            )

            best_model, _, train_sec = train_model(
                model=model,
                train_loader=dataloaders["train"],
                val_loader=dataloaders["val"],
                model_name=cfg["tag"],
                epochs=45,
                lr=1e-3,
                weight_decay=1e-5,
                loss_type="huber",
                patience=8,
                seed=RANDOM_SEED,
            )

            evaluate_dl_model(
                model=best_model,
                dataloaders=dataloaders,
                model_name=cfg["tag"],
                train_sec=train_sec,
            )
            return

        except RuntimeError as err:
            if "out of memory" in str(err).lower() and attempt_idx < len(configs_to_try) - 1:
                print(f"\n[MEMORY WARNING] OOM encountered with window={cfg['seq_len']}h, batch={cfg['batch_size']}.")
                print("[FALLBACK] Shrinking lookback window to 24h and batch_size to 32, clearing cache, and retrying...\n")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            raise


if __name__ == "__main__":
    run_transformer_pipeline()