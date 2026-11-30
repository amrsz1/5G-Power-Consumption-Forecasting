import os
import json
import pandas as pd
import torch
import torch.nn as nn

from src.config import ENTITY_COL, INPUT_WINDOW, FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.cnn_block import MultiScaleConv1DBlock
from src.attention_block import TemporalAttentionBlock
from src.static_embedding_block import StaticEmbeddingFusionBlock
from src.dense_head import DenseForecastHead
from src.windowing import build_and_save_all_windows, WINDOWS_DIR
from src.dataset import create_dataloaders
from src.dl_trainer import train_model, evaluate_dl_model

READY_TRAIN_PARQUET = os.path.join("data", "processed", "ready", "train.parquet")
STATION_MAP_JSON = os.path.join(WINDOWS_DIR, "station_to_idx.json")


def build_station_static_lookup(num_features: int) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """
    Builds aligned lookup tensors mapping each `station_idx` to its categorical
    `ru_type_idx` and `duplex_idx` so the unified (X, y, station_idx) DataLoader
    can feed StaticEmbeddingFusionBlock seamlessly.
    """
    if not (os.path.exists(READY_TRAIN_PARQUET) and os.path.exists(STATION_MAP_JSON)):
        # Safe fallback lookup if running standalone shape verification
        return (
            torch.zeros(128, dtype=torch.long),
            torch.zeros(128, dtype=torch.long),
            8,
            4,
            128,
        )

    with open(STATION_MAP_JSON, "r", encoding="utf-8") as f:
        station_to_idx = json.load(f)

    train_df = pd.read_parquet(READY_TRAIN_PARQUET)
    station_meta = train_df.groupby(ENTITY_COL, as_index=False).first()

    ru_col = "ru_type_id" if "ru_type_id" in station_meta.columns else "ru_type"
    dup_col = "duplex_mode_id" if "duplex_mode_id" in station_meta.columns else "duplex_mode"

    if station_meta[ru_col].dtype == object:
        station_meta[ru_col] = station_meta[ru_col].astype("category").cat.codes
    if station_meta[dup_col].dtype == object:
        station_meta[dup_col] = station_meta[dup_col].astype("category").cat.codes

    max_station_idx = max(station_to_idx.values()) + 2
    ru_lookup = torch.zeros(max_station_idx, dtype=torch.long)
    dup_lookup = torch.zeros(max_station_idx, dtype=torch.long)

    for _, row in station_meta.iterrows():
        st_id = str(row[ENTITY_COL])
        if st_id in station_to_idx:
            idx = int(station_to_idx[st_id])
            ru_lookup[idx] = int(row[ru_col])
            dup_lookup[idx] = int(row[dup_col])

    num_ru = max(8, int(ru_lookup.max().item()) + 2)
    num_dup = max(4, int(dup_lookup.max().item()) + 2)
    return ru_lookup, dup_lookup, num_ru, num_dup, max_station_idx


class HybridCNNGRUAttentionForecaster(nn.Module):
    """
    Complete Hybrid Architecture for 5G Base Station Energy Forecasting (Member C):
      1. MultiScaleConv1DBlock      : (B, 48, F) -> (B, 48, 64)   [k=3 and k=5 parallel Conv1D]
      2. 2-Layer GRU Encoder        : (B, 48, 64) -> (B, 48, 128)  [hidden_size=128]
      3. TemporalAttentionBlock     : (B, 48, 128) -> context (B, 128) + weights (B, 48)
      4. StaticEmbeddingFusionBlock : context (B, 128) + static embeddings -> fused (B, 160)
      5. DenseForecastHead          : fused (B, 160) + residual skip -> forecast (B, 24)
    """

    def __init__(
        self,
        num_features: int,
        ru_lookup: torch.Tensor,
        dup_lookup: torch.Tensor,
        num_ru_types: int = 8,
        num_duplex_modes: int = 4,
        num_stations: int = 128,
        cnn_channels: int = 64,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        attn_dim: int = 64,
        static_out_dim: int = 32,
        dropout: float = 0.2,
        horizon: int = FORECAST_HORIZON,
    ):
        super().__init__()
        self.register_buffer("ru_lookup", ru_lookup)
        self.register_buffer("dup_lookup", dup_lookup)

        self.cnn_block = MultiScaleConv1DBlock(
            in_features=num_features,
            out_channels=cnn_channels,
            dropout=dropout * 0.75,
        )

        self.gru_encoder = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        self.attention_layer = TemporalAttentionBlock(
            hidden_dim=gru_hidden,
            attn_dim=attn_dim,
            dropout=dropout * 0.5,
        )

        self.static_fusion = StaticEmbeddingFusionBlock(
            context_dim=gru_hidden,
            num_ru_types=num_ru_types,
            num_duplex_modes=num_duplex_modes,
            num_stations=num_stations,
            static_out_dim=static_out_dim,
            dropout=dropout * 0.75,
        )

        self.forecast_head = DenseForecastHead(
            in_dim=gru_hidden + static_out_dim,
            hidden_dim=64,
            horizon=horizon,
            dropout=dropout,
            skip_features_dim=num_features,
        )

        self.last_attention_weights: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        station_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Compatible with both standard `model(x)` calls inside `train_model` and
        explicit `model(x, station_idx)` calls.
        """
        batch_size = x.size(0)
        if station_idx is None:
            station_idx = torch.zeros(batch_size, dtype=torch.long, device=x.device)
        else:
            station_idx = station_idx.long().clamp(0, self.ru_lookup.size(0) - 1)

        ru_idx = self.ru_lookup[station_idx]
        dup_idx = self.dup_lookup[station_idx]

        # 1. Multi-scale Conv1D (k=3, k=5)
        local_feats = self.cnn_block(x)                         # (B, 48, 64)

        # 2. Temporal GRU sequence encoding
        gru_seq, _ = self.gru_encoder(local_feats)              # (B, 48, 128)

        # 3. Temporal Attention over GRU steps
        context_vec, attn_weights = self.attention_layer(gru_seq)  # (B, 128), (B, 48)
        self.last_attention_weights = attn_weights.detach()

        # 4. Static categorical embedding fusion
        fused_vec = self.static_fusion(
            context_vector=context_vec,
            ru_type_idx=ru_idx,
            duplex_idx=dup_idx,
            station_idx=station_idx,
        )                                                       # (B, 160)

        # 5. 24-hour Dense forecast head + residual skip
        y_hat = self.forecast_head(fused_vec, last_step_x=x[:, -1, :])  # (B, 24)
        return y_hat


def run_hybrid_pipeline():
    set_global_seed(RANDOM_SEED)

    train_npz = os.path.join(WINDOWS_DIR, "train_windows.npz")
    if not os.path.exists(train_npz):
        print("[INFO] Sliding windows not found. Building windows (samples, 48, F) -> (samples, 24)...")
        build_and_save_all_windows()

    dataloaders = create_dataloaders(windows_dir=WINDOWS_DIR, batch_size=64, seed=RANDOM_SEED)
    if "train" not in dataloaders or "val" not in dataloaders:
        raise RuntimeError("Missing 'train' or 'val' DataLoader. Run feature engineering & export first.")

    sample_X, _, _ = next(iter(dataloaders["train"]))
    num_features = sample_X.shape[-1]

    ru_lookup, dup_lookup, num_ru, num_dup, num_stations = build_station_static_lookup(num_features)

    model_name = "Hybrid_CNN_GRU_Attn_StaticEmb"
    model = HybridCNNGRUAttentionForecaster(
        num_features=num_features,
        ru_lookup=ru_lookup,
        dup_lookup=dup_lookup,
        num_ru_types=num_ru,
        num_duplex_modes=num_dup,
        num_stations=num_stations,
        cnn_channels=64,
        gru_hidden=128,
        gru_layers=2,
        attn_dim=64,
        static_out_dim=32,
        dropout=0.2,
        horizon=FORECAST_HORIZON,
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[MODEL] {model_name} initialized | "
        f"Input: ({INPUT_WINDOW}, {num_features}) -> Output: ({FORECAST_HORIZON},) | Trainable Params: {total_params:,}"
    )

    best_model, _, train_sec = train_model(
        model=model,
        train_loader=dataloaders["train"],
        val_loader=dataloaders["val"],
        model_name=model_name,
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
        model_name=model_name,
        train_sec=train_sec,
    )


if __name__ == "__main__":
    # End-to-end tensor shape check before training
    ru_lkp, dup_lkp, n_ru, n_dup, n_st = build_station_static_lookup(32)
    test_model = HybridCNNGRUAttentionForecaster(
        num_features=32,
        ru_lookup=ru_lkp,
        dup_lookup=dup_lkp,
        num_ru_types=n_ru,
        num_duplex_modes=n_dup,
        num_stations=n_st,
    )
    x_dummy = torch.randn(64, 48, 32)
    st_dummy = torch.randint(0, 10, (64,))
    out_dummy = test_model(x_dummy, st_dummy)
    assert out_dummy.shape == (64, 24), f"Expected (64, 24), got {out_dummy.shape}"
    print(f"[PASS] Full HybridCNNGRUAttentionForecaster verified: {tuple(x_dummy.shape)} -> {tuple(out_dummy.shape)}")

    run_hybrid_pipeline()