import os
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.config import INPUT_WINDOW, FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.cnn_block import MultiScaleConv1DBlock
from src.attention_block import TemporalAttentionBlock
from src.static_embedding_block import StaticEmbeddingFusionBlock
from src.dense_head import DenseForecastHead
from src.windowing import build_and_save_all_windows, WINDOWS_DIR
from src.dataset import create_dataloaders
from src.dl_trainer import train_model, evaluate_dl_model
from src.models_hybrid import build_station_static_lookup

RESULTS_CSV = os.path.join("reports", "dl_training", "dl_metrics_summary.csv")
ABLATION_CSV = os.path.join("reports", "dl_training", "hybrid_ablation_results.csv")
ABLATION_PNG = os.path.join("reports", "dl_training", "hybrid_ablation_comparison.png")


class AblatedHybridForecaster(nn.Module):
    """
    Configurable Hybrid Architecture for Ablation Study (Member C):
      - use_cnn       : True -> MultiScaleConv1DBlock | False -> Linear(F -> 64)
      - use_attention : True -> TemporalAttentionBlock | False -> Last GRU hidden state gru_seq[:, -1, :]
      - use_embedding : True -> StaticEmbeddingFusionBlock | False -> Context vector only (128-dim)
    """

    def __init__(
        self,
        num_features: int,
        ru_lookup: torch.Tensor,
        dup_lookup: torch.Tensor,
        num_ru_types: int = 8,
        num_duplex_modes: int = 4,
        num_stations: int = 128,
        use_cnn: bool = True,
        use_attention: bool = True,
        use_embedding: bool = True,
        cnn_channels: int = 64,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        attn_dim: int = 64,
        static_out_dim: int = 32,
        dropout: float = 0.2,
        horizon: int = FORECAST_HORIZON,
    ):
        super().__init__()
        self.use_cnn = use_cnn
        self.use_attention = use_attention
        self.use_embedding = use_embedding

        self.register_buffer("ru_lookup", ru_lookup)
        self.register_buffer("dup_lookup", dup_lookup)

        if self.use_cnn:
            self.input_encoder = MultiScaleConv1DBlock(
                in_features=num_features,
                out_channels=cnn_channels,
                dropout=dropout * 0.75,
            )
        else:
            self.input_encoder = nn.Sequential(
                nn.Linear(num_features, cnn_channels),
                nn.LayerNorm(cnn_channels),
                nn.GELU(),
                nn.Dropout(dropout * 0.75),
            )

        self.gru_encoder = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )

        if self.use_attention:
            self.attention_layer = TemporalAttentionBlock(
                hidden_dim=gru_hidden,
                attn_dim=attn_dim,
                dropout=dropout * 0.5,
            )
        else:
            self.attention_layer = None

        if self.use_embedding:
            self.static_fusion = StaticEmbeddingFusionBlock(
                context_dim=gru_hidden,
                num_ru_types=num_ru_types,
                num_duplex_modes=num_duplex_modes,
                num_stations=num_stations,
                static_out_dim=static_out_dim,
                dropout=dropout * 0.75,
            )
            head_in_dim = gru_hidden + static_out_dim
        else:
            self.static_fusion = None
            head_in_dim = gru_hidden

        self.forecast_head = DenseForecastHead(
            in_dim=head_in_dim,
            hidden_dim=64,
            horizon=horizon,
            dropout=dropout,
            skip_features_dim=num_features,
        )

    def forward(self, x: torch.Tensor, station_idx: torch.Tensor | None = None) -> torch.Tensor:
        batch_size = x.size(0)
        if station_idx is None:
            station_idx = torch.zeros(batch_size, dtype=torch.long, device=x.device)
        else:
            station_idx = station_idx.long().clamp(0, self.ru_lookup.size(0) - 1)

        # 1. Input representation (MultiScaleConv1D vs. Linear baseline)
        seq_feats = self.input_encoder(x)

        # 2. Temporal GRU sequence encoding
        gru_seq, _ = self.gru_encoder(seq_feats)

        # 3. Temporal aggregation (Attention vs. Last step)
        if self.use_attention:
            context_vec, _ = self.attention_layer(gru_seq)
        else:
            context_vec = gru_seq[:, -1, :]

        # 4. Static hardware fusion (Embeddings vs. Context only)
        if self.use_embedding:
            ru_idx = self.ru_lookup[station_idx]
            dup_idx = self.dup_lookup[station_idx]
            fused_vec = self.static_fusion(
                context_vector=context_vec,
                ru_type_idx=ru_idx,
                duplex_idx=dup_idx,
                station_idx=station_idx,
            )
        else:
            fused_vec = context_vec

        # 5. 24-hour Dense forecast head
        return self.forecast_head(fused_vec, last_step_x=x[:, -1, :])


def plot_ablation_results(df: pd.DataFrame):
    os.makedirs(os.path.dirname(ABLATION_PNG), exist_ok=True)
    target_splits = ["test_seen", "test_unseen"]
    sub = df[df["split"].isin(target_splits)].copy()
    if sub.empty:
        return

    variants = [
        "Hybrid_CNN_GRU_Attn_StaticEmb",
        "Ablation_No_Attention",
        "Ablation_No_CNN",
        "Ablation_No_Embedding",
    ]
    sub = sub[sub["model"].isin(variants)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in zip(axes, ["rmse", "smape"], ["RMSE (Lower is Better)", "sMAPE % (Lower is Better)"]):
        pivot = sub.pivot(index="model", columns="split", values=metric).reindex(variants)
        pivot.plot(kind="bar", ax=ax, rot=18, width=0.7)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Hybrid Model Ablation Study (Member C)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ABLATION_PNG, dpi=200)
    plt.close()
    print(f"[SAVED] Ablation chart -> {ABLATION_PNG}")


def run_ablation_study():
    set_global_seed(RANDOM_SEED)
    if not os.path.exists(os.path.join(WINDOWS_DIR, "train_windows.npz")):
        build_and_save_all_windows()

    dataloaders = create_dataloaders(windows_dir=WINDOWS_DIR, batch_size=64, seed=RANDOM_SEED)
    sample_X, _, _ = next(iter(dataloaders["train"]))
    num_features = sample_X.shape[-1]
    ru_lookup, dup_lookup, num_ru, num_dup, num_stations = build_station_static_lookup(num_features)

    ablation_configs = [
        ("Ablation_No_Attention", {"use_cnn": True, "use_attention": False, "use_embedding": True}),
        ("Ablation_No_CNN", {"use_cnn": False, "use_attention": True, "use_embedding": True}),
        ("Ablation_No_Embedding", {"use_cnn": True, "use_attention": True, "use_embedding": False}),
    ]

    for variant_name, flags in ablation_configs:
        print("\n" + "=" * 80)
        print(f"RUNNING ABLATION VARIANT: {variant_name} | Config: {flags}")
        print("=" * 80)
        set_global_seed(RANDOM_SEED)

        model = AblatedHybridForecaster(
            num_features=num_features,
            ru_lookup=ru_lookup,
            dup_lookup=dup_lookup,
            num_ru_types=num_ru,
            num_duplex_modes=num_dup,
            num_stations=num_stations,
            use_cnn=flags["use_cnn"],
            use_attention=flags["use_attention"],
            use_embedding=flags["use_embedding"],
            dropout=0.2,
            horizon=FORECAST_HORIZON,
        )

        best_model, _, train_sec = train_model(
            model=model,
            train_loader=dataloaders["train"],
            val_loader=dataloaders["val"],
            model_name=variant_name,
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
            model_name=variant_name,
            train_sec=train_sec,
        )

    if os.path.exists(RESULTS_CSV):
        all_df = pd.read_csv(RESULTS_CSV)
        ablation_models = [
            "Hybrid_CNN_GRU_Attn_StaticEmb",
            "Ablation_No_Attention",
            "Ablation_No_CNN",
            "Ablation_No_Embedding",
        ]
        ablation_df = all_df[all_df["model"].isin(ablation_models)].copy()
        ablation_df.to_csv(ABLATION_CSV, index=False)
        print(f"\n[SAVED] Complete Ablation Summary CSV -> {ABLATION_CSV}")
        print(ablation_df.to_string(index=False))
        plot_ablation_results(ablation_df)


if __name__ == "__main__":
    run_ablation_study()