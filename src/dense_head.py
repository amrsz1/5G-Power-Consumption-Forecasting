import torch
import torch.nn as nn

from src.config import FORECAST_HORIZON


class DenseForecastHead(nn.Module):
    """
    24-Hour Multi-Horizon Dense Projection Head (Member C):
      - Input : Fused temporal + static embedding vector of shape (B, in_dim) [e.g., (64, 160)]
      - Layers: Linear(in_dim -> hidden_dim) -> LayerNorm -> GELU -> Dropout -> Linear(hidden_dim -> 24)
      - Skip  : Optional linear residual projection from last observed step X[:, -1, :]
      - Output: 24-step energy forecast tensor of shape (B, 24)
    """

    def __init__(
        self,
        in_dim: int = 160,
        hidden_dim: int = 64,
        horizon: int = FORECAST_HORIZON,
        dropout: float = 0.2,
        skip_features_dim: int | None = None,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, horizon),
        )

        self.skip_proj = (
            nn.Linear(skip_features_dim, horizon)
            if skip_features_dim is not None and skip_features_dim > 0
            else None
        )

    def forward(
        self,
        fused_vec: torch.Tensor,
        last_step_x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            fused_vec  : Tensor of shape (batch_size, in_dim)
            last_step_x: Optional tensor of shape (batch_size, skip_features_dim)
        Returns:
            y_hat      : Tensor of shape (batch_size, 24)
        """
        out = self.mlp(fused_vec)
        if self.skip_proj is not None and last_step_x is not None:
            out = out + self.skip_proj(last_step_x)
        return out


if __name__ == "__main__":
    from src.cnn_block import MultiScaleConv1DBlock
    from src.attention_block import TemporalAttentionBlock
    from src.static_embedding_block import StaticEmbeddingFusionBlock

    B, T, F = 64, 48, 32
    x_seq = torch.randn(B, T, F)
    ru_idx = torch.randint(0, 4, (B,))
    dup_idx = torch.randint(0, 2, (B,))
    bs_idx = torch.randint(0, 80, (B,))
    static_cont = torch.randn(B, 4)

    cnn = MultiScaleConv1DBlock(in_features=F, out_channels=64)
    gru = nn.GRU(input_size=64, hidden_size=128, num_layers=2, batch_first=True, dropout=0.2)
    attn = TemporalAttentionBlock(hidden_dim=128, attn_dim=64)
    fusion = StaticEmbeddingFusionBlock(
        context_dim=128,
        num_ru_types=8,
        num_duplex_modes=4,
        num_stations=85,
        num_static_cont=4,
        static_out_dim=32,
    )
    head = DenseForecastHead(in_dim=160, hidden_dim=64, horizon=24, skip_features_dim=F)

    c_out = cnn(x_seq)                         # (64, 48, 64)
    g_seq, _ = gru(c_out)                      # (64, 48, 128)
    ctx, weights = attn(g_seq)                 # (64, 128), (64, 48)
    fused = fusion(ctx, ru_idx, dup_idx, bs_idx, static_cont)  # (64, 160)
    y_hat = head(fused, last_step_x=x_seq[:, -1, :])           # (64, 24)

    assert y_hat.shape == (64, 24), f"Expected (64, 24), got {y_hat.shape}"
    print(
        f"[PASS] Full Modular Pipeline Verified | "
        f"X: {tuple(x_seq.shape)} -> CNN: {tuple(c_out.shape)} -> GRU: {tuple(g_seq.shape)} "
        f"-> Attn: {tuple(ctx.shape)} -> Fused: {tuple(fused.shape)} -> Forecast: {tuple(y_hat.shape)}"
    )