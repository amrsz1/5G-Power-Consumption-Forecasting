import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttentionBlock(nn.Module):
    """
    Additive (Bahdanau-style) Temporal Self-Attention over GRU hidden states:
      - Input  : GRU sequence states H of shape (B, T, hidden_dim) [e.g., (64, 48, 128)]
      - Scores : e_t = v^T * tanh(W * h_t + b)
      - Weights: alpha = softmax(e, dim=1) -> shape (B, T), summing to 1.0 across time steps
      - Context: c = sum_{t=1}^T (alpha_t * h_t) -> shape (B, hidden_dim)
      - Returns: Tuple (context_vector, attention_weights)
    """

    def __init__(self, hidden_dim: int = 128, attn_dim: int = 64, dropout: float = 0.1):
        super().__init__()
        self.proj = nn.Linear(hidden_dim, attn_dim)
        self.score_vec = nn.Linear(attn_dim, 1, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, gru_seq_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            gru_seq_out: Tensor of shape (batch_size, seq_len, hidden_dim)
        Returns:
            context_vector   : Tensor of shape (batch_size, hidden_dim)
            attention_weights: Tensor of shape (batch_size, seq_len)
        """
        # Compute unnormalized energy scores across all time steps: (B, T, 1)
        energy = self.score_vec(torch.tanh(self.proj(gru_seq_out)))

        # Normalize along temporal dimension T -> (B, T, 1)
        weights_3d = F.softmax(energy, dim=1)
        weights_3d_drop = self.dropout(weights_3d)

        # Weighted sum over sequence steps: (B, 1, T) @ (B, T, D) -> (B, 1, D) -> (B, D)
        context = torch.bmm(weights_3d_drop.transpose(1, 2), gru_seq_out).squeeze(1)
        context = self.norm(context)

        attention_weights = weights_3d.squeeze(-1)  # (B, T)
        return context, attention_weights


class CNNGRUAttentionEncoder(nn.Module):
    """
    Combines MultiScaleConv1DBlock -> 2-Layer GRU -> TemporalAttentionBlock,
    returning both the attended context vector (B, 128) and per-step weights (B, 48).
    """

    def __init__(
        self,
        num_features: int,
        cnn_channels: int = 64,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        attn_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        from src.cnn_block import MultiScaleConv1DBlock

        self.cnn = MultiScaleConv1DBlock(
            in_features=num_features,
            out_channels=cnn_channels,
            dropout=dropout * 0.75,
        )
        self.gru = nn.GRU(
            input_size=cnn_channels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=dropout if gru_layers > 1 else 0.0,
        )
        self.attention = TemporalAttentionBlock(
            hidden_dim=gru_hidden,
            attn_dim=attn_dim,
            dropout=dropout * 0.5,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        local_feats = self.cnn(x)                  # (B, T, 64)
        gru_seq, _ = self.gru(local_feats)         # (B, T, 128)
        context, weights = self.attention(gru_seq) # (B, 128), (B, T)
        return context, weights


if __name__ == "__main__":
    dummy_x = torch.randn(64, 48, 32)
    encoder = CNNGRUAttentionEncoder(num_features=32, cnn_channels=64, gru_hidden=128, gru_layers=2)
    ctx_vec, attn_w = encoder(dummy_x)

    assert ctx_vec.shape == (64, 128), f"Expected context (64, 128), got {ctx_vec.shape}"
    assert attn_w.shape == (64, 48), f"Expected weights (64, 48), got {attn_w.shape}"
    weight_sums = attn_w.sum(dim=1)
    assert torch.allclose(weight_sums, torch.ones_like(weight_sums), atol=1e-5), "Attention weights must sum to 1"

    print(
        f"[PASS] CNN -> GRU -> Attention verified | "
        f"Context: {tuple(ctx_vec.shape)} | Weights: {tuple(attn_w.shape)} (sum={weight_sums[0].item():.4f})"
    )