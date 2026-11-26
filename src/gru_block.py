import torch
import torch.nn as nn


class TemporalGRUEncoder(nn.Module):
    """
    Temporal GRU Encoder Block placed directly after MultiScaleConv1DBlock:
      - Input  : Local CNN feature sequence (B, T, cnn_channels)  [e.g., (64, 48, 64)]
      - Core   : Multi-layer GRU (hidden_size=128, num_layers=2, dropout=0.2)
      - Pooling: Concatenation of final time-step hidden state h_T and global temporal mean
      - Output : Normalized temporal context vector (B, hidden_size * 2) [e.g., (64, 256)]
    """

    def __init__(
        self,
        in_channels: int = 64,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, cnn_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            cnn_features: Tensor of shape (batch_size, seq_len, in_channels) from MultiScaleConv1DBlock
        Returns:
            Tensor of shape (batch_size, hidden_size * 2)
        """
        gru_out, _ = self.gru(cnn_features)           # (B, T, hidden_size)
        last_step = gru_out[:, -1, :]                 # (B, hidden_size)
        mean_pool = gru_out.mean(dim=1)               # (B, hidden_size)
        context = torch.cat([last_step, mean_pool], dim=-1)  # (B, hidden_size * 2)
        return self.dropout(self.norm(context))


if __name__ == "__main__":
    from src.cnn_block import MultiScaleConv1DBlock

    dummy_x = torch.randn(64, 48, 32)
    cnn = MultiScaleConv1DBlock(in_features=32, out_channels=64, dropout=0.15)
    gru_block = TemporalGRUEncoder(in_channels=64, hidden_size=128, num_layers=2, dropout=0.2)

    cnn_out = cnn(dummy_x)
    gru_out = gru_block(cnn_out)

    assert cnn_out.shape == (64, 48, 64), f"Unexpected CNN shape: {cnn_out.shape}"
    assert gru_out.shape == (64, 256), f"Unexpected GRU block shape: {gru_out.shape}"
    print(
        f"[PASS] CNN -> GRU pipeline verified | "
        f"Input: {tuple(dummy_x.shape)} -> CNN: {tuple(cnn_out.shape)} -> GRU Context: {tuple(gru_out.shape)}"
    )