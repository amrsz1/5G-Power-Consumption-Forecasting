import torch
import torch.nn as nn


class MultiScaleConv1DBlock(nn.Module):
    """
    Parallel Multi-Scale 1D Convolutional Feature Extractor (Task 7.2):
      - Branch A: Conv1d(kernel_size=3, padding=1) + BatchNorm1d + ReLU  (captures 3h local transitions)
      - Branch B: Conv1d(kernel_size=5, padding=2) + BatchNorm1d + ReLU  (captures 5h diurnal slopes)
      - Output  : Concatenated temporal feature map (B, T, out_channels)
    """

    def __init__(self, in_features: int, out_channels: int = 64, dropout: float = 0.15):
        super().__init__()
        assert out_channels % 2 == 0, f"out_channels ({out_channels}) must be even to split across kernel=3 and kernel=5 branches."
        branch_channels = out_channels // 2

        self.branch_k3 = nn.Sequential(
            nn.Conv1d(in_channels=in_features, out_channels=branch_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(branch_channels),
            nn.ReLU(inplace=True),
        )

        self.branch_k5 = nn.Sequential(
            nn.Conv1d(in_channels=in_features, out_channels=branch_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(branch_channels),
            nn.ReLU(inplace=True),
        )

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, in_features)
        Returns:
            Tensor of shape (batch_size, seq_len, out_channels)
        """
        # Transpose to channel-first format (B, F, T) for Conv1d
        x_t = x.transpose(1, 2)

        feat_k3 = self.branch_k3(x_t)  # (B, out_channels // 2, T)
        feat_k5 = self.branch_k5(x_t)  # (B, out_channels // 2, T)

        # Concatenate along channel axis -> (B, out_channels, T) and restore (B, T, out_channels)
        merged = torch.cat([feat_k3, feat_k5], dim=1)
        out = self.dropout(merged).transpose(1, 2)
        return out


if __name__ == "__main__":
    # Shape verification sanity check
    dummy_input = torch.randn(64, 48, 32)
    cnn_block = MultiScaleConv1DBlock(in_features=32, out_channels=64, dropout=0.15)
    dummy_output = cnn_block(dummy_input)
    assert dummy_output.shape == (64, 48, 64), f"Unexpected output shape: {dummy_output.shape}"
    print(f"[PASS] MultiScaleConv1DBlock verified | Input: {tuple(dummy_input.shape)} -> Output: {tuple(dummy_output.shape)}")