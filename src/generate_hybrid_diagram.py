import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_PNG = os.path.join("reports", "dl_training", "hybrid_architecture_diagram.png")


def draw_hybrid_architecture_diagram():
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 8.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def draw_box(x, y, w, h, title, subtitle, color="#e8f1fa", edge="#1f77b4"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.6,rounding_size=1.5",
            facecolor=color, edgecolor=edge, linewidth=1.8
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=9, color="#333333")

    def arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#222222", lw=1.6)
        )
        if label:
            ax.text((x1 + x2) / 2 + 1.2, (y1 + y2) / 2, label, fontsize=8.5, color="#444444", va="center")

    ax.text(50, 97, "Task 7.1: Hybrid 1D-CNN + BiLSTM + Residual Skip Architecture", ha="center", fontsize=13.5, fontweight="bold")

    # Input
    draw_box(30, 86, 40, 7.5, "Input Sliding Window X", "Shape: (Batch=64, Seq_Len=48, Features=F)", "#f2f4f7", "#475467")

    # Main Deep Branch (Left/Center)
    draw_box(12, 72, 46, 8, "1. Local Feature Extractor (1D-CNN)", "Conv1d(F -> 64, k=3, p=1) + BatchNorm + GELU | Out: (64, 64, 48)", "#e8f1fa", "#1f77b4")
    draw_box(12, 57, 46, 8.5, "2. Temporal Sequence Encoder (2-Layer BiLSTM)", "BiLSTM(in=64, hidden=64x2, dropout=0.2) | Out: (64, 48, 128)", "#e6f4ea", "#1e8e3e")
    draw_box(12, 42, 46, 8.5, "3. Dual Temporal Pooling & LayerNorm", "Concat[Last Step h_48 (64, 128), Mean Pool (64, 128)] -> (64, 256)", "#fef7e0", "#f29900")
    draw_box(12, 26, 46, 9, "4a. Non-Linear Deep Forecast Head", "Linear(256 -> 64) -> GELU -> Dropout(0.2) -> Linear(64 -> 24) | Out: (64, 24)", "#f3e8fd", "#7b1fa2")

    # Residual Skip Branch (Right)
    draw_box(66, 46, 28, 14, "4b. Residual Skip Path", "Last Step X[:, -1, :] : (64, F)\nLinear(F -> 24)\nPreserves Site Static Baseline", "#fce8e6", "#d93025")

    # Fusion & Output
    draw_box(28, 12, 44, 7.5, "5. Residual Addition (y_deep + y_skip)", "Element-wise Sum: (64, 24) + (64, 24) -> (64, 24)", "#fff3cd", "#b26a00")
    draw_box(32, 1.5, 36, 6.5, "Final 24h Power Forecast (y_hat)", "Output Shape: (Batch=64, Horizon=24) [kWh]", "#d1e7dd", "#0f5132")

    # Connections
    arrow(42, 86, 35, 80.6, "Transpose (B,F,48)")
    arrow(35, 72, 35, 66.1, "Transpose (B,48,64)")
    arrow(35, 57, 35, 51.1)
    arrow(35, 42, 35, 35.6)
    arrow(35, 26, 42, 20.1)

    # Skip connections
    arrow(62, 86, 80, 60.6, "Skip X[:, -1, :]")
    arrow(80, 46, 60, 20.1, "Linear (64, 24)")
    arrow(50, 12, 50, 8.6)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] Hybrid architecture diagram exported to: {OUT_PNG}")


if __name__ == "__main__":
    draw_hybrid_architecture_diagram()