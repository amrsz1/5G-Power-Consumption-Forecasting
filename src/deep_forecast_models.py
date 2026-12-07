from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_sliding_windows(
    series: np.ndarray,
    lookback: int = 24,
    horizon: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    x_list, y_list = [], []
    total_len = len(series)
    for i in range(total_len - lookback - horizon + 1):
        x_win = series[i : i + lookback]
        y_val = series[i + lookback : i + lookback + horizon]
        x_list.append(x_win)
        y_list.append(y_val)
    x_arr = np.asarray(x_list, dtype=np.float32)
    y_arr = np.asarray(y_list, dtype=np.float32)
    if x_arr.ndim == 2:
        x_arr = x_arr[..., np.newaxis]
    if horizon == 1:
        y_arr = y_arr.reshape(-1, 1)
    return x_arr, y_arr


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        horizon: int = 1,
    ) -> None:
        super().__init__()
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        return self.head(last_step)


class GRUForecaster(nn.Module):
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        horizon: int = 1,
    ) -> None:
        super().__init__()
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        return self.head(last_step)


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        input_size: int = 1,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        lookback: int = 24,
        horizon: int = 1,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, lookback, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x) + self.pos_emb[:, : x.size(1), :]
        enc_out = self.encoder(h)
        last_step = enc_out[:, -1, :]
        return self.head(last_step)


def train_and_evaluate_model(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    mean_val: float,
    std_val: float,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: str = "cpu",
) -> Dict[str, object]:
    dev = torch.device(device)
    model = model.to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in train_loader:
            bx = bx.to(dev)
            by = by.to(dev)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        tx = torch.from_numpy(x_test).to(dev)
        pred_scaled = model(tx).cpu().numpy()

    y_true_kwh = y_test * std_val + mean_val
    y_pred_kwh = pred_scaled * std_val + mean_val

    mae = float(np.mean(np.abs(y_true_kwh - y_pred_kwh)))
    rmse = float(np.sqrt(np.mean((y_true_kwh - y_pred_kwh) ** 2)))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "y_true": y_true_kwh.flatten(),
        "y_pred": y_pred_kwh.flatten(),
    }


def run_deep_models_benchmark(
    series: np.ndarray,
    lookback: int = 24,
    horizon: int = 1,
    train_ratio: float = 0.8,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, object]]]:
    set_seed(seed)
    arr = np.asarray(series, dtype=np.float32).flatten()
    split_idx = int(len(arr) * train_ratio)

    train_raw = arr[:split_idx]
    test_raw = arr[split_idx - lookback :]

    mean_val = float(np.mean(train_raw))
    std_val = float(np.std(train_raw)) + 1e-8

    train_scaled = (train_raw - mean_val) / std_val
    test_scaled = (test_raw - mean_val) / std_val

    x_train, y_train = create_sliding_windows(train_scaled, lookback=lookback, horizon=horizon)
    x_test, y_test = create_sliding_windows(test_scaled, lookback=lookback, horizon=horizon)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    models_spec = {
        "LSTM": LSTMForecaster(input_size=1, hidden_size=64, num_layers=2, dropout=0.1, horizon=horizon),
        "GRU": GRUForecaster(input_size=1, hidden_size=64, num_layers=2, dropout=0.1, horizon=horizon),
        "Transformer": TransformerForecaster(
            input_size=1,
            d_model=64,
            nhead=4,
            num_layers=2,
            dim_feedforward=128,
            dropout=0.1,
            lookback=lookback,
            horizon=horizon,
        ),
    }

    summary_rows = []
    details: Dict[str, Dict[str, object]] = {}

    for name, net in models_spec.items():
        res = train_and_evaluate_model(
            model=net,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            mean_val=mean_val,
            std_val=std_val,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
        )
        details[name] = res
        summary_rows.append({"Model": name, "MAE": res["mae"], "RMSE": res["rmse"]})

    summary_df = pd.DataFrame(summary_rows).sort_values("RMSE").reset_index(drop=True)
    return summary_df, details


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    t_steps = np.arange(720)
    diurnal = 8.5 + 3.8 * np.sin(2 * np.pi * (t_steps - 6) / 24.0)
    weekly = 0.8 * np.cos(2 * np.pi * t_steps / 168.0)
    noise = rng.normal(0.0, 0.35, size=len(t_steps))
    sample_power = np.clip(diurnal + weekly + noise, 1.5, 18.0)

    df_res, _ = run_deep_models_benchmark(sample_power, lookback=24, horizon=1, epochs=25)
    print(df_res.to_string(index=False))