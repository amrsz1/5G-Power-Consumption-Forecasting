# src/tune_dl_optuna.py — Member C: Lightweight Optuna Tuning (hidden_size, dropout, lr, window) for DL Models
import json
import os
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn

try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
except ImportError as exc:
    raise ImportError("optuna is required. Install via: pip install optuna") from exc

from src.config import FORECAST_HORIZON, RANDOM_SEED
from src.reproducibility import set_global_seed
from src.windowing import build_and_save_all_windows, WINDOWS_DIR
from src.dataset import create_dataloaders
from src.dl_trainer import train_model, evaluate_dl_model, get_loss_function, DL_REPORTS_DIR
from src.timing import Timer

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")

BEST_DL_PARAMS_JSON = os.path.join(DL_REPORTS_DIR, "best_dl_params.json")
OPTUNA_DL_HISTORY_PNG = os.path.join(DL_REPORTS_DIR, "dl_optuna_history.png")
OPTUNA_DL_TRIALS_CSV = os.path.join(DL_REPORTS_DIR, "dl_optuna_trials.csv")

N_TRIALS = 12          # Lightweight tuning budget (fast execution)
TRIAL_MAX_EPOCHS = 15  # Short proxy epochs per trial with early stopping & pruning
TRIAL_PATIENCE = 4


class TunableRecurrentForecaster(nn.Module):
    """
    Flexible 2-layer GRU/LSTM forecaster supporting dynamic lookback `window` slicing
    (24h, 36h, or 48h), tunable `hidden_size`, and `dropout`.
    """

    def __init__(
        self,
        num_features: int,
        cell_type: str = "GRU",
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        window_len: int = 48,
        horizon: int = FORECAST_HORIZON,
    ):
        super().__init__()
        self.window_len = window_len
        rnn_cls = nn.GRU if cell_type.upper() == "GRU" else nn.LSTM
        self.rnn = rnn_cls(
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
        if x.size(1) > self.window_len:
            x = x[:, -self.window_len :, :]
        rnn_out, _ = self.rnn(x)
        last_h = rnn_out[:, -1, :]
        return self.fc_out(self.head_dropout(self.norm(last_h)))


def plot_dl_optuna_history(study: optuna.Study, save_path: str):
    """Exports optimization history chart across the lightweight DL trials."""
    df = study.trials_dataframe()
    comp = df[df["state"] == "COMPLETE"].copy()
    if comp.empty:
        return
    comp["best_so_far"] = comp["value"].cummin()

    plt.figure(figsize=(10, 4.5))
    plt.scatter(comp["number"], comp["value"], color="#1f77b4", s=55, alpha=0.75, label="Trial Best Val Huber Loss")
    plt.plot(
        comp["number"],
        comp["best_so_far"],
        color="#d62728",
        linewidth=2.2,
        label=f"Best So Far ({study.best_value:.5f})",
    )
    plt.title(f"Lightweight Optuna Tuning History — Deep Learning ({len(comp)} Completed Trials)")
    plt.xlabel("Trial Number")
    plt.ylabel("Validation Huber Loss (Scaled)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def run_lightweight_dl_tuning(cell_type: str = "GRU"):
    set_global_seed(RANDOM_SEED)
    os.makedirs(DL_REPORTS_DIR, exist_ok=True)

    train_npz = os.path.join(WINDOWS_DIR, "train_windows.npz")
    if not os.path.exists(train_npz):
        build_and_save_all_windows()

    dataloaders = create_dataloaders(windows_dir=WINDOWS_DIR, batch_size=64, seed=RANDOM_SEED)
    train_loader = dataloaders["train"]
    val_loader = dataloaders["val"]

    sample_X, _, _ = next(iter(train_loader))
    num_features = sample_X.shape[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = get_loss_function("huber")

    print("=" * 80)
    print(f"LIGHTWEIGHT OPTUNA TUNING FOR {cell_type} ({N_TRIALS} TRIALS: hidden_size, dropout, lr, window)")
    print(f"Device: {device} | Input Features: {num_features}")
    print("=" * 80)

    def objective(trial: optuna.Trial) -> float:
        set_global_seed(RANDOM_SEED + trial.number)

        hidden_size = trial.suggest_categorical("hidden_size", [64, 96, 128])
        dropout = trial.suggest_float("dropout", 0.10, 0.35, step=0.05)
        lr = trial.suggest_float("lr", 3e-4, 3e-3, log=True)
        window_len = trial.suggest_categorical("window", [24, 36, 48])

        model = TunableRecurrentForecaster(
            num_features=num_features,
            cell_type=cell_type,
            hidden_size=hidden_size,
            num_layers=2,
            dropout=dropout,
            window_len=window_len,
            horizon=FORECAST_HORIZON,
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        best_val = float("inf")
        no_improve = 0

        for epoch in range(1, TRIAL_MAX_EPOCHS + 1):
            model.train()
            for batch in train_loader:
                X_b, y_b = batch[0].to(device), batch[1].to(device)
                optimizer.zero_grad()
                loss = criterion(model(X_b), y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            model.eval()
            v_sum, v_cnt = 0.0, 0
            with torch.no_grad():
                for batch in val_loader:
                    X_v, y_v = batch[0].to(device), batch[1].to(device)
                    v_loss = criterion(model(X_v), y_v)
                    v_sum += v_loss.item() * X_v.size(0)
                    v_cnt += X_v.size(0)

            val_loss = v_sum / max(1, v_cnt)
            trial.report(val_loss, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

            if val_loss < best_val - 1e-6:
                best_val = val_loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= TRIAL_PATIENCE:
                    break

        print(
            f"Trial {trial.number:02d} | hidden={hidden_size:<3d} | dropout={dropout:.2f} | "
            f"lr={lr:.2e} | window={window_len}h -> Best Val Loss: {best_val:.5f}"
        )
        return best_val

    study = optuna.create_study(
        direction="minimize",
        sampler=TPESampler(seed=RANDOM_SEED),
        pruner=MedianPruner(n_startup_trials=4, n_warmup_steps=3),
        study_name=f"Lightweight_DL_{cell_type}",
    )

    with Timer(label=f"Optuna_DL_{cell_type}_Study", stage="train") as t_study:
        study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    best_p = study.best_params
    print("\n" + "=" * 80)
    print(f"[BEST DL TRIAL #{study.best_trial.number}] Best Val Loss: {study.best_value:.5f}")
    print("[BEST HYPERPARAMETERS]:", json.dumps(best_p, indent=2))
    print("=" * 80)

    # Save trials log, best params JSON, and optimization plot
    study.trials_dataframe().to_csv(OPTUNA_DL_TRIALS_CSV, index=False)
    plot_dl_optuna_history(study, save_path=OPTUNA_DL_HISTORY_PNG)

    with open(BEST_DL_PARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cell_type": cell_type,
                "best_trial_number": study.best_trial.number,
                "best_val_huber_loss": round(study.best_value, 6),
                "best_params": best_p,
                "tuning_duration_sec": round(t_study.elapsed_sec, 2),
            },
            f,
            indent=2,
        )

    # Full retraining with best discovered hyperparameters via unified trainer
    tuned_model_name = f"{cell_type}_Optuna_Tuned_W{best_p['window']}_H{best_p['hidden_size']}"
    final_model = TunableRecurrentForecaster(
        num_features=num_features,
        cell_type=cell_type,
        hidden_size=best_p["hidden_size"],
        num_layers=2,
        dropout=best_p["dropout"],
        window_len=best_p["window"],
        horizon=FORECAST_HORIZON,
    )

    best_trained_model, _, final_train_sec = train_model(
        model=final_model,
        train_loader=train_loader,
        val_loader=val_loader,
        model_name=tuned_model_name,
        epochs=45,
        lr=best_p["lr"],
        weight_decay=1e-5,
        loss_type="huber",
        patience=8,
        seed=RANDOM_SEED,
    )

    evaluate_dl_model(
        model=best_trained_model,
        dataloaders=dataloaders,
        model_name=tuned_model_name,
        train_sec=final_train_sec,
    )

    print(f"[SAVED] Best DL Params JSON : {BEST_DL_PARAMS_JSON}")
    print(f"[SAVED] Tuning History PNG  : {OPTUNA_DL_HISTORY_PNG}")


if __name__ == "__main__":
    run_lightweight_dl_tuning(cell_type="GRU")