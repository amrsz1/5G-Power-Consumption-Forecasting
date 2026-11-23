# src/dataset.py — PyTorch Dataset & DataLoader Factory (Shuffle on Train Windows Only)
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from src.config import RANDOM_SEED

WINDOWS_DIR = os.path.join("data", "processed", "windows")


class EnergyForecastDataset(Dataset):
    """
    PyTorch Dataset wrapping pre-generated 3D sliding windows:
      - X     : FloatTensor of shape (samples, 48, num_features)
      - y     : FloatTensor of shape (samples, 24) [scaled target for training loss]
      - y_raw : FloatTensor of shape (samples, 24) [unscaled kWh target for evaluation]
    """

    def __init__(self, npz_path: str):
        if not os.path.exists(npz_path):
            raise FileNotFoundError(f"Window archive not found at '{npz_path}'. Run src/windowing.py first.")

        data = np.load(npz_path, allow_pickle=True)
        self.X = torch.tensor(data["X"], dtype=torch.float32)
        self.y = torch.tensor(data["y"], dtype=torch.float32)
        self.y_raw = torch.tensor(data["y_raw"], dtype=torch.float32) if "y_raw" in data else self.y.clone()
        self.bs_ids = data["bs_ids"] if "bs_ids" in data else np.array(["unknown"] * len(self.X))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx], self.y_raw[idx]


def create_dataloaders(
    windows_dir: str = WINDOWS_DIR,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = RANDOM_SEED,
) -> dict[str, DataLoader]:
    """
    Builds PyTorch DataLoaders for train, val, test_seen, and test_unseen splits.
    Strictly enforces `shuffle=True` ONLY on training windows and `shuffle=False` on all evaluation splits.
    """
    # Deterministic generator for reproducible window shuffling during training
    generator = torch.Generator()
    generator.manual_seed(seed)

    use_pin_memory = pin_memory and torch.cuda.is_available()
    loaders = {}

    split_configs = {
        "train": {"shuffle": True, "drop_last": False},
        "val": {"shuffle": False, "drop_last": False},
        "test_seen": {"shuffle": False, "drop_last": False},
        "test_unseen": {"shuffle": False, "drop_last": False},
    }

    for split_name, cfg in split_configs.items():
        npz_file = os.path.join(windows_dir, f"{split_name}_windows.npz")
        if not os.path.exists(npz_file):
            print(f"[SKIP] '{npz_file}' not found.")
            continue

        ds = EnergyForecastDataset(npz_file)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=cfg["shuffle"],
            drop_last=cfg["drop_last"],
            num_workers=num_workers,
            pin_memory=use_pin_memory,
            generator=generator if cfg["shuffle"] else None,
        )
        print(
            f"[OK] DataLoader '{split_name:<11}' -> Samples: {len(ds):,} | "
            f"Batches: {len(loaders[split_name]):,} | Batch Size: {batch_size} | Shuffle: {cfg['shuffle']}"
        )

    return loaders


if __name__ == "__main__":
    dataloaders = create_dataloaders(batch_size=64)
    if "train" in dataloaders:
        X_batch, y_batch, y_raw_batch = next(iter(dataloaders["train"]))
        print(f"\nSample Train Batch Shapes -> X: {tuple(X_batch.shape)} | y: {tuple(y_batch.shape)} | y_raw: {tuple(y_raw_batch.shape)}")