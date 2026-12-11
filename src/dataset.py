"""Dataset and DataLoader utilities for the PlantVillage tomato dual-output task."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_metadata(
    metadata_path: Path = PROJECT_ROOT / "data" / "metadata.csv",
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[str]]:
    """Load deduplicated metadata CSV and optionally take a stratified subset for smoke testing."""
    df = pd.read_csv(metadata_path)
    classes = sorted(df["class_name"].unique().tolist())

    if max_samples is not None and max_samples < len(df):
        frac = max_samples / len(df)
        parts = []
        for split_name, split_df in df.groupby("split"):
            n_target = max(len(classes), round(len(split_df) * frac))
            if n_target < len(split_df):
                sub, _ = train_test_split(
                    split_df,
                    train_size=n_target,
                    stratify=split_df["label"],
                    random_state=seed,
                )
                parts.append(sub)
            else:
                parts.append(split_df)
        df = pd.concat(parts, ignore_index=True)

    return df, classes


class TomatoLeafDataset(Dataset):
    """Loads resized RGB leaf tensors in [0, 1] along with disease label and severity proxy."""

    def __init__(self, df: pd.DataFrame, root_dir: Path = PROJECT_ROOT, image_size: int = 224) -> None:
        self.filepaths = [root_dir / p for p in df["filepath"].tolist()]
        self.labels = df["label"].astype(int).tolist()
        self.severities = df["severity"].astype(float).tolist()
        self.preprocess = v2.Compose([
            v2.ToImage(),
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
        ])

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with Image.open(self.filepaths[idx]) as img:
            tensor = self.preprocess(img.convert("RGB"))
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        severity = torch.tensor(self.severities[idx], dtype=torch.float32)
        return tensor, label, severity


def make_dataloaders(
    df: pd.DataFrame,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> dict[str, DataLoader]:
    """Build train, val, and test DataLoaders from split metadata."""
    loaders = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split].reset_index(drop=True)
        ds = TomatoLeafDataset(sub)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
        )
    return loaders
