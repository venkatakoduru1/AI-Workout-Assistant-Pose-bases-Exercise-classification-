from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


class NpySequenceDataset(Dataset):
    """
    Loads (X, y) from .npy where:
      X: (N, T, D) float32
      y: (N,) int64 (already encoded) OR object/str (handle outside)
    """
    def __init__(self, X_path: Path, y_encoded: np.ndarray):
        self.X = np.load(X_path).astype(np.float32)
        self.y = y_encoded.astype(np.int64)

        if self.X.ndim != 3:
            raise ValueError(f"Expected X to be (N,T,D). Got shape: {self.X.shape}")
        if self.y.ndim != 1:
            raise ValueError(f"Expected y to be (N,). Got shape: {self.y.shape}")
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError(f"N mismatch: X has {self.X.shape[0]} rows, y has {self.y.shape[0]}")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.X[idx])              # (T, D)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y
