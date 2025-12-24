from pathlib import Path
import json
import numpy as np

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix


DATA_DIR = Path("data/processed")
OUT_DIR = Path("results/metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_label(label: str) -> str:
    return label.strip().lower().replace(" ", "").replace("_", "")


def add_motion_features(X: np.ndarray) -> np.ndarray:
    """
    X: (N, T, D)
    returns: (N, T, 3D) = [x, dx, ddx]
    """
    # dx: difference along time
    dx = np.diff(X, axis=1, prepend=X[:, :1, :])
    # ddx: second difference
    ddx = np.diff(dx, axis=1, prepend=dx[:, :1, :])
    return np.concatenate([X, dx, ddx], axis=2).astype(np.float32)


def fit_standardizer(X_train: np.ndarray):
    """
    Fit mean/std over all frames of training set.
    """
    flat = X_train.reshape(-1, X_train.shape[-1])  # (N*T, D)
    mean = flat.mean(axis=0, keepdims=True).astype(np.float32)
    std = flat.std(axis=0, keepdims=True).astype(np.float32)
    std = np.clip(std, 1e-6, None)
    return mean, std


def apply_standardizer(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    flat = X.reshape(-1, X.shape[-1])
    flat = (flat - mean) / std
    return flat.reshape(X.shape).astype(np.float32)


class NpySeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        if self.X.ndim != 3:
            raise ValueError(f"Expected X (N,T,D), got {self.X.shape}")
        if self.y.ndim != 1:
            raise ValueError(f"Expected y (N,), got {self.y.shape}")
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError(f"N mismatch X:{self.X.shape[0]} y:{self.y.shape[0]}")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return torch.from_numpy(self.X[idx]), torch.tensor(self.y[idx], dtype=torch.long)


class BiLSTMPooledClassifier(nn.Module):
    """
    BiLSTM -> time-mean pooling -> linear head
    """
    def __init__(self, input_dim: int, hidden_dim: int, num_layers: int, num_classes: int, dropout: float = 0.25):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes)
        )

    def forward(self, x):
        # x: (B,T,D)
        out, _ = self.lstm(x)          # out: (B,T,2H)
        pooled = out.mean(dim=1)       # (B,2H)
        pooled = self.norm(pooled)
        return self.head(pooled)       # (B,C)


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        pred = torch.argmax(logits, dim=1)
        ys.append(y.cpu().numpy())
        ps.append(pred.cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=np.arange(num_classes)),
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main():
    set_seed(42)

    # Load sequences
    X_train = np.load(DATA_DIR / "X_seq_train_angles.npy").astype(np.float32)  # (N,T,9)
    X_test  = np.load(DATA_DIR / "X_seq_test_angles.npy").astype(np.float32)

    y_train_raw = np.load(DATA_DIR / "y_seq_train_angles.npy", allow_pickle=True).astype(str)
    y_test_raw  = np.load(DATA_DIR / "y_seq_test_angles.npy", allow_pickle=True).astype(str)

    y_train_raw = np.array([normalize_label(s) for s in y_train_raw])
    y_test_raw  = np.array([normalize_label(s) for s in y_test_raw])

    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test  = le.transform(y_test_raw)

    classes = list(le.classes_)
    num_classes = len(classes)

    print("Classes:", classes)
    print("Num classes:", num_classes)
    print("Raw train X:", X_train.shape, "Raw test X:", X_test.shape)

    # Add motion features
    X_train = add_motion_features(X_train)  # (N,T,27)
    X_test  = add_motion_features(X_test)

    # Normalize using train stats
    mean, std = fit_standardizer(X_train)
    X_train = apply_standardizer(X_train, mean, std)
    X_test  = apply_standardizer(X_test, mean, std)

    # Train/val split from training set (stratified)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    batch_size = 64
    train_loader = DataLoader(NpySeqDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(NpySeqDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(NpySeqDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    _, T, D = X_tr.shape
    print(f"After features+norm: train (N,T,D)=({len(X_tr)},{T},{D})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = BiLSTMPooledClassifier(
        input_dim=D,
        hidden_dim=128,
        num_layers=2,
        num_classes=num_classes,
        dropout=0.30
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()

    # Early stopping
    best_val_bacc = -1.0
    best_state = None
    patience = 5
    bad_epochs = 0

    epochs = 30
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item() * x.size(0)

        train_loss = total_loss / len(train_loader.dataset)

        val_metrics = evaluate(model, val_loader, device, num_classes)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_bacc={val_metrics['balanced_accuracy']:.4f}"
        )

        # track best by balanced accuracy
        if val_metrics["balanced_accuracy"] > best_val_bacc + 1e-4:
            best_val_bacc = val_metrics["balanced_accuracy"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping: no val improvement for {patience} epochs.")
                break

    # Load best
    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, device, num_classes)
    cm = test_metrics["confusion_matrix"]

    print("\n=== BiLSTM Pooled Results (Angles+Motion, Sequence) ===")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print("Confusion Matrix:\n", cm)

    # Save artifacts
    np.save(OUT_DIR / "bilstm_confusion_angles.npy", cm)

    payload = {
        "model": "BiLSTMPooledClassifier",
        "modality": "angles",
        "features": ["angles", "d_angles", "dd_angles"],
        "sequence_length": int(T),
        "feature_dim": int(D),
        "num_classes": int(num_classes),
        "classes": classes,
        "accuracy": test_metrics["accuracy"],
        "balanced_accuracy": test_metrics["balanced_accuracy"],
        "confusion_matrix": cm.tolist(),
        "notes": [
            "Added motion features (1st/2nd temporal derivatives).",
            "Standardized features using training-set frame statistics.",
            "BiLSTM with temporal mean pooling; selected best checkpoint by val balanced accuracy."
        ],
    }

    with open(OUT_DIR / "bilstm_metrics_angles.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    torch.save(
        {"state_dict": model.state_dict(), "label_classes": classes, "mean": mean, "std": std},
        OUT_DIR / "bilstm_angles.pt"
    )

    print("\nSaved:")
    print(" - results/metrics/bilstm_metrics_angles.json")
    print(" - results/metrics/bilstm_confusion_angles.npy")
    print(" - results/metrics/bilstm_angles.pt")


if __name__ == "__main__":
    main()
