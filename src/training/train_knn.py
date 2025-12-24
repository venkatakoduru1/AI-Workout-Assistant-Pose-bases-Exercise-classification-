import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from src.models.knn import build_knn

DATA_DIR = Path("data/processed")


def main():
    X_train = np.load(DATA_DIR / "X_rep_train_angles.npy")
    y_train = np.load(DATA_DIR / "y_rep_train_angles.npy", allow_pickle=True)

    X_test = np.load(DATA_DIR / "X_rep_test_angles.npy")
    y_test = np.load(DATA_DIR / "y_rep_test_angles.npy", allow_pickle=True)

    print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    model = build_knn(n_neighbors=5)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    bacc = balanced_accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=np.unique(y_train))

    print("\n=== KNN Results (Angles, Rep-wise) ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Balanced Accuracy: {bacc:.4f}")
    print("Confusion Matrix:\n", cm)


if __name__ == "__main__":
    main()
