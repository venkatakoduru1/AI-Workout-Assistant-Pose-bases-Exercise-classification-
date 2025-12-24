import numpy as np
from pathlib import Path

DATA_DIR = Path("data/processed")


def load(name):
    path = DATA_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {name}")
    return np.load(path, allow_pickle=True)


def check_array(name, arr):
    print(f"\n{name}")
    print(f"  shape: {arr.shape}")
    print(f"  dtype: {arr.dtype}")

    if isinstance(arr, np.ndarray):
        if arr.size == 0:
            raise ValueError(f"{name} is empty")

        if np.isnan(arr).any():
            raise ValueError(f"{name} contains NaNs")

        if np.isinf(arr).any():
            raise ValueError(f"{name} contains Infs")


def summarize_labels(name, y):
    print(f"\n{name} label summary")
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"  {u:15s} : {c}")
    print(f"  total classes: {len(unique)}")


def main():
    print("=== Loading processed datasets ===")

    X_seq_train_ang = load("X_seq_train_angles.npy")
    y_seq_train_ang = load("y_seq_train_angles.npy")
    X_seq_test_ang = load("X_seq_test_angles.npy")
    y_seq_test_ang = load("y_seq_test_angles.npy")

    X_seq_train_pos = load("X_seq_train_positions.npy")
    y_seq_train_pos = load("y_seq_train_positions.npy")
    X_seq_test_pos = load("X_seq_test_positions.npy")
    y_seq_test_pos = load("y_seq_test_positions.npy")

    X_rep_train_ang = load("X_rep_train_angles.npy")
    y_rep_train_ang = load("y_rep_train_angles.npy")
    X_rep_test_ang = load("X_rep_test_angles.npy")
    y_rep_test_ang = load("y_rep_test_angles.npy")

    X_rep_train_pos = load("X_rep_train_positions.npy")
    y_rep_train_pos = load("y_rep_train_positions.npy")
    X_rep_test_pos = load("X_rep_test_positions.npy")
    y_rep_test_pos = load("y_rep_test_positions.npy")

    # ----------------------------
    # Shape checks
    # ----------------------------
    print("\n=== Shape checks ===")

    check_array("X_seq_train_angles", X_seq_train_ang)
    check_array("X_seq_test_angles", X_seq_test_ang)
    check_array("X_seq_train_positions", X_seq_train_pos)
    check_array("X_seq_test_positions", X_seq_test_pos)

    check_array("X_rep_train_angles", X_rep_train_ang)
    check_array("X_rep_test_angles", X_rep_test_ang)
    check_array("X_rep_train_positions", X_rep_train_pos)
    check_array("X_rep_test_positions", X_rep_test_pos)

    # ----------------------------
    # Label alignment
    # ----------------------------
    print("\n=== Label alignment ===")

    assert len(X_seq_train_ang) == len(y_seq_train_ang)
    assert len(X_seq_test_ang) == len(y_seq_test_ang)
    assert len(X_seq_train_pos) == len(y_seq_train_pos)
    assert len(X_seq_test_pos) == len(y_seq_test_pos)

    assert len(X_rep_train_ang) == len(y_rep_train_ang)
    assert len(X_rep_test_ang) == len(y_rep_test_ang)
    assert len(X_rep_train_pos) == len(y_rep_train_pos)
    assert len(X_rep_test_pos) == len(y_rep_test_pos)

    print("✔ All feature/label counts match")

    # ----------------------------
    # Label summaries
    # ----------------------------
    summarize_labels("Sequence TRAIN (angles)", y_seq_train_ang)
    summarize_labels("Sequence TEST (angles)", y_seq_test_ang)

    summarize_labels("Sequence TRAIN (positions)", y_seq_train_pos)
    summarize_labels("Sequence TEST (positions)", y_seq_test_pos)

    summarize_labels("Rep-wise TRAIN (angles)", y_rep_train_ang)
    summarize_labels("Rep-wise TEST (angles)", y_rep_test_ang)

    summarize_labels("Rep-wise TRAIN (positions)", y_rep_train_pos)
    summarize_labels("Rep-wise TEST (positions)", y_rep_test_pos)

    # ----------------------------
    # Sanity assertions
    # ----------------------------
    print("\n=== Sanity assertions ===")

    assert X_seq_train_ang.ndim == 3
    assert X_seq_train_pos.ndim == 3
    assert X_rep_train_ang.ndim == 2
    assert X_rep_train_pos.ndim == 2

    print("✔ Dimensionality checks passed")
    print("\nAll checks passed. Data is ready for modeling.")


if __name__ == "__main__":
    main()
