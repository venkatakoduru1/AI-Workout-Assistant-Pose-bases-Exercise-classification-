import json
import re
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FRAME_SIZE = 100


# -----------------------------
# Utilities
# -----------------------------
def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path.resolve()}")


def _read_excel(filename: str) -> pd.DataFrame:
    path = RAW_DIR / filename
    _require_file(path)
    return pd.read_excel(path)


def _get_label_series(df: pd.DataFrame) -> pd.Series:
    if "label" not in df.columns:
        raise ValueError("Expected a 'label' column but did not find one.")
    return df["label"]


def _drop_non_feature_cols(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only numeric features; drop obvious metadata.
    drop_cols = [c for c in ["label", "rep_id", "vedio_id", "video_id", "sample_id", "frame_id"] if c in df.columns]
    feats = df.drop(columns=drop_cols, errors="ignore")
    return feats


def _assert_labels_constant_per_block(labels: np.ndarray, block: int) -> None:
    if len(labels) % block != 0:
        raise ValueError(f"Row count {len(labels)} not divisible by block size {block}.")

    n = len(labels) // block
    for i in range(n):
        chunk = labels[i * block : (i + 1) * block]
        if not np.all(chunk == chunk[0]):
            raise ValueError(
                f"Label is not constant within block {i}. "
                f"Found: {np.unique(chunk)[:5]}..."
            )


def _reshape_framewise_to_sequences(
    df: pd.DataFrame, frame_size: int
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Converts frame-wise table into (N, T, D) sequences by grouping every T rows.
    Returns X, y, feature_names
    """
    labels = _get_label_series(df).astype(str).to_numpy()
    _assert_labels_constant_per_block(labels, frame_size)

    feats_df = _drop_non_feature_cols(df)

    # Ensure all features numeric
    for c in feats_df.columns:
        if not pd.api.types.is_numeric_dtype(feats_df[c]):
            raise ValueError(f"Non-numeric feature column in frame-wise data: {c}")

    X_flat = feats_df.to_numpy(dtype=np.float32)
    y_block = labels[::frame_size]  # one label per sequence

    D = X_flat.shape[1]
    X = X_flat.reshape(-1, frame_size, D)

    return X, y_block, feats_df.columns.tolist()


# -----------------------------
# Rep-wise parsing (string lists)
# -----------------------------
_num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def _parse_list_cell(cell: Any) -> List[float]:
    """
    Parses a cell that looks like "[1.0, 2.0, ...]" into a list of floats.
    Robust to spacing and minor formatting differences.
    """
    if pd.isna(cell):
        return []

    if isinstance(cell, (list, tuple, np.ndarray)):
        return [float(x) for x in cell]

    s = str(cell).strip()
    # Extract all numbers from the string, regardless of brackets/commas
    nums = _num_re.findall(s)
    return [float(x) for x in nums]


def _repwise_to_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Rep-wise files have cells that are string-encoded sequences.
    We summarize each sequence into fixed statistics:
    [mean, std, min, max, range].

    Returns:
      X: (N, D_flat)
      y: (N,)
      feature_meta: dict feature_col -> number of stats (always 5)
    """
    y = _get_label_series(df).astype(str).to_numpy()
    feats_df = _drop_non_feature_cols(df)

    feature_meta: Dict[str, int] = {}
    summarized_cols: List[np.ndarray] = []

    for col in feats_df.columns:
        parsed = feats_df[col].apply(_parse_list_cell)

        stats = []
        for seq in parsed:
            if len(seq) == 0:
                # Extremely defensive: empty sequence fallback
                stats.append([0.0, 0.0, 0.0, 0.0, 0.0])
            else:
                arr = np.asarray(seq, dtype=np.float32)
                stats.append([
                    float(arr.mean()),
                    float(arr.std()),
                    float(arr.min()),
                    float(arr.max()),
                    float(arr.max() - arr.min()),
                ])

        col_stats = np.asarray(stats, dtype=np.float32)  # (N, 5)
        summarized_cols.append(col_stats)
        feature_meta[col] = 5

    # Final feature matrix: (N, num_features * 5)
    X = np.concatenate(summarized_cols, axis=1) if summarized_cols else np.empty((len(y), 0), dtype=np.float32)

    return X, y, feature_meta



def _save_npy(name: str, arr: Any) -> None:
    np.save(OUT_DIR / name, arr)
    shape = getattr(arr, "shape", None)
    print(f"Saved {name} -> {shape if shape is not None else type(arr)}")


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    print("=== Preprocessing: Frame-wise sequences (T=100) ===")

    # Train frame-wise
    train_angles_seq_df = _read_excel("angle_data_frame_size_100.xlsx")
    train_pos_seq_df = _read_excel("postion_data_frame_size_100.xlsx")

    # Test frame-wise
    test_angles_seq_df = _read_excel("test_angle_data_all.xlsx")
    test_pos_seq_df = _read_excel("test_postion_data_all.xlsx")

    X_train_seq_ang, y_train_seq_ang, feat_names_seq_ang = _reshape_framewise_to_sequences(train_angles_seq_df, FRAME_SIZE)
    X_train_seq_pos, y_train_seq_pos, feat_names_seq_pos = _reshape_framewise_to_sequences(train_pos_seq_df, FRAME_SIZE)

    X_test_seq_ang, y_test_seq_ang, _ = _reshape_framewise_to_sequences(test_angles_seq_df, FRAME_SIZE)
    X_test_seq_pos, y_test_seq_pos, _ = _reshape_framewise_to_sequences(test_pos_seq_df, FRAME_SIZE)

    # Sanity: train angles and positions should have same number of sequences? Not guaranteed by your inspection.
    # We will keep them separate and aligned only within their own modality.
    print(f"Train seq (angles): {X_train_seq_ang.shape}, labels: {y_train_seq_ang.shape}")
    print(f"Train seq (positions): {X_train_seq_pos.shape}, labels: {y_train_seq_pos.shape}")
    print(f"Test seq (angles): {X_test_seq_ang.shape}, labels: {y_test_seq_ang.shape}")
    print(f"Test seq (positions): {X_test_seq_pos.shape}, labels: {y_test_seq_pos.shape}")

    _save_npy("X_seq_train_angles.npy", X_train_seq_ang)
    _save_npy("y_seq_train_angles.npy", y_train_seq_ang)
    _save_npy("X_seq_test_angles.npy", X_test_seq_ang)
    _save_npy("y_seq_test_angles.npy", y_test_seq_ang)

    _save_npy("X_seq_train_positions.npy", X_train_seq_pos)
    _save_npy("y_seq_train_positions.npy", y_train_seq_pos)
    _save_npy("X_seq_test_positions.npy", X_test_seq_pos)
    _save_npy("y_seq_test_positions.npy", y_test_seq_pos)

    print("\n=== Preprocessing: Rep-wise static features ===")

    # Train rep-wise
    train_rep_ang_df = _read_excel("angle_rep_wise_data_10_vedioes_each_exersise.xlsx")
    train_rep_pos_df = _read_excel("postion_rep_wise_data_10_vedioes_each_exersise.xlsx")

    # Test rep-wise
    test_rep_ang_df = _read_excel("test_angle_rep_wise_data.xlsx")
    test_rep_pos_df = _read_excel("test_postion_rep_wise_data.xlsx")

    X_train_rep_ang, y_train_rep_ang, rep_ang_lengths = _repwise_to_matrix(train_rep_ang_df)
    X_train_rep_pos, y_train_rep_pos, rep_pos_lengths = _repwise_to_matrix(train_rep_pos_df)

    X_test_rep_ang, y_test_rep_ang, _ = _repwise_to_matrix(test_rep_ang_df)
    X_test_rep_pos, y_test_rep_pos, _ = _repwise_to_matrix(test_rep_pos_df)

    print(f"Train rep (angles): {X_train_rep_ang.shape}, labels: {y_train_rep_ang.shape}")
    print(f"Train rep (positions): {X_train_rep_pos.shape}, labels: {y_train_rep_pos.shape}")
    print(f"Test rep (angles): {X_test_rep_ang.shape}, labels: {y_test_rep_ang.shape}")
    print(f"Test rep (positions): {X_test_rep_pos.shape}, labels: {y_test_rep_pos.shape}")

    _save_npy("X_rep_train_angles.npy", X_train_rep_ang)
    _save_npy("y_rep_train_angles.npy", y_train_rep_ang)
    _save_npy("X_rep_test_angles.npy", X_test_rep_ang)
    _save_npy("y_rep_test_angles.npy", y_test_rep_ang)

    _save_npy("X_rep_train_positions.npy", X_train_rep_pos)
    _save_npy("y_rep_train_positions.npy", y_train_rep_pos)
    _save_npy("X_rep_test_positions.npy", X_test_rep_pos)
    _save_npy("y_rep_test_positions.npy", y_test_rep_pos)

    # Metadata for reproducibility and interpretability
    metadata = {
        "frame_size": FRAME_SIZE,
        "labels_seq_train_angles": sorted(list(set(y_train_seq_ang.tolist()))),
        "labels_seq_train_positions": sorted(list(set(y_train_seq_pos.tolist()))),
        "labels_rep_train_angles": sorted(list(set(y_train_rep_ang.tolist()))),
        "labels_rep_train_positions": sorted(list(set(y_train_rep_pos.tolist()))),
        "seq_feature_names_angles": feat_names_seq_ang,
        "seq_feature_names_positions": feat_names_seq_pos,
        "rep_feature_lengths_angles": rep_ang_lengths,
        "rep_feature_lengths_positions": rep_pos_lengths,
        "notes": [
            "Sequence samples are formed by grouping every 100 consecutive rows.",
            "Rep-wise features are parsed from string-encoded lists and flattened.",
            "Angles and positions are processed as separate datasets; rep-wise fusion is avoided due to lack of alignment keys."
        ],
    }

    with open(OUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved metadata.json")
    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
