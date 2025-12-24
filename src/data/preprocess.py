import numpy as np
import pandas as pd


def summarize_sequence(seq: list[float]) -> np.ndarray:
    """
    Convert a variable-length sequence into a fixed 5D feature vector.
    """
    arr = np.asarray(seq, dtype=np.float32)

    return np.array([
        arr.mean(),
        arr.std(),
        arr.min(),
        arr.max(),
        arr.max() - arr.min()
    ], dtype=np.float32)


def summarize_rep_dataframe(df: pd.DataFrame):
    """
    Converts a rep-wise dataframe with list-like cells
    into a fixed-size feature matrix.
    """
    y = df["label"].astype(str).to_numpy()

    feature_cols = [
        c for c in df.columns
        if c not in ("label", "rep_id", "vedio_id")
    ]

    features = []

    for _, row in df.iterrows():
        rep_features = []
        for col in feature_cols:
            seq = row[col]
            rep_features.extend(summarize_sequence(seq))
        features.append(rep_features)

    X = np.asarray(features, dtype=np.float32)
    return X, y
