from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_knn(
    n_neighbors: int = 5,
    weights: str = "distance",
    metric: str = "euclidean"
):
    """
    KNN classifier with proper feature scaling.
    Intended for rep-wise biomechanical summary features.
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(
                n_neighbors=n_neighbors,
                weights=weights,
                metric=metric
            ))
        ]
    )
