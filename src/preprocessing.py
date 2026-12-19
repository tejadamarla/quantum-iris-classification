"""Data loading, exploration, splitting, and feature scaling for the Iris dataset."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

SPECIES_NAMES = ["Setosa", "Versicolor", "Virginica"]


@dataclass
class PreparedData:
    """Container holding train/test splits, scaled features, and fitted scalers."""

    X_train_raw: np.ndarray
    X_test_raw: np.ndarray
    X_train_classical: np.ndarray
    X_test_classical: np.ndarray
    X_train_quantum: np.ndarray
    X_test_quantum: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    classical_scaler: StandardScaler
    quantum_scaler: MinMaxScaler
    feature_names: list[str]
    target_names: list[str]


def load_iris_dataframe() -> pd.DataFrame:
    """Load the Iris dataset from Scikit-learn as a clean Pandas DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    df["species"] = [SPECIES_NAMES[idx] for idx in iris.target]
    return df


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Build a beginner-friendly summary of the Iris dataset."""
    feature_names = [col for col in df.columns if col not in ("target", "species")]
    class_counts = df["species"].value_counts().reindex(SPECIES_NAMES).to_dict()
    return {
        "num_rows": int(df.shape[0]),
        "num_features": len(feature_names),
        "feature_names": feature_names,
        "target_names": SPECIES_NAMES,
        "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        "missing_values": int(df.isna().sum().sum()),
        "summary_stats": df[feature_names].describe().round(3),
        "sample_records": df.head(10),
    }


def display_dataset_overview(df: pd.DataFrame) -> None:
    """Print dataset information, class distribution, and sample records."""
    summary = get_dataset_summary(df)
    print("=" * 65)
    print("IRIS DATASET OVERVIEW")
    print("=" * 65)
    print(f"Total Samples     : {summary['num_rows']}")
    print(f"Number of Features: {summary['num_features']}")
    print(f"Features          : {', '.join(summary['feature_names'])}")
    print(f"Classes           : {', '.join(summary['target_names'])}")
    print(f"Class Counts      : {summary['class_counts']}")
    print(f"Missing Values    : {summary['missing_values']}")
    print("\nFirst 5 Sample Records:")
    print(df.head(5).to_string(index=False))
    print("\nFeature Summary Statistics:")
    print(summary["summary_stats"].to_string())
    print("=" * 65)


def prepare_datasets(
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedData:
    """Split Iris into train/test sets and scale features for classical and quantum models.

    The train/test split happens before fitting any scaler so test data never
    leaks into training statistics. Classical SVM uses StandardScaler (zero mean,
    unit variance), while the quantum feature map uses MinMaxScaler into [0, pi]
    so each measurement maps cleanly to a qubit rotation angle.
    """
    df = load_iris_dataframe()
    feature_names = [col for col in df.columns if col not in ("target", "species")]
    X = df[feature_names].to_numpy(dtype=float)
    y = df["target"].to_numpy(dtype=int)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    classical_scaler = StandardScaler()
    X_train_classical = classical_scaler.fit_transform(X_train_raw)
    X_test_classical = classical_scaler.transform(X_test_raw)

    quantum_scaler = MinMaxScaler(feature_range=(0.0, float(np.pi)))
    X_train_quantum = quantum_scaler.fit_transform(X_train_raw)
    X_test_quantum = quantum_scaler.transform(X_test_raw)

    return PreparedData(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train_classical=X_train_classical,
        X_test_classical=X_test_classical,
        X_train_quantum=X_train_quantum,
        X_test_quantum=X_test_quantum,
        y_train=y_train,
        y_test=y_test,
        classical_scaler=classical_scaler,
        quantum_scaler=quantum_scaler,
        feature_names=feature_names,
        target_names=SPECIES_NAMES,
    )


def scale_single_sample(
    features: list[float] | np.ndarray,
    classical_scaler: StandardScaler,
    quantum_scaler: MinMaxScaler,
) -> tuple[np.ndarray, np.ndarray]:
    """Scale one 4-feature Iris measurement for both classical and quantum prediction."""
    sample = np.asarray(features, dtype=float).reshape(1, -1)
    return classical_scaler.transform(sample), quantum_scaler.transform(sample)
