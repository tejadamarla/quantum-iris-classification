"""Classical Machine Learning classifier using Scikit-learn SVM."""

import time
from pathlib import Path

import numpy as np
from sklearn.svm import SVC

from src.preprocessing import SPECIES_NAMES
from src.utils import (
    decision_scores_to_percentages,
    format_single_prediction,
    load_object,
    save_object,
)


def build_classical_svm(
    kernel: str = "rbf",
    c_value: float = 1.0,
    random_state: int = 42,
) -> SVC:
    """Create a classical Support Vector Machine (SVM) classifier."""
    return SVC(kernel=kernel, C=c_value, random_state=random_state)


def train_classical_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    kernel: str = "rbf",
    c_value: float = 1.0,
    random_state: int = 42,
) -> tuple[SVC, float]:
    """Train the classical SVM classifier and return (model, training_seconds)."""
    model = build_classical_svm(kernel=kernel, c_value=c_value, random_state=random_state)
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time
    return model, training_time


def predict_classical_svm(
    model: SVC,
    X_scaled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict Iris class indices and relative margin scores using the classical SVM."""
    predictions = model.predict(X_scaled)
    raw_margins = model.decision_function(X_scaled)
    relative_scores = decision_scores_to_percentages(raw_margins)
    return predictions, relative_scores


def predict_single_classical(
    model: SVC,
    X_single_scaled: np.ndarray,
) -> dict[str, object]:
    """Return a structured single-flower prediction dictionary for UI display."""
    preds, scores = predict_classical_svm(model, X_single_scaled)
    return format_single_prediction(preds, scores, SPECIES_NAMES)


def save_classical_model(model: SVC, filepath: str | Path) -> Path:
    """Save the trained classical SVM model to disk."""
    return save_object(model, filepath)


def load_classical_model(filepath: str | Path) -> SVC:
    """Load a saved classical SVM model from disk."""
    return load_object(filepath)
