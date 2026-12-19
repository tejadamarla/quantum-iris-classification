"""Shared helpers for model persistence and margin-to-score normalization."""

from pathlib import Path
from typing import Any

import dill
import numpy as np


def decision_scores_to_percentages(decision_scores: np.ndarray) -> np.ndarray:
    """Convert raw SVM decision margins into normalized percentage-like scores.

    Both Scikit-learn SVC and Qiskit QSVC expose `decision_function`. Applying a
    numerically stable softmax turns those margins into relative confidence
    scores that sum to 100% across the three Iris classes.
    """
    scores = np.asarray(decision_scores, dtype=float)
    if scores.ndim == 1:
        scores = scores.reshape(1, -1)
    shifted = scores - np.max(scores, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)


def format_single_prediction(
    predictions: np.ndarray,
    scores: np.ndarray,
    species_names: list[str],
) -> dict[str, object]:
    """Build a structured prediction dictionary for a single Iris flower."""
    class_idx = int(predictions[0])
    class_scores = {
        species: float(scores[0, idx])
        for idx, species in enumerate(species_names)
    }
    return {
        "class_index": class_idx,
        "species": species_names[class_idx],
        "scores": class_scores,
    }


def save_object(obj: Any, filepath: str | Path) -> Path:
    """Serialize any Python/ML/Qiskit object to disk using dill."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        dill.dump(obj, file)
    return path


def load_object(filepath: str | Path) -> Any:
    """Load a previously serialized object from disk."""
    path = Path(filepath)
    with path.open("rb") as file:
        return dill.load(file)
