"""Quantum Machine Learning classifier using Qiskit QSVC on a local simulator."""

import time
from pathlib import Path

import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import zz_feature_map
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.algorithms import QSVC
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from qiskit_machine_learning.utils import algorithm_globals

from src.preprocessing import SPECIES_NAMES
from src.utils import (
    decision_scores_to_percentages,
    format_single_prediction,
    load_object,
    save_object,
)


def build_quantum_feature_map(
    num_features: int = 4,
    reps: int = 1,
    entanglement: str = "full",
) -> QuantumCircuit:
    """Create a ZZFeatureMap circuit that encodes 4 Iris features into 4 qubits."""
    return zz_feature_map(
        feature_dimension=num_features,
        reps=reps,
        entanglement=entanglement,
    )


def build_quantum_classifier(
    num_features: int = 4,
    reps: int = 1,
    entanglement: str = "full",
    seed: int = 42,
) -> tuple[QSVC, QuantumCircuit]:
    """Create a QSVC model backed by Qiskit's local StatevectorSampler simulator.

    No quantum hardware or cloud API token is needed: StatevectorSampler
    simulates quantum measurements locally on your CPU.
    """
    algorithm_globals.random_seed = seed
    feature_map = build_quantum_feature_map(
        num_features=num_features,
        reps=reps,
        entanglement=entanglement,
    )
    sampler = StatevectorSampler(seed=seed)
    fidelity = ComputeUncompute(sampler=sampler)
    quantum_kernel = FidelityQuantumKernel(
        feature_map=feature_map,
        fidelity=fidelity,
    )
    model = QSVC(quantum_kernel=quantum_kernel, random_state=seed)
    return model, feature_map


def train_quantum_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    reps: int = 1,
    entanglement: str = "full",
    seed: int = 42,
) -> tuple[QSVC, QuantumCircuit, float]:
    """Train the Quantum Support Vector Classifier (QSVC) on simulated quantum states."""
    model, feature_map = build_quantum_classifier(
        num_features=X_train.shape[1],
        reps=reps,
        entanglement=entanglement,
        seed=seed,
    )
    start_time = time.perf_counter()
    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start_time
    return model, feature_map, training_time


def predict_quantum_classifier(
    model: QSVC,
    X_scaled: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict Iris class indices and relative margin scores using the trained QSVC."""
    predictions = model.predict(X_scaled)
    raw_margins = model.decision_function(X_scaled)
    relative_scores = decision_scores_to_percentages(raw_margins)
    return predictions, relative_scores


def predict_single_quantum(
    model: QSVC,
    X_single_scaled: np.ndarray,
) -> dict[str, object]:
    """Return a structured single-flower prediction dictionary for UI display."""
    preds, scores = predict_quantum_classifier(model, X_single_scaled)
    return format_single_prediction(preds, scores, SPECIES_NAMES)


def get_feature_map_text(
    num_features: int = 4,
    reps: int = 1,
    entanglement: str = "full",
) -> str:
    """Return a readable ASCII diagram of the decomposed ZZFeatureMap circuit."""
    feature_map = build_quantum_feature_map(
        num_features=num_features,
        reps=reps,
        entanglement=entanglement,
    )
    return str(feature_map.decompose().draw(output="text", fold=100))


def save_quantum_model(model: QSVC, filepath: str | Path) -> Path:
    """Save the trained QSVC model to disk."""
    return save_object(model, filepath)


def load_quantum_model(filepath: str | Path) -> QSVC:
    """Load a saved QSVC model from disk."""
    return load_object(filepath)
