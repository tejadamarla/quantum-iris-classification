"""End-to-end training, evaluation, and chart-generation pipeline."""

import time
from pathlib import Path

from src.classical_model import (
    predict_classical_svm,
    save_classical_model,
    train_classical_svm,
)
from src.evaluation import (
    build_comparison_table,
    evaluate_model,
    plot_accuracy_comparison,
    plot_confusion_matrices,
    plot_metrics_comparison,
    save_evaluation_results,
)
from src.preprocessing import (
    SPECIES_NAMES,
    display_dataset_overview,
    load_iris_dataframe,
    prepare_datasets,
)
from src.quantum_model import (
    predict_quantum_classifier,
    save_quantum_model,
    train_quantum_classifier,
)
from src.utils import save_object

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def run_pipeline(
    test_size: float = 0.2,
    random_state: int = 42,
    verbose: bool = True,
) -> dict[str, object]:
    """Run preprocessing, classical SVM, quantum QSVC, evaluation, and artifact saving."""
    df = load_iris_dataframe()
    if verbose:
        display_dataset_overview(df)

    data = prepare_datasets(test_size=test_size, random_state=random_state)
    if verbose:
        print(
            f"\nTrain/Test Split: {len(data.X_train_raw)} training samples, "
            f"{len(data.X_test_raw)} test samples (stratified)."
        )
        print("Training Classical SVM (RBF kernel)...")

    classical_model, classical_train_time = train_classical_svm(
        data.X_train_classical,
        data.y_train,
        random_state=random_state,
    )
    t0 = time.perf_counter()
    classical_preds, _ = predict_classical_svm(classical_model, data.X_test_classical)
    classical_infer_time = time.perf_counter() - t0

    if verbose:
        print(f"Classical SVM trained in {classical_train_time:.4f}s.")
        print("Training Quantum QSVC on local StatevectorSampler simulator (please wait ~45-60s)...")

    quantum_model, feature_map, quantum_train_time = train_quantum_classifier(
        data.X_train_quantum,
        data.y_train,
        reps=1,
        entanglement="full",
        seed=random_state,
    )
    t1 = time.perf_counter()
    quantum_preds, _ = predict_quantum_classifier(quantum_model, data.X_test_quantum)
    quantum_infer_time = time.perf_counter() - t1

    if verbose:
        print(f"Quantum QSVC trained in {quantum_train_time:.2f}s.")

    classical_eval = evaluate_model(
        y_true=data.y_test,
        y_pred=classical_preds,
        model_name="Classical SVM",
        training_time_sec=classical_train_time,
        inference_time_sec=classical_infer_time,
        class_names=SPECIES_NAMES,
    )
    quantum_eval = evaluate_model(
        y_true=data.y_test,
        y_pred=quantum_preds,
        model_name="Quantum QSVC",
        training_time_sec=quantum_train_time,
        inference_time_sec=quantum_infer_time,
        class_names=SPECIES_NAMES,
    )
    results = [classical_eval, quantum_eval]
    comparison_df = build_comparison_table(results)

    save_classical_model(classical_model, MODELS_DIR / "classical_svm.dill")
    save_quantum_model(quantum_model, MODELS_DIR / "quantum_qsvc.dill")
    save_object(data.classical_scaler, MODELS_DIR / "classical_scaler.dill")
    save_object(data.quantum_scaler, MODELS_DIR / "quantum_scaler.dill")

    cm_path = plot_confusion_matrices(results, SPECIES_NAMES, OUTPUTS_DIR / "confusion_matrices.png")
    metrics_path = plot_metrics_comparison(results, OUTPUTS_DIR / "metrics_comparison.png")
    acc_path = plot_accuracy_comparison(results, OUTPUTS_DIR / "accuracy_comparison.png")
    json_path = save_evaluation_results(results, OUTPUTS_DIR / "evaluation_metrics.json")

    if verbose:
        print("\nMODEL COMPARISON SUMMARY")
        print("=" * 65)
        print(comparison_df.to_string(index=False))
        print("=" * 65)
        print(
            "\nScientific Note: On a small 30-sample test split of the 150-sample Iris dataset, "
            "both classical SVM and simulated QSVC achieve high accuracy. "
            "This benchmark does not imply quantum superiority: classical SVM runs orders of "
            "magnitude faster than simulating a quantum circuit on classical hardware."
        )
        print(f"\nSaved models to : {MODELS_DIR}")
        print(f"Saved charts to : {cm_path.name}, {metrics_path.name}, {acc_path.name}")
        print(f"Saved metrics to: {json_path}")

    return {
        "classical_model": classical_model,
        "quantum_model": quantum_model,
        "classical_scaler": data.classical_scaler,
        "quantum_scaler": data.quantum_scaler,
        "feature_map": feature_map,
        "results": results,
        "comparison_df": comparison_df,
    }


if __name__ == "__main__":
    run_pipeline()
