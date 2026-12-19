"""Model evaluation, metrics comparison, confusion matrices, and charts."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    training_time_sec: float,
    inference_time_sec: float,
    class_names: list[str],
) -> dict[str, Any]:
    """Compute classification metrics and confusion matrix for one model."""
    cm = confusion_matrix(y_true, y_pred)
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "training_time_sec": float(training_time_sec),
        "inference_time_sec": float(inference_time_sec),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }


def build_comparison_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a clean Pandas DataFrame comparing all evaluated models."""
    rows = []
    for res in results:
        rows.append(
            {
                "Model": res["model_name"],
                "Accuracy": round(res["accuracy"], 4),
                "Precision (Weighted)": round(res["precision"], 4),
                "Recall (Weighted)": round(res["recall"], 4),
                "F1-Score (Weighted)": round(res["f1_score"], 4),
                "Train Time (s)": round(res["training_time_sec"], 4),
                "Test Inference Time (s)": round(res["inference_time_sec"], 4),
            }
        )
    return pd.DataFrame(rows)


def plot_confusion_matrices(
    results: list[dict[str, Any]],
    class_names: list[str],
    save_path: str | Path,
) -> Path:
    """Plot and save side-by-side confusion matrices for all evaluated models."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]

    cmaps = ["Blues", "Purples"]
    for idx, (ax, res) in enumerate(zip(axes, results)):
        cm = np.array(res["confusion_matrix"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        disp.plot(ax=ax, cmap=cmaps[idx % len(cmaps)], colorbar=False, values_format="d")
        ax.set_title(
            f"{res['model_name']}\nAccuracy: {res['accuracy'] * 100:.2f}%",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label", fontsize=10)
        ax.set_ylabel("True Label", fontsize=10)

    fig.suptitle("Confusion Matrices: Classical SVM vs. Quantum QSVC", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_metrics_comparison(
    results: list[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    """Plot and save a grouped bar chart for Accuracy, Precision, Recall, and F1-Score."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metric_keys = ["accuracy", "precision", "recall", "f1_score"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#2563EB", "#7C3AED"]

    x = np.arange(len(metric_labels))
    width = 0.34

    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, res in enumerate(results):
        values = [res[key] * 100 for key in metric_keys]
        offset = (idx - (len(results) - 1) / 2) * width
        bars = ax.bar(
            x + offset,
            values,
            width,
            label=res["model_name"],
            color=colors[idx % len(colors)],
            alpha=0.9,
        )
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Classification Metrics Comparison (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_accuracy_comparison(
    results: list[dict[str, Any]],
    save_path: str | Path,
) -> Path:
    """Plot and save a side-by-side Accuracy (%) and Training Time (s) chart."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    names = [res["model_name"] for res in results]
    accuracies = [res["accuracy"] * 100 for res in results]
    train_times = [res["training_time_sec"] for res in results]
    colors = ["#2563EB", "#7C3AED"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    bars1 = ax1.bar(names, accuracies, color=colors[: len(names)], width=0.5)
    ax1.set_title("Test Accuracy Comparison (%)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", fontsize=10)
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(
            f"{height:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    bars2 = ax2.bar(names, train_times, color=colors[: len(names)], width=0.5)
    ax2.set_title("Training Time Comparison (Seconds)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Seconds (lower is faster)", fontsize=10)
    max_time = max(train_times) if train_times else 1.0
    ax2.set_ylim(0, max(max_time * 1.25, 1.0))
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(
            f"{height:.3f}s",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )

    fig.suptitle("Accuracy vs. Simulation Runtime", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_evaluation_results(results: list[dict[str, Any]], save_path: str | Path) -> Path:
    """Save evaluation metrics dictionary list as formatted JSON."""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)
    return output_path


def load_evaluation_results(filepath: str | Path) -> list[dict[str, Any]]:
    """Load saved evaluation metrics from JSON."""
    path = Path(filepath)
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)
