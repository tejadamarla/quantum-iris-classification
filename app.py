"""Interactive Streamlit web app for Classical vs. Quantum Iris Classification."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from main import MODELS_DIR, OUTPUTS_DIR, run_pipeline
from src.classical_model import load_classical_model, predict_single_classical
from src.evaluation import build_comparison_table, load_evaluation_results
from src.preprocessing import (
    SPECIES_NAMES,
    get_dataset_summary,
    load_iris_dataframe,
    scale_single_sample,
)
from src.quantum_model import (
    get_feature_map_text,
    load_quantum_model,
    predict_single_quantum,
)
from src.utils import load_object

SAMPLE_PRESETS = {
    "Typical Setosa": (5.1, 3.5, 1.4, 0.2),
    "Typical Versicolor": (6.0, 2.7, 4.2, 1.3),
    "Typical Virginica": (6.7, 3.1, 5.6, 2.4),
}


def artifacts_exist() -> bool:
    """Return True if all trained models, scalers, and evaluation metrics exist."""
    required_files = [
        MODELS_DIR / "classical_svm.dill",
        MODELS_DIR / "quantum_qsvc.dill",
        MODELS_DIR / "classical_scaler.dill",
        MODELS_DIR / "quantum_scaler.dill",
        OUTPUTS_DIR / "evaluation_metrics.json",
        OUTPUTS_DIR / "confusion_matrices.png",
        OUTPUTS_DIR / "metrics_comparison.png",
        OUTPUTS_DIR / "accuracy_comparison.png",
    ]
    return all(path.exists() for path in required_files)


@st.cache_resource
def load_trained_bundle() -> dict[str, object]:
    """Load saved models, scalers, and evaluation metrics (training first if missing)."""
    if not artifacts_exist():
        run_pipeline(verbose=False)

    return {
        "classical_model": load_classical_model(MODELS_DIR / "classical_svm.dill"),
        "quantum_model": load_quantum_model(MODELS_DIR / "quantum_qsvc.dill"),
        "classical_scaler": load_object(MODELS_DIR / "classical_scaler.dill"),
        "quantum_scaler": load_object(MODELS_DIR / "quantum_scaler.dill"),
        "results": load_evaluation_results(OUTPUTS_DIR / "evaluation_metrics.json"),
    }


def render_prediction_card(title: str, subtitle: str, prediction: dict[str, object]) -> None:
    """Render one model's species prediction and relative score chart."""
    st.subheader(title)
    st.caption(subtitle)
    st.success(f"Predicted Species: **{prediction['species']}**")

    scores_dict = prediction["scores"]
    score_df = pd.DataFrame(
        {
            "Species": list(scores_dict.keys()),
            "Relative Score (%)": [round(val * 100, 2) for val in scores_dict.values()],
        }
    ).set_index("Species")
    st.bar_chart(score_df)
    st.caption("Relative scores are softmax-normalized SVM decision margins (sum to 100%).")


def render_dataset_scatter(df: pd.DataFrame, user_features: list[float]) -> plt.Figure:
    """Create a 2-panel scatter plot showing Iris species and the user's input flower."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    palette = {"Setosa": "#2563EB", "Versicolor": "#16A34A", "Virginica": "#9333EA"}

    for species, color in palette.items():
        subset = df[df["species"] == species]
        ax1.scatter(
            subset["sepal length (cm)"],
            subset["sepal width (cm)"],
            label=species,
            color=color,
            alpha=0.75,
        )
        ax2.scatter(
            subset["petal length (cm)"],
            subset["petal width (cm)"],
            label=species,
            color=color,
            alpha=0.75,
        )

    ax1.scatter(
        user_features[0],
        user_features[1],
        color="#DC2626",
        marker="*",
        s=240,
        edgecolor="black",
        label="Your Input",
        zorder=5,
    )
    ax2.scatter(
        user_features[2],
        user_features[3],
        color="#DC2626",
        marker="*",
        s=240,
        edgecolor="black",
        label="Your Input",
        zorder=5,
    )

    ax1.set_title("Sepal Measurements")
    ax1.set_xlabel("Sepal Length (cm)")
    ax1.set_ylabel("Sepal Width (cm)")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.set_title("Petal Measurements")
    ax2.set_xlabel("Petal Length (cm)")
    ax2.set_ylabel("Petal Width (cm)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def init_input_state() -> None:
    """Initialize Streamlit session state with default Iris measurements."""
    defaults = SAMPLE_PRESETS["Typical Setosa"]
    keys = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    for key, val in zip(keys, defaults):
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    """Run the Streamlit web application."""
    st.set_page_config(
        page_title="Quantum ML Iris Flower Classifier",
        page_icon="🌸",
        layout="wide",
    )
    init_input_state()

    st.title("Quantum Machine Learning-Based Iris Flower Classification")
    st.write(
        "Compare a **Classical Support Vector Machine (SVM)** with a **Quantum Support Vector "
        "Classifier (QSVC)** simulated locally with Qiskit."
    )

    with st.spinner("Loading trained models (first launch trains the local simulator if needed)..."):
        bundle = load_trained_bundle()

    with st.sidebar:
        st.header("Flower Measurements")
        st.write("Choose a quick preset or adjust the 4 flower measurements:")

        preset_cols = st.columns(3)
        for col, (label, values) in zip(preset_cols, SAMPLE_PRESETS.items()):
            short_name = label.replace("Typical ", "")
            if col.button(short_name, use_container_width=True):
                st.session_state["sepal_length"] = values[0]
                st.session_state["sepal_width"] = values[1]
                st.session_state["petal_length"] = values[2]
                st.session_state["petal_width"] = values[3]

        with st.form("iris_input_form"):
            sepal_length = st.slider(
                "Sepal Length (cm)", min_value=4.0, max_value=8.0, step=0.1, key="sepal_length"
            )
            sepal_width = st.slider(
                "Sepal Width (cm)", min_value=2.0, max_value=4.5, step=0.1, key="sepal_width"
            )
            petal_length = st.slider(
                "Petal Length (cm)", min_value=1.0, max_value=7.0, step=0.1, key="petal_length"
            )
            petal_width = st.slider(
                "Petal Width (cm)", min_value=0.1, max_value=2.5, step=0.1, key="petal_width"
            )
            st.form_submit_button("Predict Species", type="primary", use_container_width=True)

        st.divider()
        st.subheader("Model Management")
        if st.button("Retrain Both Models", use_container_width=True):
            with st.spinner("Retraining Classical SVM and simulated Quantum QSVC (~45-60s)..."):
                run_pipeline(verbose=False)
                st.cache_resource.clear()
                st.rerun()

    user_features = [sepal_length, sepal_width, petal_length, petal_width]
    x_classical, x_quantum = scale_single_sample(
        user_features,
        bundle["classical_scaler"],
        bundle["quantum_scaler"],
    )
    classical_pred = predict_single_classical(bundle["classical_model"], x_classical)
    quantum_pred = predict_single_quantum(bundle["quantum_model"], x_quantum)

    tab_predict, tab_compare, tab_data, tab_quantum = st.tabs(
        [
            "Live Prediction",
            "Model Comparison & Charts",
            "Dataset Explorer",
            "How Quantum ML Works",
        ]
    )

    with tab_predict:
        st.subheader("Entered Flower Measurements")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sepal Length", f"{sepal_length:.1f} cm")
        m2.metric("Sepal Width", f"{sepal_width:.1f} cm")
        m3.metric("Petal Length", f"{petal_length:.1f} cm")
        m4.metric("Petal Width", f"{petal_width:.1f} cm")

        if classical_pred["species"] == quantum_pred["species"]:
            st.info(
                f"Both the Classical SVM and Quantum QSVC agree that this flower is "
                f"**{classical_pred['species']}**."
            )
        else:
            st.warning(
                f"The two models disagree: Classical SVM predicts **{classical_pred['species']}**, "
                f"while Quantum QSVC predicts **{quantum_pred['species']}**."
            )

        col_left, col_right = st.columns(2)
        with col_left:
            render_prediction_card(
                "Classical Machine Learning (SVM)",
                "RBF kernel trained on StandardScaler-normalized features.",
                classical_pred,
            )
        with col_right:
            render_prediction_card(
                "Quantum Machine Learning (QSVC)",
                "ZZFeatureMap quantum kernel simulated locally via StatevectorSampler.",
                quantum_pred,
            )

    with tab_compare:
        st.subheader("Evaluation Metrics on Test Split (30 Flowers)")
        results = bundle["results"]
        comparison_df = build_comparison_table(results)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        st.info(
            "**Scientific Note on Quantum vs. Classical Performance:** "
            "On a 150-sample tabular dataset like Iris, classical SVM already achieves very high "
            "accuracy in milliseconds. Even when the simulated QSVC matches or exceeds classical "
            "accuracy on a 30-sample test split, this does **not** prove quantum superiority: "
            "simulating quantum circuits on a classical CPU takes significantly longer, and Iris "
            "is too small and linearly/smoothly separable to require quantum hardware."
        )

        c1, c2 = st.columns(2)
        with c1:
            st.image(
                str(OUTPUTS_DIR / "accuracy_comparison.png"),
                caption="Accuracy vs. Training Time",
                use_container_width=True,
            )
        with c2:
            st.image(
                str(OUTPUTS_DIR / "metrics_comparison.png"),
                caption="Accuracy, Precision, Recall, and F1-Score",
                use_container_width=True,
            )

        st.image(
            str(OUTPUTS_DIR / "confusion_matrices.png"),
            caption="Side-by-Side Confusion Matrices",
            use_container_width=True,
        )

        with st.expander("View Per-Class Classification Reports"):
            for res in results:
                st.markdown(f"**{res['model_name']}**")
                report_df = pd.DataFrame(res["classification_report"]).T.round(4)
                st.dataframe(report_df, use_container_width=True)

    with tab_data:
        df = load_iris_dataframe()
        summary = get_dataset_summary(df)
        st.subheader("Iris Dataset Overview")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Samples", summary["num_rows"])
        d2.metric("Features", summary["num_features"])
        d3.metric("Classes", len(SPECIES_NAMES))
        d4.metric("Missing Values", summary["missing_values"])

        st.write("**Where your entered flower sits in the Iris dataset (red star):**")
        scatter_fig = render_dataset_scatter(df, user_features)
        st.pyplot(scatter_fig)
        plt.close(scatter_fig)

        col_a, col_b = st.columns([2, 1])
        with col_a:
            st.write("**Sample Records (First 10 Rows)**")
            st.dataframe(summary["sample_records"], use_container_width=True, hide_index=True)
        with col_b:
            st.write("**Class Distribution**")
            counts_df = pd.DataFrame(
                {
                    "Species": list(summary["class_counts"].keys()),
                    "Count": list(summary["class_counts"].values()),
                }
            )
            st.dataframe(counts_df, use_container_width=True, hide_index=True)

        st.write("**Summary Statistics**")
        st.dataframe(summary["summary_stats"], use_container_width=True)

    with tab_quantum:
        st.subheader("Beginner Guide: How This Quantum Classifier Works")
        st.markdown(
            """
1. **Data Splitting & Feature Scaling (`src/preprocessing.py`)**
   - We split the 150 Iris flowers into **120 training flowers (80%)** and **30 test flowers (20%)** before scaling so test data never leaks into training.
   - The Classical SVM scales measurements using `StandardScaler` (mean 0, standard deviation 1).
   - The Quantum Classifier scales measurements into $[0, \\pi]$ using `MinMaxScaler` so each flower measurement becomes a valid **qubit rotation angle**.

2. **Classical SVM (`src/classical_model.py`)**
   - Scikit-learn's `SVC` uses an RBF kernel to measure similarity between flowers in standard coordinate space and draw boundaries separating Setosa, Versicolor, and Virginica.

3. **Quantum Support Vector Classifier (`src/quantum_model.py`)**
   - A 4-qubit **ZZFeatureMap** encodes the 4 flower measurements into quantum states using Hadamard gates, $R_z$ rotations, and pairwise entangling interactions.
   - `FidelityQuantumKernel` + `ComputeUncompute` measures how similar two flowers' quantum states are (their quantum state fidelity).
   - `QSVC` feeds that quantum similarity matrix into an SVM classifier.

4. **Local Quantum Simulation (No Hardware Required)**
   - Instead of sending jobs to a real quantum processor, Qiskit's `StatevectorSampler` simulates the 4-qubit circuit directly on your computer's CPU.
            """
        )
        st.write("**4-Qubit ZZFeatureMap Circuit Diagram (Decomposed)**")
        st.code(get_feature_map_text(), language="text")


if __name__ == "__main__":
    main()
