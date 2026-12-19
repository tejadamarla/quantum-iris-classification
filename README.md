# Quantum Machine Learning-Based Iris Flower Classification

A beginner-friendly, end-to-end Python project that classifies Iris flowers (**Setosa**, **Versicolor**, and **Virginica**) using both **Classical Machine Learning (SVM)** and **Quantum Machine Learning (Qiskit QSVC)** on a local quantum simulator—no real quantum hardware or IBM Quantum account required.

---

## Project Structure

```text
quantum-iris-classification/
├── app.py                   # Interactive Streamlit web UI for predictions and charts
├── main.py                  # Full CLI pipeline: load, preprocess, train, evaluate, save
├── requirements.txt         # Tested, compatible package versions
├── README.md                # Beginner-friendly guide and command explanations
├── src/
│   ├── __init__.py          # Marks src/ as a Python package
│   ├── preprocessing.py     # Loads Iris dataset, prints overview, splits & scales data
│   ├── classical_model.py   # Classical Support Vector Machine (SVM) model
│   ├── quantum_model.py     # Qiskit QSVC classifier using ZZFeatureMap & StatevectorSampler
│   ├── evaluation.py        # Computes metrics, confusion matrices & comparison charts
│   └── utils.py             # Shared helpers for serialization and score normalization
├── models/                  # Saved trained models and scalers (.dill files)
└── outputs/                 # Generated confusion matrices, charts, and metrics JSON
```

---

## What Each File Does

- **`src/preprocessing.py`**: Loads the 150-row Iris dataset from Scikit-learn, summarizes class counts and statistics, splits data into 80% training (120 samples) and 20% testing (30 samples) using stratification, and applies `StandardScaler` (for Classical SVM) and `MinMaxScaler((0, pi))` (for Quantum rotation angles).
- **`src/classical_model.py`**: Trains a Scikit-learn Support Vector Machine (`SVC` with RBF kernel), records training time, and predicts flower species.
- **`src/quantum_model.py`**: Encodes the 4 flower features into 4 qubits using Qiskit's `zz_feature_map`, computes quantum state similarity via `FidelityQuantumKernel` + `ComputeUncompute` on Qiskit's local `StatevectorSampler` simulator, and trains a Quantum Support Vector Classifier (`QSVC`).
- **`src/evaluation.py`**: Computes Accuracy, Weighted Precision, Weighted Recall, Weighted F1-Score, and Confusion Matrices for both models, and exports comparison charts (`confusion_matrices.png`, `metrics_comparison.png`, `accuracy_comparison.png`) plus `evaluation_metrics.json`.
- **`main.py`**: Runs the entire pipeline from start to finish and saves trained models into `models/` and charts into `outputs/`.
- **`app.py`**: Launches an interactive Streamlit web dashboard where users enter sepal/petal measurements, compare Classical vs. Quantum predictions side by side, inspect charts, explore the dataset, and view the quantum circuit diagram.

---

## Setup & Commands (Beginner-Friendly)

1. **Create and activate a virtual environment** (recommended):
   ```powershell
   uv venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(Or with standard Python: `python -m venv .venv` followed by `.\.venv\Scripts\Activate.ps1`.)*

2. **Install compatible packages**:
   ```powershell
   pip install -r requirements.txt
   ```
   *This installs tested versions of Scikit-learn, Qiskit, Qiskit Machine Learning, Qiskit Aer, NumPy, Pandas, Matplotlib, and Streamlit.*

3. **Run the training & evaluation pipeline**:
   ```powershell
   python main.py
   ```
   *This prints dataset info and sample records, trains both Classical SVM and simulated Quantum QSVC (~45–60 seconds for the quantum simulator), evaluates both, and saves models and charts.*

4. **Launch the interactive Streamlit web application**:
   ```powershell
   streamlit run app.py
   ```
   *Opens a local web dashboard in your browser where you can adjust sepal/petal measurements and compare live Classical vs. Quantum predictions.*

---

## Scientific Note on Quantum vs. Classical Results

On a small 150-sample dataset like Iris, classical algorithms such as SVM are already fast (training in milliseconds) and highly accurate. Simulating a 4-qubit quantum kernel on a classical computer takes tens of seconds and can achieve comparable accuracy. **Matching or slightly outperforming on a 30-sample test split does not demonstrate quantum superiority**—quantum computers are studied for specialized high-dimensional or quantum-native problems, not small classical tabular datasets.
