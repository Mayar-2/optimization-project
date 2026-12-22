
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report
)


# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "selected"
RESULTS_DIR = ROOT / "results" / "person3"
MODELS_DIR = ROOT / "models"

MODEL_FILE = MODELS_DIR / "person3_optimized_logistic_regression.joblib"

# Datasets
TEST_FILES = {
    "Historical Test": DATA_DIR / "historical_test.csv",
    "Covariate Shift": DATA_DIR / "covariate_shift.csv",
    "Label Shift": DATA_DIR / "label_shift.csv",
    "Concept Drift": DATA_DIR / "concept_drift.csv",
    "Emerging Class": DATA_DIR / "emerging_class.csv"
}



def load_optimized_model():
    """Load the optimized Logistic Regression model."""
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_FILE}")

    model = joblib.load(MODEL_FILE)
    print("Optimized model loaded successfully.")

    return model


def load_test_data(file_path):
    """Load a test dataset and separate features from labels."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    if "label" not in df.columns:
        raise ValueError(f"'label' column is missing in {file_path.name}")

    X = df.drop(columns=["label"])
    y = df["label"]

    return X, y


def evaluate_dataset(model, dataset_name, file_path):
    """Evaluate the model on one dataset."""

    X, y_true = load_test_data(file_path)


    # Verify feature names and order
    expected_features = list(model.feature_names_in_)

    missing_features = set(expected_features) - set(X.columns)
    extra_features = set(X.columns) - set(expected_features)

    if missing_features or extra_features:
        raise ValueError(
            f"Feature mismatch in {dataset_name}. "
            f"Missing: {missing_features}, "
            f"Extra: {extra_features}"
        )

    # Match the exact feature order used during training
    X = X[expected_features]



    # Warm-up prediction (excluded from timing)
    model.predict(X.iloc[[0]])

    # Generate predictions and measure execution time
    start_time = time.perf_counter()
    y_pred = model.predict(X)
    evaluation_time = time.perf_counter() - start_time


    # Include all actual and predicted classes
    all_classes = sorted(set(y_true.unique()) | set(model.classes_))


    # Overall metrics using all actual and known classes
    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=all_classes,
        average="macro",
        zero_division=0
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=all_classes,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=all_classes,
        average="macro",
        zero_division=0
    )


    # Per-class metrics
    report = classification_report(
        y_true,
        y_pred,
        labels=all_classes,
        output_dict=True,
        zero_division=0
    )

    per_class_results = []

    for class_label in all_classes:
        class_metrics = report[str(class_label)]

        per_class_results.append({
            "Dataset": dataset_name,
            "Class": class_label,
            "Precision": class_metrics["precision"],
            "Recall": class_metrics["recall"],
            "F1_Score": class_metrics["f1-score"],
            "Support": class_metrics["support"]
        })

    # Dataset summary
    summary = {
        "Dataset": dataset_name,
        "Samples": len(y_true),
        "Accuracy": accuracy,
        "Macro_Precision": macro_precision,
        "Macro_Recall": macro_recall,
        "Macro_F1": macro_f1,
        "Evaluation_Time": evaluation_time
    }

    return summary, per_class_results


def main():
    print("=" * 60)
    print("OPTIMIZED MODEL - EVALUATION")
    print("=" * 60)

    # Load optimized model
    model = load_optimized_model()

    summary_results = []
    all_class_results = []

    # Evaluate all datasets
    for dataset_name, file_path in TEST_FILES.items():

        print(f"\nEvaluating: {dataset_name}")

        summary, class_results = evaluate_dataset(
            model,
            dataset_name,
            file_path
        )

        summary_results.append(summary)
        all_class_results.extend(class_results)

        print(f"Samples: {summary['Samples']}")
        print(f"Accuracy: {summary['Accuracy']:.4f}")
        print(f"Macro F1: {summary['Macro_F1']:.4f}")
        print(f"Evaluation Time: {summary['Evaluation_Time']:.4f} seconds")

    # Create results folder if needed
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save summary results
    summary_df = pd.DataFrame(summary_results)
    summary_path = RESULTS_DIR / "optimized_model_evaluation.csv"
    summary_df.to_csv(summary_path, index=False)

    # Save per-class results
    class_df = pd.DataFrame(all_class_results)
    class_path = RESULTS_DIR / "optimized_model_per_class_metrics.csv"
    class_df.to_csv(class_path, index=False)

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETED")
    print("=" * 60)

    print("\nSummary Results:")
    print(summary_df.to_string(index=False))

    print("\nFiles saved successfully:")
    print(summary_path)
    print(class_path)


if __name__ == "__main__":
    main()
