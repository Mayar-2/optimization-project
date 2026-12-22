
"""
Person 3 - Part 3
Task 8: Classification Model Comparison

This script compares different machine learning
classification algorithms using historical data.
"""

# Import required libraries

import time
from pathlib import Path

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Define project directories

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "selected"

RESULTS_DIR = ROOT / "results" / "person3"


# Define dataset paths

TRAIN_FILE = DATA_DIR / "historical_train.csv"

VALIDATION_FILE = DATA_DIR / "historical_validation.csv"


# Reproducibility

RANDOM_STATE = 42


def load_data():
    """
    Load training and validation datasets.
    Separate features from target labels.
    """

    # Read datasets
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    # Check that label column exists
    if "label" not in train.columns:
        raise ValueError("Training dataset is missing the label column.")

    if "label" not in validation.columns:
        raise ValueError("Validation dataset is missing the label column.")

    # Check dataset columns
    if list(train.columns) != list(validation.columns):
        raise ValueError("Training and validation columns do not match.")

    # Separate features and labels
    X_train = train.drop(columns=["label"])
    y_train = train["label"]

    X_validation = validation.drop(columns=["label"])
    y_validation = validation["label"]

    # Check for missing values
    if train.isnull().sum().sum() > 0:
        raise ValueError("Training dataset contains missing values.")

    if validation.isnull().sum().sum() > 0:
        raise ValueError("Validation dataset contains missing values.")

    # Check that validation classes exist in training
    if not set(y_validation.unique()).issubset(set(y_train.unique())):
        raise ValueError("Validation contains unknown classes.")

    return X_train, y_train, X_validation, y_validation


def get_models():
    """
    Define classification models for comparison.
    """

    models = {

        # Model 1: Logistic Regression
        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=RANDOM_STATE
        ),

        # Model 2: Random Forest
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        # Model 3: Support Vector Machine
        "SVM": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale"
        ),

        # Model 4: Extra Trees
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    }

    return models



def evaluate_model(model, X_train, y_train, X_val, y_val):
    """
    Train a classification model and evaluate its performance.
    """

    # Start measuring execution time
    start_time = time.perf_counter()

    # Train the model
    model.fit(X_train, y_train)

    # Predict validation labels
    predictions = model.predict(X_val)

    # Calculate execution time
    execution_time = time.perf_counter() - start_time

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    # Store results
    results = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro_F1": f1,
        "Execution_Time": execution_time
    }

    return results


def main():

    # Create results directory if it does not exist
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("CLASSIFICATION MODEL COMPARISON")
    print("=" * 50)

    # Load datasets
    X_train, y_train, X_val, y_val = load_data()

    print("Training records:", len(X_train))
    print("Validation records:", len(X_val))
    print("Number of features:", X_train.shape[1])
    print("Number of classes:", y_train.nunique())

    # Get classification models
    models = get_models()

    all_results = []

    # Train and evaluate each model
    for name, model in models.items():

        print("\nTraining:", name)

        metrics = evaluate_model(
            model,
            X_train,
            y_train,
            X_val,
            y_val
        )

        result = {
            "Model": name,
            **metrics
        }

        all_results.append(result)

        print("Accuracy:", round(metrics["Accuracy"], 4))
        print("Macro F1:", round(metrics["Macro_F1"], 4))
        print("Execution Time:",
              round(metrics["Execution_Time"], 4), "seconds")

    # Create results table
    results_df = pd.DataFrame(all_results)

    # Sort models by Macro F1
    results_df = results_df.sort_values(
        by=["Macro_F1", "Accuracy"],
        ascending=False
    )

    # Save results
    output_file = RESULTS_DIR / "model_comparison.csv"

    results_df.to_csv(output_file, index=False)

    print("\nFINAL MODEL COMPARISON")
    print(results_df.to_string(index=False))

    best_model = results_df.iloc[0]

    print("\nBest Model:", best_model["Model"])
    print("Best Macro F1:", round(best_model["Macro_F1"], 4))

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()




