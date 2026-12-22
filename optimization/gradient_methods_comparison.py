
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# Project paths
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "selected"
RESULTS_DIR = ROOT / "results" / "person3"


# Dataset files
TRAIN_FILE = DATA_DIR / "historical_train.csv"
VALIDATION_FILE = DATA_DIR / "historical_validation.csv"


# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def load_data():
    """Load historical training and validation datasets."""

    train_df = pd.read_csv(TRAIN_FILE)
    validation_df = pd.read_csv(VALIDATION_FILE)

    # Separate features and target
    X_train = train_df.drop(columns=["label"]).to_numpy(dtype=float)
    y_train = train_df["label"].to_numpy(dtype=int)

    X_validation = validation_df.drop(columns=["label"]).to_numpy(dtype=float)
    y_validation = validation_df["label"].to_numpy(dtype=int)

    # Normalize features using training data statistics only
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)

    std[std == 0] = 1.0

    X_train = (X_train - mean) / std
    X_validation = (X_validation - mean) / std

    # Add bias column
    X_train = np.column_stack([
        np.ones(X_train.shape[0]),
        X_train
    ])

    X_validation = np.column_stack([
        np.ones(X_validation.shape[0]),
        X_validation
    ])

    # Convert class labels to zero-based indices
    classes = np.sort(np.unique(y_train))

    y_train_indices = np.searchsorted(classes, y_train)
    y_validation_indices = np.searchsorted(classes, y_validation)

    if not np.isin(y_validation, classes).all():
        raise ValueError("Validation contains an unseen class.")

    print("Training samples:", X_train.shape[0])
    print("Validation samples:", X_validation.shape[0])
    print("Number of features:", X_train.shape[1] - 1)
    print("Number of classes:", len(classes))

    return (
        X_train,
        y_train_indices,
        X_validation,
        y_validation_indices,
        classes
    )



def softmax(logits):
    """Convert model scores into class probabilities."""

    # Numerical stability
    shifted_logits = logits - np.max(
        logits,
        axis=1,
        keepdims=True
    )

    exp_values = np.exp(shifted_logits)

    probabilities = exp_values / np.sum(
        exp_values,
        axis=1,
        keepdims=True
    )

    return probabilities


def compute_loss(X, y, weights, regularization=0.001):
    """Calculate multiclass cross-entropy loss."""

    number_of_samples = X.shape[0]

    logits = X @ weights
    probabilities = softmax(logits)

    correct_class_probabilities = probabilities[
        np.arange(number_of_samples),
        y
    ]

    loss = -np.mean(
        np.log(np.clip(correct_class_probabilities, 1e-15, 1.0))
    )

    # L2 regularization (exclude bias weights)
    penalty = (regularization / 2) * np.sum(weights[1:, :] ** 2)

    return loss + penalty


def compute_gradient(X, y, weights, regularization=0.001):
    """Calculate gradient of multiclass cross-entropy loss."""

    number_of_samples = X.shape[0]

    logits = X @ weights
    probabilities = softmax(logits)

    # One-hot encoding
    targets = np.zeros_like(probabilities)
    targets[np.arange(number_of_samples), y] = 1

    gradient = (X.T @ (probabilities - targets)) / number_of_samples

    # L2 regularization (exclude bias weights)
    gradient[1:, :] += regularization * weights[1:, :]

    return gradient


def train_gradient_descent(
    X,
    y,
    number_of_classes,
    learning_rate=0.1,
    epochs=500,
    regularization=0.001
):
    """Train Logistic Regression using Batch Gradient Descent."""

    # Initialize weights
    weights = np.zeros((X.shape[1], number_of_classes))

    loss_history = []

    start_time = time.perf_counter()

    for epoch in range(epochs):

        # Calculate gradient using all training samples
        gradient = compute_gradient(
            X,
            y,
            weights,
            regularization
        )

        # Update weights
        weights -= learning_rate * gradient

        # Record loss
        loss = compute_loss(
            X,
            y,
            weights,
            regularization
        )

        loss_history.append(loss)

    execution_time = time.perf_counter() - start_time

    return weights, loss_history, execution_time


def train_stochastic_gradient_descent(
    X,
    y,
    number_of_classes,
    learning_rate=0.01,
    epochs=50,
    regularization=0.001
):
    """Train Logistic Regression using Stochastic Gradient Descent."""

    weights = np.zeros((X.shape[1], number_of_classes))

    loss_history = []

    start_time = time.perf_counter()

    number_of_samples = X.shape[0]

    for epoch in range(epochs):

        # Shuffle training samples
        indices = np.random.permutation(number_of_samples)

        for index in indices:

            # Select one sample
            X_sample = X[index:index + 1]
            y_sample = y[index:index + 1]

            # Calculate gradient using one sample
            gradient = compute_gradient(
                X_sample,
                y_sample,
                weights,
                regularization / number_of_samples
            )

            # Update weights
            weights -= learning_rate * gradient

        # Calculate full training loss after each epoch
        loss = compute_loss(
            X,
            y,
            weights,
            regularization
        )

        loss_history.append(loss)

    execution_time = time.perf_counter() - start_time

    return weights, loss_history, execution_time



def train_newton_method(
    X,
    y,
    number_of_classes,
    epochs=30,
    regularization=0.001,
    damping=0.01
):
    """Train Logistic Regression using Newton's Method."""

    weights = np.zeros((X.shape[1], number_of_classes))

    loss_history = []

    start_time = time.perf_counter()

    number_of_samples, number_of_features = X.shape

    for epoch in range(epochs):

        probabilities = softmax(X @ weights)

        # One-hot encoding
        targets = np.zeros_like(probabilities)
        targets[np.arange(number_of_samples), y] = 1

        # Gradient
        gradient = (
            X.T @ (probabilities - targets)
        ) / number_of_samples

        gradient[1:, :] += regularization * weights[1:, :]


        # Build Hessian efficiently
        number_of_parameters = number_of_features * number_of_classes

        # Calculate covariance matrices for all samples
        covariances = -np.einsum(
            "ni,nj->nij",
            probabilities,
            probabilities
        )

        class_indices = np.arange(number_of_classes)

        covariances[:, class_indices, class_indices] += probabilities

        # Construct Hessian
        hessian_blocks = np.zeros((
            number_of_features,
            number_of_classes,
            number_of_features,
            number_of_classes
        ))

        for c in range(number_of_classes):
            for j in range(number_of_classes):

                weighted_X = X * covariances[:, c, j:j + 1]

                hessian_blocks[:, c, :, j] = (
                    X.T @ weighted_X
                ) / number_of_samples

        hessian = hessian_blocks.reshape(
            number_of_parameters,
            number_of_parameters
        )


        # L2 regularization in Hessian
        regularization_matrix = np.eye(number_of_features)
        regularization_matrix[0, 0] = 0

        hessian += regularization * np.kron(
            regularization_matrix,
            np.eye(number_of_classes)
        )

        # Damping for numerical stability
        hessian += damping * np.eye(number_of_parameters)

        # Newton update
        gradient_vector = gradient.flatten()

        update = np.linalg.solve(
            hessian,
            gradient_vector
        )

        weights -= update.reshape(weights.shape)

        # Record loss
        loss = compute_loss(
            X,
            y,
            weights,
            regularization
        )

        loss_history.append(loss)

    execution_time = time.perf_counter() - start_time

    return weights, loss_history, execution_time



def evaluate_model(y_true, y_pred):
    """Evaluate a model using the required classification metrics."""

    return {
        "Accuracy": accuracy_score(y_true, y_pred),

        "Macro_Precision": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro_Recall": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "Macro_F1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }



def main():
    """Run and compare GD, SGD, and Newton's Method."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        classes
    ) = load_data()

    number_of_classes = len(classes)

    results = []
    loss_histories = []

    # Define optimization methods
    optimization_methods = [
        (
            "Batch GD",
            train_gradient_descent,
            {"learning_rate": 0.1, "epochs": 500}
        ),
        (
            "SGD",
            train_stochastic_gradient_descent,
            {"learning_rate": 0.01, "epochs": 50}
        ),
        (
            "Newton",
            train_newton_method,
            {"epochs": 30, "damping": 0.01}
        )
    ]

    # Train and evaluate each method
    for method_name, train_function, parameters in optimization_methods:

        print("\nTraining:", method_name)

        weights, loss_history, execution_time = train_function(
            X_train,
            y_train,
            number_of_classes,
            **parameters
        )

        # Predict on validation data
        probabilities = softmax(X_validation @ weights)

        predicted_indices = np.argmax(probabilities, axis=1)

        y_predicted = classes[predicted_indices]
        y_true = classes[y_validation]

        # Calculate evaluation metrics
        metrics = evaluate_model(y_true, y_predicted)

        results.append({
            "Optimizer": method_name,
            **metrics,
            "Execution_Time": execution_time,
            "Final_Training_Loss": loss_history[-1]
        })

        # Store loss history
        for epoch, loss in enumerate(loss_history, start=1):
            loss_histories.append({
                "Optimizer": method_name,
                "Epoch": epoch,
                "Loss": loss
            })

        print("Accuracy:", round(metrics["Accuracy"], 4))
        print("Macro F1:", round(metrics["Macro_F1"], 4))
        print("Execution Time:", round(execution_time, 4), "seconds")
        print("Final Training Loss:", round(loss_history[-1], 6))

    # Save comparison results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "gradient_methods_comparison.csv",
        index=False
    )

    # Save convergence history
    history_df = pd.DataFrame(loss_histories)

    history_df.to_csv(
        RESULTS_DIR / "gradient_methods_loss_history.csv",
        index=False
    )

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
