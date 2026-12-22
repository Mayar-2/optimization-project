import time
from pathlib import Path

import numpy as np
import pandas as pd

from gradient_methods_comparison import (
    load_data,
    train_gradient_descent,
    train_stochastic_gradient_descent,
    train_newton_method,
    softmax,
    evaluate_model
)


# Project paths
ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT / "results" / "person3"

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# Gradient Descent configurations
GD_CONFIGS = [
    {"learning_rate": 0.01, "epochs": 500},
    {"learning_rate": 0.1, "epochs": 500},
    {"learning_rate": 0.5, "epochs": 500}
]


# Stochastic Gradient Descent configurations
SGD_CONFIGS = [
    {"learning_rate": 0.001, "epochs": 50},
    {"learning_rate": 0.01, "epochs": 50},
    {"learning_rate": 0.05, "epochs": 50}
]


# Newton's Method configurations
NEWTON_CONFIGS = [
    {"damping": 0.001, "epochs": 30},
    {"damping": 0.01, "epochs": 30},
    {"damping": 0.1, "epochs": 30}
]


REGULARIZATION = 0.001


def run_gd_experiments():
    X_train, y_train, X_val, y_val, classes = load_data()

    number_of_classes = len(classes)

    results = []

    for config in GD_CONFIGS:
        weights, loss_history, execution_time = train_gradient_descent(
            X_train,
            y_train,
            number_of_classes,
            learning_rate=config["learning_rate"],
            epochs=config["epochs"],
            regularization=REGULARIZATION
        )

        predictions = np.argmax(softmax(X_val @ weights), axis=1)

        metrics = evaluate_model(y_val, predictions)

        results.append({
            "Optimizer": "GD",
            "Learning_Rate": config["learning_rate"],
            "Epochs": config["epochs"],
            "Accuracy": metrics["Accuracy"],
            "Macro_Precision": metrics["Macro_Precision"],
            "Macro_Recall": metrics["Macro_Recall"],
            "Macro_F1": metrics["Macro_F1"],
            "Execution_Time": execution_time,
            "Final_Training_Loss": loss_history[-1]
        })

        print(
            f"GD | LR={config['learning_rate']} "
            f"| Macro F1={metrics['Macro_F1']:.4f}"
        )

    return results



def run_sgd_experiments():
    X_train, y_train, X_val, y_val, classes = load_data()

    number_of_classes = len(classes)

    results = []

    for config in SGD_CONFIGS:
        weights, loss_history, execution_time = train_stochastic_gradient_descent(
            X_train,
            y_train,
            number_of_classes,
            learning_rate=config["learning_rate"],
            epochs=config["epochs"],
            regularization=REGULARIZATION
        )

        predictions = np.argmax(softmax(X_val @ weights), axis=1)

        metrics = evaluate_model(y_val, predictions)

        results.append({
            "Optimizer": "SGD",
            "Learning_Rate": config["learning_rate"],
            "Epochs": config["epochs"],
            "Accuracy": metrics["Accuracy"],
            "Macro_Precision": metrics["Macro_Precision"],
            "Macro_Recall": metrics["Macro_Recall"],
            "Macro_F1": metrics["Macro_F1"],
            "Execution_Time": execution_time,
            "Final_Training_Loss": loss_history[-1]
        })

        print(
            f"SGD | LR={config['learning_rate']} "
            f"| Macro F1={metrics['Macro_F1']:.4f}"
        )

    return results



def run_newton_experiments():
    X_train, y_train, X_val, y_val, classes = load_data()

    number_of_classes = len(classes)

    results = []

    for config in NEWTON_CONFIGS:
        weights, loss_history, execution_time = train_newton_method(
            X_train,
            y_train,
            number_of_classes,
            epochs=config["epochs"],
            regularization=REGULARIZATION,
            damping=config["damping"]
        )

        predictions = np.argmax(softmax(X_val @ weights), axis=1)

        metrics = evaluate_model(y_val, predictions)

        results.append({
            "Optimizer": "Newton",
            "Damping": config["damping"],
            "Epochs": config["epochs"],
            "Accuracy": metrics["Accuracy"],
            "Macro_Precision": metrics["Macro_Precision"],
            "Macro_Recall": metrics["Macro_Recall"],
            "Macro_F1": metrics["Macro_F1"],
            "Execution_Time": execution_time,
            "Final_Training_Loss": loss_history[-1]
        })

        print(
            f"Newton | Damping={config['damping']} "
            f"| Macro F1={metrics['Macro_F1']:.4f}"
        )

    return results



def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    print("\nRunning Gradient Descent experiments...")
    all_results.extend(run_gd_experiments())

    print("\nRunning Stochastic Gradient Descent experiments...")
    all_results.extend(run_sgd_experiments())

    print("\nRunning Newton's Method experiments...")
    all_results.extend(run_newton_experiments())

    results_df = pd.DataFrame(all_results)

    output_path = RESULTS_DIR / "gradient_methods_tuning.csv"

    results_df.to_csv(output_path, index=False)

    print("\nAll experiments completed!")
    print(results_df.to_string(index=False))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
