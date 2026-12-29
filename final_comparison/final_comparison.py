import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data" / "selected"
XAI = ROOT / "xai_datasets"
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "final_comparison"

RESULTS.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Load selected features
with open(ROOT / "results/person2/selected_features.json") as f:
    features = json.load(f)["features"]

# Load historical training data
train = pd.read_csv(DATA / "historical_train.csv")

X_train = train[features]
y_train = train["label"]

# Original model before hyperparameter optimization
original = LogisticRegression(
    max_iter=3000,
    random_state=RANDOM_STATE
)

start = time.perf_counter()
original.fit(X_train, y_train)
original_training_time = time.perf_counter() - start

joblib.dump(
    original,
    MODELS / "original_logistic_regression.joblib"
)

# Load existing trained models
optimized = joblib.load(
    MODELS / "person3_optimized_logistic_regression.joblib"
)

xai_retrained = joblib.load(
    MODELS / "person5_xai_baseline.joblib"
)

xai_optimized = joblib.load(
    MODELS / "person5_xai_optimized.joblib"
)

xai_updated = joblib.load(
    MODELS / "person5_xai_updated.joblib"
)

# Reconstruct the historical SHAP explainer
background = pd.read_csv(
    ROOT / "results/part5/shap_background.csv"
)[features]

start = time.perf_counter()
explainer = shap.LinearExplainer(optimized, background)
explainer_setup_time = time.perf_counter() - start

shap_columns = [
    f"{feature}_class_{label}"
    for label in optimized.classes_
    for feature in features
]

# Define evaluation scenarios
scenarios = {
    "Historical Test": (
        "historical_test.csv",
        "shap_test.csv"
    ),
    "Covariate Shift": (
        "covariate_shift.csv",
        "shap_covariate_shift.csv"
    ),
    "Label Shift": (
        "label_shift.csv",
        "shap_label_shift.csv"
    ),
    "Concept Drift 15%": (
        "concept_drift_15.csv",
        "shap_concept_drift_15.csv"
    ),
    "Concept Drift 30%": (
        "concept_drift.csv",
        "shap_concept_drift.csv"
    ),
    "Concept Drift 45%": (
        "concept_drift_45.csv",
        "shap_concept_drift_45.csv"
    ),
    "Emerging Class": (
        "emerging_class.csv",
        "shap_emerging_class.csv"
    )
}

all_results = []
per_class_results = []
verification = []


def evaluate(name, scenario, model, X, y, shap_time=0):

    if hasattr(model, "feature_names_in_"):
        X = X[list(model.feature_names_in_)]

    labels = sorted(
        set(y.unique()) | set(model.classes_)
    )

    # Warm-up prediction
    model.predict(X)

    # Repeated timing for greater stability
    times = []

    for _ in range(5):
        start = time.perf_counter()
        predictions = model.predict(X)
        times.append(time.perf_counter() - start)

    prediction_time = float(np.median(times))

    result = {
        "Scenario": scenario,
        "Model": name,
        "Samples": len(y),
        "Features": X.shape[1],
        "Accuracy": accuracy_score(y, predictions),
        "Macro_Precision": precision_score(
            y, predictions, labels=labels,
            average="macro", zero_division=0
        ),
        "Macro_Recall": recall_score(
            y, predictions, labels=labels,
            average="macro", zero_division=0
        ),
        "Macro_F1": f1_score(
            y, predictions, labels=labels,
            average="macro", zero_division=0
        ),
        "Prediction_Time": prediction_time,
        "SHAP_Time": shap_time,
        "Total_Inference_Time": (
            prediction_time + shap_time
        )
    }

    report = classification_report(
        y,
        predictions,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    for label in labels:
        metrics = report[str(label)]

        per_class_results.append({
            "Scenario": scenario,
            "Model": name,
            "Class": label,
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1": metrics["f1-score"],
            "Support": metrics["support"]
        })

    print(
        f"{name}: "
        f"Accuracy={result['Accuracy']:.4f}, "
        f"Macro F1={result['Macro_F1']:.4f}"
    )

    return result


# Evaluate all four models
for scenario, (sensor_file, shap_file) in scenarios.items():

    print("\n" + "=" * 65)
    print(scenario)
    print("=" * 65)

    sensor_df = pd.read_csv(DATA / sensor_file)
    shap_df = pd.read_csv(XAI / shap_file)

    X_sensor = sensor_df[features]
    X_shap = shap_df[shap_columns]
    y = sensor_df["label"]

    # Verify matching sample counts and labels
    assert len(sensor_df) == len(shap_df), scenario

    assert np.array_equal(
        y.to_numpy(),
        shap_df["label"].to_numpy()
    ), f"Label mismatch: {scenario}"

    # Verify actual SHAP values and row alignment
    start = time.perf_counter()

    explanation = explainer(X_sensor)

    reconstructed = (
        explanation.values
        .transpose(0, 2, 1)
        .reshape(len(X_sensor), -1)
    )

    reconstructed_df = pd.DataFrame(
        reconstructed, columns=shap_columns
    )

    shap_time = time.perf_counter() - start

    match = np.allclose(
        reconstructed_df.to_numpy(),
        X_shap.to_numpy(),
        rtol=1e-5,
        atol=1e-7
    )

    verification.append({
        "Scenario": scenario,
        "Samples": len(y),
        "Labels_Match": True,
        "SHAP_Values_Match": bool(match)
    })

    if not match:
        raise ValueError(
            f"SHAP verification failed: {scenario}"
        )

    all_results.append(evaluate(
        "Original", scenario,
        original, X_sensor, y
    ))

    all_results.append(evaluate(
        "Optimized", scenario,
        optimized, X_sensor, y
    ))

    all_results.append(evaluate(
        "XAI Retrained", scenario,
        xai_retrained, X_shap, y, shap_time
    ))

    all_results.append(evaluate(
        "XAI Optimized", scenario,
        xai_optimized, X_shap, y, shap_time
    ))


# Emerging class adaptation comparison
emerging = pd.read_csv(
    XAI / "shap_emerging_class.csv"
)

X_emerging = emerging[shap_columns]
y_emerging = emerging["label"]

emerging_shap_time = next(
    row["SHAP_Time"]
    for row in all_results
    if row["Scenario"] == "Emerging Class"
    and row["Model"] == "XAI Optimized"
)

adaptation_results = [
    evaluate(
        "Before Adaptation",
        "Emerging Class",
        xai_optimized,
        X_emerging,
        y_emerging,
        emerging_shap_time
    ),
    evaluate(
        "After Adaptation",
        "Emerging Class",
        xai_updated,
        X_emerging,
        y_emerging,
        emerging_shap_time
    )
]

# Check adaptation data overlap
adaptation = pd.read_csv(
    DATA / "emerging_adaptation.csv"
)

emerging_sensor = pd.read_csv(
    DATA / "emerging_class.csv"
)

adapt_hash = set(pd.util.hash_pandas_object(
    adaptation[features], index=False
))

emerging_hash = set(pd.util.hash_pandas_object(
    emerging_sensor[features], index=False
))

overlap = len(adapt_hash & emerging_hash)

print("\nAdaptation / Emerging overlap:", overlap)

# Save evaluation tables
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    RESULTS / "model_comparison.csv",
    index=False
)

pd.DataFrame(per_class_results).to_csv(
    RESULTS / "per_class_metrics.csv",
    index=False
)

pd.DataFrame(adaptation_results).to_csv(
    RESULTS / "emerging_adaptation_comparison.csv",
    index=False
)

pd.DataFrame(verification).to_csv(
    RESULTS / "dataset_verification.csv",
    index=False
)

# Save computational cost
results_df[[
    "Scenario",
    "Model",
    "Samples",
    "Prediction_Time",
    "SHAP_Time",
    "Total_Inference_Time"
]].to_csv(
    RESULTS / "computational_cost.csv",
    index=False
)

# Save hyperparameters
model_objects = {
    "Original": original,
    "Optimized": optimized,
    "XAI Retrained": xai_retrained,
    "XAI Optimized": xai_optimized,
    "XAI Updated": xai_updated
}

parameters = []

for name, model in model_objects.items():

    parameters.append({
        "Model": name,
        "Features": model.n_features_in_,
        "Classes": len(model.classes_),
        "C": model.C,
        "Class_Weight": model.class_weight,
        "Solver": model.solver,
        "Max_Iterations": model.max_iter
    })

pd.DataFrame(parameters).to_csv(
    RESULTS / "hyperparameters.csv",
    index=False
)

with open(RESULTS / "execution_metadata.json", "w") as f:
    json.dump({
        "original_training_time_seconds":
            original_training_time,
        "shap_explainer_setup_seconds":
            explainer_setup_time,
        "adaptation_emerging_feature_overlap":
            overlap
    }, f, indent=4)

# Generate comparison graphs
model_order = [
    "Original",
    "Optimized",
    "XAI Retrained",
    "XAI Optimized"
]

for metric, filename in [
    ("Accuracy", "accuracy_comparison.png"),
    ("Macro_F1", "macro_f1_comparison.png"),
    ("Total_Inference_Time", "inference_cost.png")
]:

    table = results_df.pivot(
        index="Scenario",
        columns="Model",
        values=metric
    )

    table = table.reindex(
        index=list(scenarios),
        columns=model_order
    )

    ax = table.plot(
        kind="bar",
        figsize=(15, 7),
        width=0.8
    )

    ax.set_title(f"Final Model Comparison - {metric}")
    ax.set_ylabel(metric)
    ax.set_xlabel("Evaluation Scenario")

    if metric != "Total_Inference_Time":
        ax.set_ylim(0, 1.1)

    plt.xticks(rotation=25, ha="right")
    plt.legend(title="Model")
    plt.tight_layout()

    plt.savefig(
        RESULTS / filename,
        dpi=300
    )

    plt.close()

print("\nFINAL COMPARISON COMPLETED")
print(results_df.to_string(index=False))
print("\nResults saved to:", RESULTS)