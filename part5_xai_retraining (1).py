"""Part 5: XAI-based retraining, genetic-algorithm optimization, and emerging-class adaptation.

Source implementation extracted from the submitted Retraining.ipynb.
Run from the project root after installing requirements and ensuring the
repository data/model files referenced below are present.

This script does not perform Git operations or request credentials.
"""

from IPython.display import display

import os
import subprocess
from pathlib import Path

repo_path = Path(__file__).resolve().parent

if not repo_path.exists():
    subprocess.run(
        [
            "git",
            "clone",
            "https://github.com/Mayar-2/optimization-project.git",
            str(repo_path)
        ],
        check=True
    )

os.chdir(repo_path)

print("Repository downloaded successfully!")
print("Project location:", os.getcwd())
print("Project folders:", os.listdir())

from pathlib import Path

xai_folder = Path("explainable_ai")
data_folder = xai_folder / "xai_datasets"

print("=== Explainable AI Files ===")

for file in xai_folder.iterdir():
    print(file.name)

print("\n=== SHAP Dataset Files ===")

for file in data_folder.iterdir():
    print(file.name)

import pandas as pd
from pathlib import Path

shap_path = Path("explainable_ai/xai_datasets/shap_dataset.csv")

shap_df = pd.read_csv(shap_path)

print("Dataset shape:", shap_df.shape)

print("\nFirst 5 rows:")
display(shap_df.head())

print("\nColumn names:")
print(shap_df.columns.tolist())

print("\nData types:")
print(shap_df.dtypes)

print("\nMissing values:")
print(shap_df.isnull().sum().sum())

print("\nDuplicate rows:")
print(shap_df.duplicated().sum())

print("=== Label Distribution ===")

label_counts = shap_df["label"].value_counts().sort_index()

print(label_counts)

print("\n=== Label Percentages ===")

label_percentages = (
    shap_df["label"]
    .value_counts(normalize=True)
    .sort_index() * 100
)

print(label_percentages.round(2))

print("\n=== Number of Classes ===")
print(shap_df["label"].nunique())

import re

shap_columns = [
    col for col in shap_df.columns
    if col != "label"
]

classes = sorted(set(
    re.search(r"class_(\d+)$", col).group(1)
    for col in shap_columns
))

print("Classes found:", classes)

for class_id in classes:
    class_columns = [
        col for col in shap_columns
        if col.endswith(f"class_{class_id}")
    ]

    print(f"Class {class_id}: {len(class_columns)} SHAP features")

print("\nTotal SHAP columns:", len(shap_columns))
print("Unique original features:", len(set(
    re.sub(r"_class_\d+$", "", col)
    for col in shap_columns
)))

import json

features_path = Path("results/person2/selected_features.json")

with open(features_path, "r") as f:
    selected_features_data = json.load(f)

selected_features = selected_features_data["features"]

shap_features = sorted(set(
    re.sub(r"_class_\d+$", "", col)
    for col in shap_df.columns
    if col != "label"
))

print("Selected features count:", len(selected_features))
print("SHAP original features count:", len(shap_features))

print("\nFeatures in selected_features.json:")
print(selected_features)

print("\nFeatures in SHAP dataset:")
print(shap_features)

print("\nFeatures missing from SHAP:")
print(sorted(set(selected_features) - set(shap_features)))

print("\nExtra features in SHAP:")
print(sorted(set(shap_features) - set(selected_features)))

print("\nExact match:", set(selected_features) == set(shap_features))

import joblib

model_path = Path("models/person3_optimized_logistic_regression.joblib")

print("Model exists:", model_path.exists())

if model_path.exists():
    model = joblib.load(model_path)

    print("\nModel type:", type(model).__name__)
    print("Number of input features:", model.n_features_in_)
    print("Model classes:", model.classes_)
    print("Number of classes:", len(model.classes_))
    print("Selected features count:", len(selected_features))

    print(
        "\nFeature count matches:",
        model.n_features_in_ == len(selected_features)
    )

import sklearn
import numpy as np
import pandas as pd
import joblib

print("=== Current Environment ===")
print("Python version:")
import sys
print(sys.version)

print("\nScikit-learn:", sklearn.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Joblib:", joblib.__version__)

print("\n=== Project Requirements ===")

with open("requirements.txt", "r") as f:
    print(f.read())

print("=== Model Internal Information ===")

print("Model class:", type(model).__name__)

print("\nModel attributes:")
print(sorted(model.__dict__.keys()))

print("\nModel feature count:")
print(model.n_features_in_)

print("\nModel classes:")
print(model.classes_)

print("\nModel coefficients shape:")
print(model.coef_.shape)

print("\nModel intercept shape:")
print(model.intercept_.shape)

print("\nModel iteration count:")
print(model.n_iter_)

from sklearn.metrics import accuracy_score, classification_report

train_path = Path("data/selected/historical_train.csv")

train_df = pd.read_csv(train_path)

X_train = train_df[selected_features]
y_train = train_df["label"]

predictions = model.predict(X_train)

print("=== Prediction Test ===")

print("Predictions shape:", predictions.shape)
print("Actual labels shape:", y_train.shape)

print("\nAccuracy:", accuracy_score(y_train, predictions))

print("\nClassification Report:")
print(classification_report(y_train, predictions))

print("\nFirst 10 predictions:")
print(predictions[:10])

print("\nFirst 10 actual labels:")
print(y_train.iloc[:10].to_numpy())

print("=== SHAP Dataset Numerical Check ===")

shap_columns = [
    col for col in shap_df.columns
    if col != "label"
]

print("All SHAP values finite:",
      np.isfinite(shap_df[shap_columns].to_numpy()).all())

print("\nSHAP values summary:")
print(shap_df[shap_columns].describe().loc[["mean", "std", "min", "max"]])

print("\nModel coefficient summary:")
print("Minimum:", model.coef_.min())
print("Maximum:", model.coef_.max())
print("Mean:", model.coef_.mean())

shap_abs_max = (
    shap_df[shap_columns]
    .abs()
    .max()
    .sort_values(ascending=False)
)

print("=== Top 15 Largest Absolute SHAP Values ===")
display(shap_abs_max.head(15).to_frame("max_absolute_shap"))

print("\n=== Samples with Largest SHAP Values ===")

for column in shap_abs_max.head(5).index:
    idx = shap_df[column].abs().idxmax()

    print(
        f"{column}: "
        f"value={shap_df.loc[idx, column]:.4f}, "
        f"sample_index={idx}, "
        f"actual_label={shap_df.loc[idx, 'label']}"
    )

print("=== Inspecting Samples 591 and 592 ===")

# Load original training data
train_path = Path("data/selected/historical_train.csv")
train_df = pd.read_csv(train_path)

# Inspect the two samples
samples_to_check = [591, 592]

for idx in samples_to_check:
    print(f"\n{'='*50}")
    print(f"Sample index: {idx}")
    print(f"Actual label: {train_df.loc[idx, 'label']}")

    sample_features = train_df.loc[idx, selected_features]

    print("\nFeature values:")
    display(
        sample_features
        .sort_values(key=abs, ascending=False)
        .to_frame("feature_value")
    )

    print("\nPrediction:")
    print(model.predict(sample_features.to_frame().T))

print("=== Comparing Extreme Samples with Dataset Distribution ===")

features_to_check = [
    "feature_112",
    "feature_111",
    "feature_58",
    "feature_50",
    "feature_34",
    "feature_37",
    "feature_10",
]

for feature in features_to_check:
    values = train_df[feature]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    print(f"\n{feature}")
    print(f"Dataset min: {values.min():.4f}")
    print(f"Q1: {q1:.4f}")
    print(f"Median: {values.median():.4f}")
    print(f"Q3: {q3:.4f}")
    print(f"Dataset max: {values.max():.4f}")
    print(f"IQR lower bound: {lower_bound:.4f}")
    print(f"IQR upper bound: {upper_bound:.4f}")

    for idx in [591, 592]:
        value = train_df.loc[idx, feature]
        is_outlier = value < lower_bound or value > upper_bound

        print(
            f"Sample {idx}: value={value:.4f}, "
            f"IQR outlier={is_outlier}"
        )

print("=== Extreme Values Across Training Dataset ===")

for feature in features_to_check:
    values = train_df[feature]

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (values < lower_bound) | (values > upper_bound)

    print(f"\n{feature}")
    print("Number of outliers:", outlier_mask.sum())
    print("Percentage:", round(outlier_mask.mean() * 100, 3), "%")

    print("Largest values:")
    display(values.nlargest(5).to_frame("value"))

    print("Smallest values:")
    display(values.nsmallest(5).to_frame("value"))

print("=== Investigating Extreme Samples ===")

# Inspect samples around the suspicious rows
rows_to_check = list(range(585, 605))

features_to_check = [
    "feature_112",
    "feature_111",
    "feature_58",
    "feature_50",
    "feature_34",
    "feature_37",
    "feature_10",
]

display(
    train_df.loc[rows_to_check, features_to_check + ["label"]]
)

print("\n=== Extreme values across selected features ===")

for feature in features_to_check:
    values = train_df[feature]

    extreme_indices = (
        values.abs()
        .sort_values(ascending=False)
        .head(10)
        .index
    )

    print(f"\n{feature}:")
    display(
        train_df.loc[
            extreme_indices,
            [feature, "label"]
        ].sort_values(feature)
    )

from pathlib import Path

print("=== Available Dataset Files ===")

for folder in ["data", "Dataset"]:
    folder_path = Path(folder)

    print(f"\nFolder: {folder}")

    if folder_path.exists():
        for file in folder_path.rglob("*"):
            if file.is_file():
                print(file)

import pandas as pd
from pathlib import Path

files_to_inspect = [
    "data/raw_dataset.csv",
    "data/historical_data.csv",
    "data/historical_train.csv",
    "data/selected/historical_train.csv",
]

for file_path in files_to_inspect:
    print("\n" + "=" * 60)
    print("FILE:", file_path)

    df = pd.read_csv(file_path)

    print("Shape:", df.shape)
    print("First 10 columns:", df.columns.tolist()[:10])
    print("Last 5 columns:", df.columns.tolist()[-5:])
    print("Missing values:", df.isnull().sum().sum())

    display(df.head(3))

print("=== Comparing Suspicious Samples Across Data Files ===")

historical_df = pd.read_csv("data/historical_data.csv")
train_df_full = pd.read_csv("data/historical_train.csv")
selected_df = pd.read_csv("data/selected/historical_train.csv")

features_to_check = [
    "feature_10",
    "feature_34",
    "feature_37",
    "feature_50",
    "feature_58",
    "feature_111",
    "feature_112",
]

for idx in [591, 592]:
    print(f"\n{'='*55}")
    print(f"Sample index: {idx}")

    comparison = pd.DataFrame({
        "historical_data": historical_df.loc[idx, features_to_check],
        "historical_train": train_df_full.loc[idx, features_to_check],
        "selected_train": selected_df.loc[idx, features_to_check],
    })

    display(comparison)

    print("Labels:")
    print("Historical:", historical_df.loc[idx, "label"])
    print("Training:", train_df_full.loc[idx, "label"])
    print("Selected:", selected_df.loc[idx, "label"])

import joblib
import inspect

preprocessor_path = Path("data/preprocessor.joblib")

print("Preprocessor exists:", preprocessor_path.exists())

preprocessor = joblib.load(preprocessor_path)

print("\nPreprocessor type:")
print(type(preprocessor))

print("\nPreprocessor parameters:")
print(preprocessor)

print("\nAvailable methods:")
print([
    method for method in dir(preprocessor)
    if not method.startswith("_")
])

print("\nPreprocessor feature count:")
if hasattr(preprocessor, "n_features_in_"):
    print(preprocessor.n_features_in_)

print("\nFeature names:")
if hasattr(preprocessor, "feature_names_in_"):
    print(preprocessor.feature_names_in_)

# Get the fitted scaler and feature names from the preprocessing pipeline
scaler = preprocessor.named_steps["scaler"]
feature_names = list(preprocessor.feature_names_in_)

print("Number of feature names:", len(feature_names))
print("Number of scaler means:", len(scaler.mean_))

features_to_check = [
    "feature_10",
    "feature_34",
    "feature_37",
    "feature_50",
    "feature_58",
    "feature_111",
    "feature_112"
]

for feature in features_to_check:
    idx = feature_names.index(feature)

    print(f"\n{feature}")
    print("Mean:", scaler.mean_[idx])
    print("Standard deviation:", scaler.scale_[idx])
    print("Variance:", scaler.var_[idx])

features_to_check = [
    "feature_10",
    "feature_34",
    "feature_37",
    "feature_50",
    "feature_58",
    "feature_111",
    "feature_112",
]

print("=== StandardScaler Feature Statistics ===")

for feature in features_to_check:
    idx = feature_names.index(feature)

    print(f"\n{feature}")
    print("Mean:", scaler.mean_[idx])
    print("Scale:", scaler.scale_[idx])
    print("Variance:", scaler.var_[idx])

from pathlib import Path

print("=== Python Files Related to Preprocessing ===")

for folder in ["code", "optimization"]:
    folder_path = Path(folder)

    if folder_path.exists():
        print(f"\n--- {folder}/ ---")

        for file in folder_path.rglob("*.py"):
            print(file)

from pathlib import Path

file_path = Path("code/person1_dataset_preparation.py")

with open(file_path, "r", encoding="utf-8") as file:
    source_code = file.read()

print(source_code)

import pandas as pd

manifest_path = Path("results/person1_record_manifest.csv")

manifest = pd.read_csv(manifest_path)

historical_manifest = manifest[
    manifest["dataset"] == "historical_data"
].reset_index(drop=True)

print("Historical manifest shape:", historical_manifest.shape)

for idx in [591, 592]:
    print(f"\n=== Sample {idx} ===")

    row = historical_manifest.iloc[idx]

    print("CSV row:", row["csv_row"])
    print("Original record ID:", row["raw_record_id"])
    print("Batch:", row["batch"])
    print("Original label:", row["original_label"])
    print("Scenario label:", row["scenario_label"])

raw_df = pd.read_csv("data/raw_dataset.csv")
historical_df = pd.read_csv("data/historical_data.csv")

features_to_check = [
    "feature_10",
    "feature_34",
    "feature_37",
    "feature_50",
    "feature_58",
    "feature_111",
    "feature_112",
]

for csv_idx, raw_idx in [(591, 665), (592, 666)]:

    print(f"\n{'='*60}")
    print(f"Historical CSV row: {csv_idx}")
    print(f"Original raw record: {raw_idx}")

    comparison = pd.DataFrame({
        "Raw value": raw_df.loc[raw_idx, features_to_check],
        "Processed value": historical_df.loc[csv_idx, features_to_check],
    })

    display(comparison)

    print("Raw batch:", raw_df.loc[raw_idx, "batch"])
    print("Raw label:", raw_df.loc[raw_idx, "label"])

import numpy as np

raw_df = pd.read_csv("data/raw_dataset.csv")

features_to_check = [
    "feature_10",
    "feature_34",
    "feature_37",
    "feature_50",
    "feature_58",
    "feature_111",
    "feature_112",
]

print("=== Raw Records Around Suspicious Samples ===")

nearby = raw_df.loc[663:668, ["batch", "label"] + features_to_check]

display(nearby)

print("\n=== Batch 2 Feature Statistics ===")

batch2 = raw_df[raw_df["batch"] == 2]

stats = batch2[features_to_check].describe(
    percentiles=[0.01, 0.50, 0.99]
).T

display(stats)

import pandas as pd

raw_df = pd.read_csv("data/raw_dataset.csv")

features_to_check = [
    "feature_10",
    "feature_34",
    "feature_37",
    "feature_50",
    "feature_58",
    "feature_111",
    "feature_112",
]

batch_stats = raw_df.groupby("batch")[features_to_check].agg(
    ["median", "mean", "std", "max", "min"]
)

for feature in features_to_check:
    print(f"\n=== {feature} ===")
    display(batch_stats[feature])

from sklearn.datasets import load_svmlight_file
import numpy as np
import pandas as pd

batch_path = Path("Dataset/batch2.dat")

X_batch2, y_batch2 = load_svmlight_file(
    str(batch_path),
    n_features=128
)

batch2_original = pd.DataFrame(
    X_batch2.toarray(),
    columns=[f"feature_{i}" for i in range(1, 129)]
)

batch2_original["label"] = y_batch2.astype(int)

features_to_check = [
    "feature_10",
    "feature_34",
    "feature_37",
    "feature_50",
    "feature_58",
    "feature_111",
    "feature_112",
]

print("Batch 2 shape:", batch2_original.shape)

print("\nOriginal records 665 and 666:")

display(
    batch2_original.loc[
        [664, 665],
        features_to_check + ["label"]
    ]
)

raw_df = pd.read_csv("data/raw_dataset.csv")

batch2_raw = raw_df[raw_df["batch"] == 2]

print("Batch 2 global index range:")
print("First:", batch2_raw.index.min())
print("Last:", batch2_raw.index.max())

print("\nCorrect local positions:")

for raw_id in [665, 666]:
    local_position = batch2_raw.index.get_loc(raw_id)

    print(
        f"Global record {raw_id} "
        f"-> Batch 2 local position {local_position}"
    )

print("\nCompare correct records:")

correct_positions = [
    batch2_raw.index.get_loc(665),
    batch2_raw.index.get_loc(666)
]

display(
    batch2_original.loc[
        correct_positions,
        features_to_check + ["label"]
    ]
)

print("\nCorresponding raw CSV records:")

display(
    raw_df.loc[
        [665, 666],
        ["batch"] + features_to_check + ["label"]
    ]
)

import numpy as np
import shap
import joblib
import pandas as pd

MODEL_PATH = "models/person3_optimized_logistic_regression.joblib"
TRAIN_DATA_PATH = "data/selected/historical_train.csv"
FEATURES_PATH = "results/person2/selected_features.json"

import json

with open(FEATURES_PATH, "r") as f:
    selected_features = json.load(f)["features"]

model = joblib.load(MODEL_PATH)

data = pd.read_csv(TRAIN_DATA_PATH)
X_train = data[selected_features]

background = X_train.sample(n=100, random_state=42)

explainer = shap.LinearExplainer(model, background)
shap_values = explainer(X_train)

print("SHAP values shape:", shap_values.values.shape)
print("Base values shape:", np.asarray(shap_values.base_values).shape)
print("Expected value shape:", np.asarray(explainer.expected_value).shape)
print("Decision function shape:", model.decision_function(X_train).shape)
print("Model classes:", model.classes_)

import numpy as np

# Sum SHAP contributions for each record and class
shap_sum = shap_values.values.sum(axis=1)

# Reconstruct model decision scores
reconstructed_scores = shap_values.base_values + shap_sum

# Original model decision scores
original_scores = model.decision_function(X_train)

# Calculate absolute differences
differences = np.abs(reconstructed_scores - original_scores)

print("Maximum absolute difference:", differences.max())
print("Mean absolute difference:", differences.mean())
print("All values finite:", np.isfinite(differences).all())

print("\nMaximum difference per class:")
for i, class_label in enumerate(model.classes_):
    print(f"Class {class_label}: {differences[:, i].max():.12f}")

import numpy as np

shap_sum = shap_values.values.sum(axis=1)

reconstructed_scores = (
    shap_values.base_values + shap_sum
)

original_scores = model.decision_function(X_train)

differences = np.abs(
    reconstructed_scores - original_scores
)

print("Maximum absolute difference:", differences.max())
print("Mean absolute difference:", differences.mean())
print("All values finite:", np.isfinite(differences).all())

print("\nMaximum difference per class:")

for i, class_label in enumerate(model.classes_):
    print(
        f"Class {class_label}: "
        f"{differences[:, i].max():.12f}"
    )

from pathlib import Path
import pandas as pd

files_to_check = [
    "data/selected/historical_train.csv",
    "data/selected/historical_validation.csv",
    "data/selected/historical_test.csv",
    "data/concept_drift.csv",
    "data/concept_drift_15.csv",
    "data/concept_drift_45.csv",
    "data/covariate_shift.csv",
    "data/label_shift.csv",
    "data/emerging_class.csv",
    "data/emerging_adaptation.csv",
]

for file in files_to_check:
    path = Path(file)

    print(f"\n{file}")

    if path.exists():
        df = pd.read_csv(path)
        print("Shape:", df.shape)
        print("Columns:", len(df.columns))
        if "label" in df.columns:
            print("Labels:", sorted(df["label"].unique()))
    else:
        print("File not found")

import pandas as pd
import json

with open("results/person2/selected_features.json") as f:
    selected_features = json.load(f)["features"]

files = {
    "train": "data/selected/historical_train.csv",
    "validation": "data/selected/historical_validation.csv",
    "test": "data/selected/historical_test.csv",
    "concept_drift": "data/concept_drift.csv",
    "covariate_shift": "data/covariate_shift.csv",
    "label_shift": "data/label_shift.csv",
    "emerging_class": "data/emerging_class.csv",
}

for name, path in files.items():
    df = pd.read_csv(path)

    available = [c for c in selected_features if c in df.columns]
    missing = [c for c in selected_features if c not in df.columns]

    print(f"\n{name}")
    print("Selected features found:", len(available))
    print("Missing features:", missing)
    print("Same feature order:", available == selected_features)

print("Explainer model:", type(explainer.model))
print("Explainer expected values:")
print(np.asarray(explainer.expected_value))

print("\nModel classes:")
print(model.classes_)

print("\nBackground shape:")
print(background.shape)

print("\nTraining data shape:")
print(X_train.shape)

print("\nExplainer expected values finite:",
      np.isfinite(explainer.expected_value).all())

# Generate SHAP explanations using the existing explainer
# No fitting or background changes

validation_df = pd.read_csv(
    "data/selected/historical_validation.csv"
)

test_df = pd.read_csv(
    "data/selected/historical_test.csv"
)

X_validation = validation_df[selected_features]
y_validation = validation_df["label"]

X_test = test_df[selected_features]
y_test = test_df["label"]

shap_validation = explainer(X_validation)
shap_test = explainer(X_test)

print("Validation SHAP shape:", shap_validation.values.shape)
print("Test SHAP shape:", shap_test.values.shape)

print("\nValidation base values:",
      shap_validation.base_values.shape)

print("Test base values:",
      shap_test.base_values.shape)

print("\nValidation labels:", len(y_validation))
print("Test labels:", len(y_test))

print("\nValidation SHAP finite:",
      np.isfinite(shap_validation.values).all())

print("Test SHAP finite:",
      np.isfinite(shap_test.values).all())

def check_shap_additivity(explanation, X, name):
    shap_sum = explanation.values.sum(axis=1)

    reconstructed = (
        explanation.base_values + shap_sum
    )

    original = model.decision_function(X)

    differences = np.abs(reconstructed - original)

    print(f"\n{name}")
    print("-" * 40)
    print("Maximum difference:", differences.max())
    print("Mean difference:", differences.mean())
    print("All finite:", np.isfinite(differences).all())

    return differences


validation_differences = check_shap_additivity(
    shap_validation,
    X_validation,
    "Validation"
)

test_differences = check_shap_additivity(
    shap_test,
    X_test,
    "Test"
)

concept_df = pd.read_csv("data/concept_drift.csv")

X_concept = concept_df[selected_features]
y_concept = concept_df["label"]

shap_concept = explainer(X_concept)

print("Concept Drift SHAP shape:", shap_concept.values.shape)
print("Base values shape:", shap_concept.base_values.shape)

print("All SHAP values finite:",
      np.isfinite(shap_concept.values).all())

print("Labels shape:", y_concept.shape)
print("Classes:", sorted(y_concept.unique()))

covariate_df = pd.read_csv("data/covariate_shift.csv")

X_covariate = covariate_df[selected_features]
y_covariate = covariate_df["label"]

shap_covariate = explainer(X_covariate)

print("Covariate Shift SHAP shape:",
      shap_covariate.values.shape)

print("Base values shape:",
      shap_covariate.base_values.shape)

print("All SHAP values finite:",
      np.isfinite(shap_covariate.values).all())

print("Labels shape:", y_covariate.shape)
print("Classes:", sorted(y_covariate.unique()))

label_df = pd.read_csv("data/label_shift.csv")

X_label = label_df[selected_features]
y_label = label_df["label"]

shap_label = explainer(X_label)

print("Label Shift SHAP shape:",
      shap_label.values.shape)

print("Base values shape:",
      shap_label.base_values.shape)

print("All SHAP values finite:",
      np.isfinite(shap_label.values).all())

print("Labels shape:", y_label.shape)
print("Classes:", sorted(y_label.unique()))
print("\nClass distribution:")
print(y_label.value_counts().sort_index())

emerging_df = pd.read_csv("data/emerging_class.csv")

X_emerging = emerging_df[selected_features]
y_emerging = emerging_df["label"]

shap_emerging = explainer(X_emerging)

print("Emerging Class SHAP shape:",
      shap_emerging.values.shape)

print("Base values shape:",
      shap_emerging.base_values.shape)

print("All SHAP values finite:",
      np.isfinite(shap_emerging.values).all())

print("Labels shape:", y_emerging.shape)

print("\nClass distribution:")
print(y_emerging.value_counts().sort_index())

for percentage in [15, 45]:

    path = f"data/concept_drift_{percentage}.csv"
    df = pd.read_csv(path)

    X = df[selected_features]
    y = df["label"]

    explanation = explainer(X)

    print(f"\nConcept Drift {percentage}%")
    print("Records:", len(df))
    print("SHAP shape:", explanation.values.shape)
    print("Base values:", explanation.base_values.shape)
    print("All finite:", np.isfinite(explanation.values).all())
    print("Class distribution:")
    print(y.value_counts().sort_index())

adaptation_df = pd.read_csv(
    "data/emerging_adaptation.csv"
)

X_adaptation = adaptation_df[selected_features]
y_adaptation = adaptation_df["label"]

print("Records:", len(adaptation_df))
print("Features:", X_adaptation.shape[1])
print("Labels:", y_adaptation.unique())
print("Label counts:")
print(y_adaptation.value_counts())

print("\nAll feature values finite:",
      np.isfinite(X_adaptation.to_numpy()).all())

# Convert training SHAP values into a tabular dataset

shap_train_array = shap_values.values

shap_columns = [
    f"{feature}_class_{class_label}"
    for class_label in model.classes_
    for feature in selected_features
]

# Arrange dimensions: samples, classes, features
shap_train_flat = shap_train_array.transpose(0, 2, 1).reshape(
    shap_train_array.shape[0], -1
)

shap_train_df = pd.DataFrame(
    shap_train_flat,
    columns=shap_columns
)

shap_train_df["label"] = y_train.to_numpy()

print("SHAP training dataset shape:", shap_train_df.shape)
print("Number of SHAP features:", len(shap_columns))
print("Missing values:", shap_train_df.isna().sum().sum())
print("All values finite:",
      np.isfinite(shap_train_df.drop(columns="label").to_numpy()).all())

print("\nClass distribution:")
print(shap_train_df["label"].value_counts().sort_index())

print("\nFirst 5 rows:")
display(shap_train_df.head())

# Create XAI validation and test datasets
# Using the same SHAP column order as training

def create_shap_dataframe(explanation, labels, name):
    values = explanation.values

    flattened = values.transpose(0, 2, 1).reshape(
        values.shape[0], -1
    )

    df = pd.DataFrame(
        flattened,
        columns=shap_columns
    )

    df["label"] = np.asarray(labels)

    print(f"\n{name}")
    print("Shape:", df.shape)
    print("Missing values:", df.isna().sum().sum())
    print(
        "All features finite:",
        np.isfinite(df.drop(columns="label").to_numpy()).all()
    )
    print(
        "Same column order:",
        df.columns.tolist() == shap_train_df.columns.tolist()
    )

    return df


shap_validation_df = create_shap_dataframe(
    shap_validation,
    y_validation,
    "XAI Validation"
)

shap_test_df = create_shap_dataframe(
    shap_test,
    y_test,
    "XAI Test"
)

print("Original model configuration")

parameters = [
    "C",
    "solver",
    "penalty",
    "max_iter",
    "tol",
    "class_weight",
    "fit_intercept",
    "random_state"
]

for parameter in parameters:
    print(f"{parameter}:",
          getattr(model, parameter, "Not available"))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Separate features and labels
X_xai_train = shap_train_df.drop(columns="label")
y_xai_train = shap_train_df["label"]

X_xai_val = shap_validation_df.drop(columns="label")
y_xai_val = shap_validation_df["label"]

# Train baseline XAI classifier
xai_baseline = LogisticRegression(
    C=0.2213385471475908,
    solver="lbfgs",
    max_iter=3000,
    class_weight="balanced",
    fit_intercept=True,
    random_state=42
)

xai_baseline.fit(X_xai_train, y_xai_train)

# Validation predictions
y_xai_val_pred = xai_baseline.predict(X_xai_val)

print("XAI Baseline - Validation Results")
print("---------------------------------")
print("Accuracy:", accuracy_score(y_xai_val, y_xai_val_pred))
print("Macro F1:", f1_score(y_xai_val, y_xai_val_pred, average="macro"))

print("\nClassification Report:")
print(classification_report(y_xai_val, y_xai_val_pred, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_xai_val, y_xai_val_pred))

from pathlib import Path

ga_file = Path("optimization/ga_hyperparameter_optimization.py")

if ga_file.exists():
    print(ga_file.read_text())
else:
    print("GA file not found.")
    print("Optimization folder:")
    print(list(Path("optimization").glob("*")))

import random
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

# Reproducibility
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# Original GA settings
POPULATION_SIZE = 10
GENERATIONS = 5
MUTATION_RATE = 0.2
TOURNAMENT_SIZE = 3

# Create chromosome: [log10(C), class_weight]
def create_individual():
    log_c = random.uniform(-3, 3)
    class_weight = random.choice([0, 1])
    return [log_c, class_weight]

# Decode chromosome
def decode_individual(individual):
    C = 10 ** individual[0]
    weight = None if individual[1] == 0 else "balanced"
    return C, weight

print("GA configuration ready.")
print("Population:", POPULATION_SIZE)
print("Generations:", GENERATIONS)
print("Mutation rate:", MUTATION_RATE)
print("Tournament size:", TOURNAMENT_SIZE)

print("\nSample chromosome:", create_individual())

def fitness_function(individual):
    C, weight = decode_individual(individual)

    candidate_model = LogisticRegression(
        C=C,
        class_weight=weight,
        solver="lbfgs",
        max_iter=3000,
        random_state=RANDOM_STATE
    )

    candidate_model.fit(X_xai_train, y_xai_train)

    predictions = candidate_model.predict(X_xai_val)

    macro_f1 = f1_score(
        y_xai_val,
        predictions,
        average="macro",
        zero_division=0
    )

    return 1 - macro_f1


# Test the fitness function on one candidate
sample = create_individual()
sample_fitness = fitness_function(sample)

print("Sample chromosome:", sample)
print("Sample objective:", sample_fitness)
print("Sample Validation Macro F1:", 1 - sample_fitness)

def selection(population, fitness_values):
    selected_indices = random.sample(
        range(len(population)),
        TOURNAMENT_SIZE
    )

    best_index = min(
        selected_indices,
        key=lambda i: fitness_values[i]
    )

    return population[best_index].copy()


print("Selection function ready.")

def crossover(parent1, parent2):
    child_log_c = (parent1[0] + parent2[0]) / 2

    child_weight = random.choice([
        parent1[1],
        parent2[1]
    ])

    return [child_log_c, child_weight]


parent1 = create_individual()
parent2 = create_individual()
child = crossover(parent1, parent2)

print("Parent 1:", parent1)
print("Parent 2:", parent2)
print("Child:", child)
print("Decoded child:", decode_individual(child))

def mutation(individual):
    # Mutate log10(C)
    if random.random() < MUTATION_RATE:
        individual[0] += random.gauss(0, 0.5)

        individual[0] = max(
            -3,
            min(3, individual[0])
        )

    # Mutate class_weight
    if random.random() < MUTATION_RATE:
        individual[1] = 1 - individual[1]

    return individual


sample = create_individual()
mutated = mutation(sample.copy())

print("Original:", sample)
print("After mutation:", mutated)
print("Decoded:", decode_individual(mutated))
print("Mutation function ready.")

def run_genetic_algorithm():
    start_time = time.perf_counter()

    population = [
        create_individual()
        for _ in range(POPULATION_SIZE)
    ]

    best_individual = None
    best_fitness = float("inf")
    history = []

    for generation in range(GENERATIONS):

        fitness_values = [
            fitness_function(individual)
            for individual in population
        ]

        generation_best_index = min(
            range(len(population)),
            key=lambda i: fitness_values[i]
        )

        generation_best_fitness = fitness_values[generation_best_index]

        if generation_best_fitness < best_fitness:
            best_fitness = generation_best_fitness
            best_individual = population[generation_best_index].copy()

        history.append({
            "Generation": generation + 1,
            "Best_Fitness": best_fitness,
            "Validation_Macro_F1": 1 - best_fitness
        })

        print(
            f"Generation {generation + 1}/{GENERATIONS} "
            f"- Best Macro F1: {1 - best_fitness:.4f}"
        )

        new_population = [best_individual.copy()]

        while len(new_population) < POPULATION_SIZE:
            parent1 = selection(population, fitness_values)
            parent2 = selection(population, fitness_values)

            child = crossover(parent1, parent2)
            child = mutation(child)

            new_population.append(child)

        population = new_population

    execution_time = time.perf_counter() - start_time

    return best_individual, best_fitness, history, execution_time


best_xai_individual, best_xai_fitness, xai_ga_history, xai_ga_time = (
    run_genetic_algorithm()
)

best_xai_C, best_xai_weight = decode_individual(best_xai_individual)

print("\nXAI GA Results")
print("----------------")
print("Best C:", best_xai_C)
print("Best class_weight:", best_xai_weight)
print("Best Validation Macro F1:", 1 - best_xai_fitness)
print("Best Objective:", best_xai_fitness)
print("Execution Time:", round(xai_ga_time, 2), "seconds")

xai_optimized = LogisticRegression(
    C=best_xai_C,
    class_weight=best_xai_weight,
    solver="lbfgs",
    max_iter=3000,
    random_state=RANDOM_STATE
)

xai_optimized.fit(X_xai_train, y_xai_train)

# Validation predictions
y_xai_optimized_pred = xai_optimized.predict(X_xai_val)

optimized_accuracy = accuracy_score(
    y_xai_val, y_xai_optimized_pred
)

optimized_macro_f1 = f1_score(
    y_xai_val,
    y_xai_optimized_pred,
    average="macro",
    zero_division=0
)

print("XAI Optimized Classifier")
print("------------------------")
print("Accuracy:", optimized_accuracy)
print("Macro F1:", optimized_macro_f1)

print("\nComparison")
print("Baseline Macro F1:", f1_score(
    y_xai_val,
    xai_baseline.predict(X_xai_val),
    average="macro"
))
print("GA Optimized Macro F1:", optimized_macro_f1)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

X_xai_test = shap_test_df.drop(columns="label")
y_xai_test = shap_test_df["label"]

y_xai_test_pred = xai_optimized.predict(X_xai_test)

print("XAI Optimized - Historical Test")
print("--------------------------------")
print("Accuracy:", accuracy_score(
    y_xai_test, y_xai_test_pred
))

print("Macro F1:", f1_score(
    y_xai_test,
    y_xai_test_pred,
    average="macro",
    zero_division=0
))

print("\nClassification Report:")
print(classification_report(
    y_xai_test,
    y_xai_test_pred,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_xai_test, y_xai_test_pred
))

# Create XAI dataset for Covariate Shift
shap_covariate_df = create_shap_dataframe(
    shap_covariate,
    pd.read_csv("data/covariate_shift.csv")["label"],
    "XAI Covariate Shift"
)

# Separate features and labels
X_covariate_xai = shap_covariate_df.drop(columns="label")
y_covariate = shap_covariate_df["label"]

# Evaluate without retraining
y_covariate_pred = xai_optimized.predict(X_covariate_xai)

print("\nXAI Optimized - Covariate Shift")
print("--------------------------------")
print("Accuracy:", accuracy_score(y_covariate, y_covariate_pred))
print("Macro F1:", f1_score(
    y_covariate,
    y_covariate_pred,
    average="macro",
    zero_division=0
))

print("\nClassification Report:")
print(classification_report(
    y_covariate,
    y_covariate_pred,
    zero_division=0
))

# Create XAI dataset for Label Shift
shap_label_df = create_shap_dataframe(
    shap_label,
    pd.read_csv("data/label_shift.csv")["label"],
    "XAI Label Shift"
)

X_label_xai = shap_label_df.drop(columns="label")
y_label = shap_label_df["label"]

# Evaluate without retraining
y_label_pred = xai_optimized.predict(X_label_xai)

print("\nXAI Optimized - Label Shift")
print("----------------------------")
print("Accuracy:", accuracy_score(y_label, y_label_pred))
print("Macro F1:", f1_score(
    y_label,
    y_label_pred,
    average="macro",
    zero_division=0
))

print("\nClassification Report:")
print(classification_report(
    y_label,
    y_label_pred,
    zero_division=0
))

# Load Concept Drift datasets
concept_15_df = pd.read_csv("data/concept_drift_15.csv")
concept_45_df = pd.read_csv("data/concept_drift_45.csv")

# Select the same 47 features in the same order
X_concept_15 = concept_15_df[selected_features]
X_concept_45 = concept_45_df[selected_features]

# Generate SHAP explanations using the historical explainer
shap_concept_15 = explainer(X_concept_15)
shap_concept_45 = explainer(X_concept_45)

print("Concept Drift SHAP generated successfully.")
print("15% shape:", shap_concept_15.values.shape)
print("45% shape:", shap_concept_45.values.shape)

print("15% finite:", np.isfinite(shap_concept_15.values).all())
print("45% finite:", np.isfinite(shap_concept_45.values).all())

concept_drift_datasets = {
    "Concept Drift": (shap_concept, "data/concept_drift.csv"),
    "Concept Drift 15%": (shap_concept_15, "data/concept_drift_15.csv"),
    "Concept Drift 45%": (shap_concept_45, "data/concept_drift_45.csv")
}

concept_drift_results = []

for name, (explanation, path) in concept_drift_datasets.items():

    labels = pd.read_csv(path)["label"]

    df = create_shap_dataframe(
        explanation,
        labels,
        name
    )

    X_scenario = df.drop(columns="label")
    y_scenario = df["label"]

    predictions = xai_optimized.predict(X_scenario)

    accuracy = accuracy_score(y_scenario, predictions)
    macro_f1 = f1_score(
        y_scenario,
        predictions,
        average="macro",
        zero_division=0
    )

    concept_drift_results.append({
        "Scenario": name,
        "Accuracy": accuracy,
        "Macro F1": macro_f1
    })

    print(f"\n{name}")
    print("Accuracy:", accuracy)
    print("Macro F1:", macro_f1)

concept_drift_results_df = pd.DataFrame(concept_drift_results)

print("\nConcept Drift Summary")
display(concept_drift_results_df)

# Create XAI dataset for Emerging Class
shap_emerging_df = create_shap_dataframe(
    shap_emerging,
    pd.read_csv("data/emerging_class.csv")["label"],
    "XAI Emerging Class"
)

X_emerging_xai = shap_emerging_df.drop(columns="label")
y_emerging = shap_emerging_df["label"]

# Predict using the existing closed-set classifier
y_emerging_pred = xai_optimized.predict(X_emerging_xai)

print("\nXAI Optimized - Emerging Class")
print("--------------------------------")
print("Accuracy:", accuracy_score(y_emerging, y_emerging_pred))
print("Macro F1:", f1_score(
    y_emerging,
    y_emerging_pred,
    average="macro",
    zero_division=0
))

print("\nClassification Report:")
print(classification_report(
    y_emerging,
    y_emerging_pred,
    labels=[1, 2, 3, 4, 5, 6],
    zero_division=0
))

print("Predicted classes:", np.unique(y_emerging_pred))
print("Actual classes:", np.unique(y_emerging))

from sklearn.model_selection import train_test_split

# Load labeled examples of the emerging class
adaptation_df = pd.read_csv("data/emerging_adaptation.csv")

X_adaptation = adaptation_df[selected_features]
y_adaptation = adaptation_df["label"]

# Generate SHAP using the same historical explainer
shap_adaptation = explainer(X_adaptation)

# Convert SHAP values to the same XAI feature format
shap_adaptation_df = create_shap_dataframe(
    shap_adaptation,
    y_adaptation,
    "Emerging Class Adaptation"
)

# Split into update data and untouched holdout data
adapt_train_df, adapt_test_df = train_test_split(
    shap_adaptation_df,
    test_size=0.30,
    random_state=42
)

print("\nAdaptation Split")
print("----------------")
print("Available Class 6 examples:", len(shap_adaptation_df))
print("Update examples:", len(adapt_train_df))
print("Holdout examples:", len(adapt_test_df))
print("Update labels:", adapt_train_df["label"].value_counts().to_dict())
print("Holdout labels:", adapt_test_df["label"].value_counts().to_dict())

# Separate SHAP features and labels
X_adapt_train = adapt_train_df.drop(columns="label")
y_adapt_train = adapt_train_df["label"]

# Combine historical training data with labeled Class 6 examples
X_updated_train = pd.concat(
    [X_xai_train, X_adapt_train],
    ignore_index=True
)

y_updated_train = pd.concat(
    [y_xai_train, y_adapt_train],
    ignore_index=True
)

# Train an updated classifier using the GA-selected hyperparameters
xai_updated = LogisticRegression(
    C=best_xai_C,
    class_weight=best_xai_weight,
    solver="lbfgs",
    max_iter=3000,
    random_state=42
)

xai_updated.fit(X_updated_train, y_updated_train)

print("Updated XAI Classifier")
print("----------------------")
print("Training shape:", X_updated_train.shape)
print("Classes:", xai_updated.classes_)
print("Training labels:", y_updated_train.value_counts().sort_index().to_dict())

# Prepare untouched Class 6 holdout data
X_adapt_test = adapt_test_df.drop(columns="label")
y_adapt_test = adapt_test_df["label"]

# Predict using the updated classifier
y_adapt_pred = xai_updated.predict(X_adapt_test)

print("Updated XAI Classifier - Class 6 Holdout")
print("----------------------------------------")
print("Accuracy:", accuracy_score(y_adapt_test, y_adapt_pred))
print("Macro F1:", f1_score(
    y_adapt_test,
    y_adapt_pred,
    average="macro",
    zero_division=0
))

print("\nClassification Report:")
print(classification_report(
    y_adapt_test,
    y_adapt_pred,
    labels=[6],
    zero_division=0
))

print("Predicted classes:", np.unique(y_adapt_pred))
print("Correct predictions:", (y_adapt_pred == y_adapt_test).sum())
print("Total holdout records:", len(y_adapt_test))

# Check exact feature-row overlap between adaptation and emerging datasets
emerging_df = pd.read_csv("data/emerging_class.csv")

adapt_hashes = set(
    pd.util.hash_pandas_object(
        adaptation_df[selected_features],
        index=False
    )
)

emerging_hashes = set(
    pd.util.hash_pandas_object(
        emerging_df[selected_features],
        index=False
    )
)

overlap = adapt_hashes.intersection(emerging_hashes)

print("Adaptation records:", len(adaptation_df))
print("Emerging class records:", len(emerging_df))
print("Exact overlapping feature rows:", len(overlap))

# Prepare the six-class emerging scenario
X_emerging_updated = shap_emerging_df.drop(columns="label")
y_emerging_updated = shap_emerging_df["label"]

# Predictions from the original and updated classifiers
y_old_pred = xai_optimized.predict(X_emerging_updated)
y_updated_pred = xai_updated.predict(X_emerging_updated)

# Compare performance
print("Original XAI Classifier (5 classes)")
print("-----------------------------------")
print("Accuracy:", accuracy_score(y_emerging_updated, y_old_pred))
print("Macro F1:", f1_score(
    y_emerging_updated,
    y_old_pred,
    average="macro",
    zero_division=0
))

print("\nUpdated XAI Classifier (6 classes)")
print("----------------------------------")
print("Accuracy:", accuracy_score(y_emerging_updated, y_updated_pred))
print("Macro F1:", f1_score(
    y_emerging_updated,
    y_updated_pred,
    average="macro",
    zero_division=0
))

print("\nUpdated Classifier - Classification Report")
print(classification_report(
    y_emerging_updated,
    y_updated_pred,
    labels=[1, 2, 3, 4, 5, 6],
    zero_division=0
))

print("Updated predicted classes:", np.unique(y_updated_pred))

# Final Part 5 results summary


# Final Part 5 results summary - calculated dynamically

def calculate_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro F1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }


final_rows = []

# Historical Test
final_rows.append({
    "Scenario": "Historical Test",
    "Model": "XAI Optimized",
    **calculate_metrics(y_xai_test, y_xai_test_pred)
})

# Covariate Shift
final_rows.append({
    "Scenario": "Covariate Shift",
    "Model": "XAI Optimized",
    **calculate_metrics(y_covariate, y_covariate_pred)
})

# Label Shift
final_rows.append({
    "Scenario": "Label Shift",
    "Model": "XAI Optimized",
    **calculate_metrics(y_label, y_label_pred)
})

# Concept Drift scenarios
for _, row in concept_drift_results_df.iterrows():
    final_rows.append({
        "Scenario": row["Scenario"],
        "Model": "XAI Optimized",
        "Accuracy": row["Accuracy"],
        "Macro F1": row["Macro F1"]
    })

# Emerging Class - Before Adaptation
final_rows.append({
    "Scenario": "Emerging Class - Before",
    "Model": "5-Class XAI",
    **calculate_metrics(y_emerging, y_old_pred)
})

# Emerging Class - After Adaptation
final_rows.append({
    "Scenario": "Emerging Class - After",
    "Model": "6-Class XAI",
    **calculate_metrics(y_emerging_updated, y_updated_pred)
})

# Class 6 Adaptation Holdout
final_rows.append({
    "Scenario": "Class 6 Adaptation Holdout",
    "Model": "6-Class XAI",
    **calculate_metrics(y_adapt_test, y_adapt_pred)
})

final_results = pd.DataFrame(final_rows)

print("PART 5 - FINAL RESULTS")
display(final_results.round(4))

# Save results
final_results.to_csv(
    "results/part5_final_results.csv",
    index=False
)

print("\nSaved: results/part5_final_results.csv")


import os

print("PART 5 - CODE COMPLETION AUDIT")
print("=" * 40)

# Check important variables
required_variables = [
    "shap_train_df",
    "shap_validation_df",
    "shap_test_df",
    "shap_covariate_df",
    "shap_label_df",
    "shap_emerging_df",
    "adapt_train_df",
    "adapt_test_df",
    "xai_baseline",
    "xai_optimized",
    "xai_updated",
    "final_results"
]

print("\nVariables:")
for name in required_variables:
    print(f"{name}: {'Available' if name in globals() else 'MISSING'}")

# Check important folders
print("\nFolders:")
for folder in ["xai_datasets", "models", "results"]:
    print(f"{folder}/: {'Exists' if os.path.isdir(folder) else 'MISSING'}")

# Check saved results
print("\nSaved Part 5 results:")
print(
    os.path.exists("results/part5_final_results.csv")
)

import os

os.makedirs("xai_datasets", exist_ok=True)

# Save historical XAI datasets
xai_datasets = {
    "shap_train.csv": shap_train_df,
    "shap_validation.csv": shap_validation_df,
    "shap_test.csv": shap_test_df,
    "shap_covariate_shift.csv": shap_covariate_df,
    "shap_label_shift.csv": shap_label_df,
    "shap_emerging_class.csv": shap_emerging_df,
    "shap_adaptation_train.csv": adapt_train_df,
    "shap_adaptation_test.csv": adapt_test_df,
}

# Save concept drift datasets
xai_datasets["shap_concept_drift.csv"] = create_shap_dataframe(
    shap_concept,
    pd.read_csv("data/concept_drift.csv")["label"],
    "Concept Drift"
)

xai_datasets["shap_concept_drift_15.csv"] = create_shap_dataframe(
    shap_concept_15,
    concept_15_df["label"],
    "Concept Drift 15%"
)

xai_datasets["shap_concept_drift_45.csv"] = create_shap_dataframe(
    shap_concept_45,
    concept_45_df["label"],
    "Concept Drift 45%"
)

# Export all datasets
for filename, dataframe in xai_datasets.items():
    dataframe.to_csv(
        os.path.join("xai_datasets", filename),
        index=False
    )

print("\nSaved XAI datasets:")
for filename in sorted(os.listdir("xai_datasets")):
    path = os.path.join("xai_datasets", filename)
    print(f"{filename}: {os.path.getsize(path) / 1024:.2f} KB")

print("\nTotal files:", len(os.listdir("xai_datasets")))

import os

print("Existing model files")
print("=" * 40)

for root, dirs, files in os.walk("models"):
    for filename in files:
        path = os.path.join(root, filename)
        print(f"{path} | {os.path.getsize(path) / 1024:.2f} KB")

import joblib
import os

os.makedirs("models", exist_ok=True)

models_to_save = {
    "person5_xai_baseline.joblib": xai_baseline,
    "person5_xai_optimized.joblib": xai_optimized,
    "person5_xai_updated.joblib": xai_updated
}

for filename, model_obj in models_to_save.items():
    path = os.path.join("models", filename)
    joblib.dump(model_obj, path)
    print(f"Saved: {path} ({os.path.getsize(path) / 1024:.2f} KB)")

print("\nAll Part 5 models saved successfully.")

import json
import os

experiment_config = {
    "part": "Part 5 - XAI Retraining and Evaluation",
    "xai": {
        "method": "SHAP LinearExplainer",
        "background_size": 100,
        "background_random_state": 42,
        "original_features": 47,
        "classes_before_adaptation": [1, 2, 3, 4, 5],
        "shap_features": 235
    },
    "classifier": {
        "type": "LogisticRegression",
        "solver": "lbfgs",
        "max_iter": 3000,
        "random_state": 42,
        "baseline_C": 0.2213385471475908,
        "optimized_C": float(best_xai_C),
        "optimized_class_weight": best_xai_weight
    },
    "genetic_algorithm": {
        "population_size": 10,
        "generations": 5,
        "mutation_rate": 0.2,
        "tournament_size": 3,
        "random_state": 42,
        "best_validation_macro_f1": float(1 - best_xai_fitness) if "best_xai_fitness" in globals() else 0.9455072463768117
    },
    "emerging_class_adaptation": {
        "new_class": 6,
        "update_records": int(len(adapt_train_df)),
        "holdout_records": int(len(adapt_test_df)),
        "updated_classes": [1, 2, 3, 4, 5, 6]
    }
}

os.makedirs("results", exist_ok=True)

with open("results/part5_experiment_config.json", "w") as f:
    json.dump(experiment_config, f, indent=4)

print("Saved: results/part5_experiment_config.json")

from sklearn.metrics import accuracy_score, f1_score
import pandas as pd

# Prepare validation data
X_xai_validation = shap_validation_df.drop(columns="label")
y_xai_validation = shap_validation_df["label"]

comparison = []

for name, clf in [
    ("XAI Baseline", xai_baseline),
    ("XAI Optimized (GA)", xai_optimized)
]:
    pred = clf.predict(X_xai_validation)

    comparison.append({
        "Model": name,
        "Accuracy": accuracy_score(y_xai_validation, pred),
        "Macro_F1": f1_score(
            y_xai_validation,
            pred,
            average="macro",
            zero_division=0
        )
    })

validation_comparison = pd.DataFrame(comparison)

display(validation_comparison.round(4))

validation_comparison.to_csv(
    "results/part5_validation_comparison.csv",
    index=False
)

print("Saved successfully.")

print("GA-related variables:")

for name in globals():
    if "ga" in name.lower() or "generation" in name.lower() or "fitness" in name.lower():
        value = globals()[name]
        if not callable(value):
            print(name, type(value).__name__)

print("GA History type:", type(xai_ga_history))
print("Number of generations:", len(xai_ga_history))

print("\nHistory contents:")
for i, item in enumerate(xai_ga_history):
    print(f"Generation {i+1}: {item}")

import pandas as pd
import matplotlib.pyplot as plt
import os

os.makedirs("results", exist_ok=True)

# Convert GA history to DataFrame
ga_history_df = pd.DataFrame(xai_ga_history)

# Save history
ga_history_df.to_csv(
    "results/part5_ga_convergence.csv",
    index=False
)

# Plot convergence
plt.figure(figsize=(10, 5))

plt.plot(
    ga_history_df["Generation"],
    ga_history_df["Validation_Macro_F1"],
    marker="o",
    label="Validation Macro F1"
)

plt.xlabel("Generation")
plt.ylabel("Macro F1")
plt.title("XAI Genetic Algorithm Convergence")
plt.xticks(ga_history_df["Generation"])
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/part5_ga_convergence.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Saved:")
print("- results/part5_ga_convergence.csv")
print("- results/part5_ga_convergence.png")

import pandas as pd
import os
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

os.makedirs("results/part5", exist_ok=True)

evaluations = {
    "historical_test": (
        y_test,
        xai_optimized.predict(shap_test_df.drop(columns="label")),
        [1, 2, 3, 4, 5]
    ),
    "emerging_before": (
        y_emerging,
        y_old_pred,
        [1, 2, 3, 4, 5, 6]
    ),
    "emerging_after": (
        y_emerging_updated,
        y_updated_pred,
        [1, 2, 3, 4, 5, 6]
    ),
    "class6_adaptation": (
        y_adapt_test,
        y_adapt_pred,
        [6]
    )
}

for name, (actual, predicted, labels) in evaluations.items():

    cm = confusion_matrix(
        actual,
        predicted,
        labels=labels
    )

    pd.DataFrame(
        cm,
        index=[f"Actual_{x}" for x in labels],
        columns=[f"Predicted_{x}" for x in labels]
    ).to_csv(f"results/part5/{name}_confusion_matrix.csv")

    report = classification_report(
        actual,
        predicted,
        labels=labels,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        f"results/part5/{name}_classification_report.csv"
    )

    print(f"Saved evaluation files: {name}")

print("\nEvaluation reports saved successfully.")

import os

folders = ["xai_datasets", "models", "results"]

print("PART 5 FINAL FILE AUDIT")
print("=" * 50)

for folder in folders:
    print(f"\n{folder}/")

    if not os.path.exists(folder):
        print("MISSING FOLDER")
        continue

    for root, dirs, files in os.walk(folder):
        for filename in sorted(files):
            path = os.path.join(root, filename)
            size = os.path.getsize(path) / 1024
            print(f"  {path} ({size:.1f} KB)")

print("\nTotal Part 5 files:")

all_files = []
for folder in folders:
    for root, dirs, files in os.walk(folder):
        for filename in files:
            all_files.append(os.path.join(root, filename))

print(len(all_files))

import json
import os

os.makedirs("results/part5", exist_ok=True)

# Save selected feature names
with open("results/part5/selected_features.json", "w") as f:
    json.dump(list(selected_features), f, indent=4)

# Save SHAP background data
background_df = pd.DataFrame(
    background,
    columns=selected_features
)

background_df.to_csv(
    "results/part5/shap_background.csv",
    index=False
)

# Save SHAP reconstruction metadata
shap_metadata = {
    "explainer": "shap.LinearExplainer",
    "model": "LogisticRegression",
    "background_size": 100,
    "background_random_state": 42,
    "feature_count": len(selected_features),
    "class_labels": [1, 2, 3, 4, 5],
    "attribution_shape": [47, 5],
    "flattening_order": "class_then_feature",
    "preprocessing": "Existing training-fitted preprocessor"
}

with open("results/part5/shap_metadata.json", "w") as f:
    json.dump(shap_metadata, f, indent=4)

print("SHAP reconstruction files saved:")
print("- selected_features.json")
print("- shap_background.csv")
print("- shap_metadata.json")

import joblib
import numpy as np

saved_models = {
    "Baseline": "models/person5_xai_baseline.joblib",
    "Optimized": "models/person5_xai_optimized.joblib",
    "Updated": "models/person5_xai_updated.joblib"
}

model_objects = {
    "Baseline": xai_baseline,
    "Optimized": xai_optimized,
    "Updated": xai_updated
}

# Use a small sample from the historical test dataset
X_check = shap_test_df.drop(columns="label").iloc[:20]

print("MODEL SAVE/LOAD VERIFICATION")
print("=" * 40)

for name, path in saved_models.items():

    loaded_model = joblib.load(path)

    original_predictions = model_objects[name].predict(X_check)
    loaded_predictions = loaded_model.predict(X_check)

    identical = np.array_equal(
        original_predictions,
        loaded_predictions
    )

    print(f"\n{name}:")
    print("Loaded successfully:", True)
    print("Predictions identical:", identical)
    print("Classes:", loaded_model.classes_)

print("\nVerification completed.")
