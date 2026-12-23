import json
import joblib
import pandas as pd
import shap

MODEL_PATH = "models/person3_optimized_logistic_regression.joblib"
FEATURES_PATH = "results/person2/selected_features.json"
TRAIN_DATA_PATH = "data/selected/historical_train.csv"


with open(FEATURES_PATH, "r") as file:
    selected_features = json.load(file)["features"]


model = joblib.load(MODEL_PATH)


data = pd.read_csv(TRAIN_DATA_PATH)


X_train = data[selected_features]
y_train = data["label"]


assert len(selected_features) == model.n_features_in_
assert list(X_train.columns) == selected_features
assert not X_train.isnull().any().any()

print("Data loaded successfully!")
print("Training samples:", X_train.shape[0])
print("Selected features:", X_train.shape[1])
print("Classes:", model.classes_)
print("Target distribution:")
print(y_train.value_counts().sort_index())


background = X_train.sample(
    n=100,
    random_state=42
)

explainer = shap.LinearExplainer(
    model,
    background
)

shap_values = explainer(X_train)

print("\nSHAP analysis completed!")
print("SHAP values shape:", shap_values.values.shape)
print("Feature names:", len(shap_values.feature_names))
print("Number of classes:", len(model.classes_))

import numpy as np

# Convert SHAP values into a DataFrame
shap_array = shap_values.values

# Create feature names for each class
shap_columns = [
    f"{feature}_class_{class_label}"
    for class_index, class_label in enumerate(model.classes_)
    for feature in selected_features
]

shap_reshaped = shap_array.transpose(0, 2, 1).reshape(
    shap_array.shape[0],
    -1
)

shap_dataset = pd.DataFrame(
    shap_reshaped,
    columns=shap_columns
)

shap_dataset["label"] = y_train.reset_index(drop=True)

OUTPUT_PATH = "explainable_ai/xai_datasets/shap_dataset.csv"

shap_dataset.to_csv(OUTPUT_PATH, index=False)

print("\nSHAP dataset created successfully!")
print("Dataset shape:", shap_dataset.shape)
print("Output path:", OUTPUT_PATH)
print("First 5 columns:", shap_dataset.columns[:5].tolist())
print("Last column:", shap_dataset.columns[-1])
