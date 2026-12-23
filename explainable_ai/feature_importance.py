
import json
import pandas as pd
import matplotlib.pyplot as plt

FEATURES_PATH = "results/person2/selected_features.json"
SHAP_DATA_PATH = "explainable_ai/xai_datasets/shap_dataset.csv"

with open(FEATURES_PATH, "r") as file:
    selected_features = json.load(file)["features"]

shap_data = pd.read_csv(SHAP_DATA_PATH)

importance = []

for feature in selected_features:
    class_columns = [
        column for column in shap_data.columns
        if column.startswith(feature + "_class_")
    ]

    mean_importance = shap_data[class_columns].abs().to_numpy().mean()

    importance.append({
        "feature": feature,
        "mean_abs_shap": mean_importance
    })

importance_df = pd.DataFrame(importance)
importance_df = importance_df.sort_values(
    by="mean_abs_shap",
    ascending=False
)

importance_df.to_csv(
    "explainable_ai/feature_importance.csv",
    index=False
)

top_features = importance_df.head(20).sort_values(
    by="mean_abs_shap"
)

plt.figure(figsize=(10, 8))
plt.barh(
    top_features["feature"],
    top_features["mean_abs_shap"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Feature")
plt.title("Top 20 Features - SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    "explainable_ai/feature_importance.png",
    dpi=300
)

plt.show()

print("Feature importance analysis completed!")
print("\nTop 10 important features:")
print(importance_df.head(10).to_string(index=False))
