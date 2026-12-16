"""
Person 1 - Gas Sensor Array Drift Dataset preparation (Tasks 1-5).

Source: https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset
Place this script in optimization-project/code/ and the extracted
batch1.dat ... batch10.dat files in optimization-project/Dataset/.

Run from the project root:
    python code/person1_dataset_preparation.py

Optional: --source PATH (folder containing the batch files), --output-root PATH
"""

import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Save plots without opening interactive windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors


SEED = 42
FEATURES = [f"feature_{i}" for i in range(1, 129)]
TARGET = "label"
GASES = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia",
         4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}
EMERGING_CLASS = 6
BATCH_MONTHS = {
    1: "1-2",
    2: "3, 4, 8, 9, 10",
    3: "11-13",
    4: "14-15",
    5: "16",
    6: "17-20",
    7: "21",
    8: "22-23",
    9: "24, 30",
    10: "36"
}


def load_dataset(source):
    """Load all ten temporal batches, keeping their original order."""
    batches = []
    for batch in range(1, 11):
        path = source / f"batch{batch}.dat"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Extract the UCI ZIP into Dataset/ "
                "or pass --source with the correct folder."
            )

        X, y = load_svmlight_file(str(path), n_features=128)
        frame = pd.DataFrame(X.toarray(), columns=FEATURES)
        frame["batch"] = batch
        frame[TARGET] = y.astype(int)
        batches.append(frame)

    return pd.concat(batches, ignore_index=True)


def save_prepared(frame, filename, data_dir, preprocessor):
    """Transform feature columns only, preserving the original integer labels."""
    transformed = preprocessor.transform(frame[FEATURES])
    output = pd.DataFrame(transformed, columns=FEATURES)
    output[TARGET] = frame[TARGET].to_numpy(dtype=int)
    assert np.isfinite(output[FEATURES].to_numpy()).all()
    output.to_csv(data_dir / filename, index=False, float_format="%.10g")


def create_concept_drift(future, fraction):
    """Simulate a new label rule for the highest-response region of feature_1."""
    changed = future.copy()
    count = round(fraction * len(future))
    indices = changed["feature_1"].nlargest(count).index
    # Cycle known classes 1 -> 2 -> 3 -> 4 -> 5 -> 1.
    # This intentionally changes the label policy, not the underlying gas.
    changed.loc[indices, TARGET] = changed.loc[indices, TARGET] % 5 + 1
    return changed


def make_plots(raw, train, future, covariate, label_shift, concept, emerging, results):
    """Save EDA and scenario-comparison plots using raw feature values."""
    fig, ax = plt.subplots(figsize=(9, 4))
    raw.groupby("batch").size().plot.bar(ax=ax, color="steelblue")
    ax.set(title="Records in each batch", xlabel="Batch", ylabel="Record count")
    fig.tight_layout()
    fig.savefig(results / "person1_batch_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    raw[TARGET].map(GASES).value_counts().plot.bar(ax=ax, color="steelblue")
    ax.set(title="Original gas distribution", xlabel="Gas", ylabel="Record count")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(results / "person1_class_distribution.png", dpi=150)
    plt.close(fig)

    # Restrict histogram display to the central 98% to make the long tail readable.
    # This changes the visualization only; no records are removed from the CSVs.
    lo, hi = raw["feature_1"].quantile([0.01, 0.99])
    bins = np.linspace(lo, hi, 35)
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, frame in [("Historical train", train), ("Future reference", future),
                        ("Covariate shift", covariate)]:
        ax.hist(frame["feature_1"], bins=bins, density=True,
                histtype="step", linewidth=2, label=name)
    ax.set(title="Covariate shift - P(X)", xlabel="Feature 1 (raw units; central 98%)",
           ylabel="Density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "person1_covariate_shift.png", dpi=150)
    plt.close(fig)

    proportions = pd.DataFrame({
        name: frame[TARGET].value_counts(normalize=True).reindex(GASES, fill_value=0)
        for name, frame in [("Historical train", train), ("Future reference", future),
                            ("Label shift", label_shift), ("Emerging class", emerging)]
    }).rename(index=GASES)
    fig, ax = plt.subplots(figsize=(10, 5))
    proportions.plot.bar(ax=ax)
    ax.set(title="Class proportions", xlabel="Gas", ylabel="Proportion")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(results / "person1_label_emerging_shift.png", dpi=150)
    plt.close(fig)
    proportions.to_csv(results / "person1_class_proportions.csv")

    matrix = pd.crosstab(future[TARGET], concept[TARGET]).reindex(
        index=range(1, 6), columns=range(1, 6), fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    for i in range(5):
        for j in range(5):
            if matrix.iloc[i, j]:
                ax.text(j, i, str(matrix.iloc[i, j]), ha="center", va="center",
                        color="white" if matrix.iloc[i, j] > matrix.to_numpy().max()/2 else "black")
    ax.set(title="Concept drift: paired labels for identical X",
           xlabel="New simulated label", ylabel="Original label",
           xticks=range(5), yticks=range(5),
           xticklabels=range(1, 6), yticklabels=range(1, 6))
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(results / "person1_concept_drift.png", dpi=150)
    plt.close(fig)


def empirical_ks_distance(a, b):

    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))

    values = np.union1d(a, b)

    cdf_a = np.searchsorted(
        a, values, side="right"
    ) / len(a)

    cdf_b = np.searchsorted(
        b, values, side="right"
    ) / len(b)

    return float(
        np.max(np.abs(cdf_a - cdf_b))
    )


def main():
    # Find the repository root irrespective of the terminal's current directory.
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent if script_dir.name.lower() == "code" else script_dir

    parser = argparse.ArgumentParser(description="Prepare Person 1 gas sensor datasets.")
    parser.add_argument("--source", type=Path, default=project_root / "Data")
    parser.add_argument("--output-root", type=Path, default=project_root)
    args = parser.parse_args()
    data_dir = args.output_root / "data"
    results_dir = args.output_root / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = args.output_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # ==============================================================
    # STEP 1: Load, combine, and save the unmodified raw dataset
    # ==============================================================
    raw = load_dataset(args.source)
    assert raw.shape == (13910, 130), f"Unexpected dataset shape: {raw.shape}"
    assert set(raw[TARGET]) == set(GASES), "Unexpected class labels."
    raw.to_csv(data_dir / "raw_dataset.csv", index=False)

    print("\nDATASET DESCRIPTION")
    print("Records:", len(raw))
    print("Sensor features:", len(FEATURES))
    print("Classes:", raw[TARGET].nunique())
    print("Temporal batches:", raw["batch"].nunique())
    print("Missing feature values:", raw[FEATURES].isna().sum().sum())
    print("Infinite feature values:", np.isinf(raw[FEATURES].to_numpy()).sum())
    print("\nClass counts:\n", raw[TARGET].map(GASES).value_counts())
    batch_info = pd.DataFrame({

    "months": pd.Series(BATCH_MONTHS),

    "records": raw["batch"].value_counts().sort_index()

    })

    batch_info.index.name = "batch"

    print("\nBatch information:\n", batch_info)

    batch_info.to_csv(
         results_dir / "person1_batch_months.csv"
    )
    raw[FEATURES].describe().to_csv(results_dir / "person1_feature_statistics.csv")
    pd.crosstab(raw["batch"], raw[TARGET].map(GASES)).to_csv(
        results_dir / "person1_batch_class_counts.csv")

    # ==============================================================
    # STEP 2: Missing values and encoding
    # ==============================================================
    # Source features are already numeric, and labels are encoded 1-6.
    # Do NOT scale the labels, batch metadata or record IDs.
    dataset = raw.copy()
    dataset[FEATURES] = dataset[FEATURES].replace([np.inf, -np.inf], np.nan)

    # ==============================================================
    # STEP 3: Split chronologically BEFORE fitting preprocessing
    # ==============================================================
    historical = dataset.loc[(dataset["batch"] <= 5) &
                             (dataset[TARGET] != EMERGING_CLASS)].copy()
    train = historical.loc[historical["batch"] <= 3].copy()
    validation = historical.loc[historical["batch"] == 4].copy()
    test = historical.loc[historical["batch"] == 5].copy()

    future = dataset.loc[(dataset["batch"] >= 6) &
                         (dataset[TARGET] != EMERGING_CLASS)].copy()

    # ==============================================================
    # STEP 4: Fit imputation/scaling on historical training data ONLY
    # ==============================================================
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor.fit(train[FEATURES])
    joblib.dump(preprocessor, data_dir / "preprocessor.joblib")
    joblib.dump(preprocessor,models_dir / "preprocessor.joblib")

    # ==============================================================
    # STEP 5: Covariate shift P(X) - sample by features, not labels
    # ==============================================================
    threshold = future["feature_1"].median()
    covariate = future.loc[future["feature_1"] >= threshold].copy()

    # ==============================================================
    # STEP 6: Label shift P(Y) - sample randomly within each class
    # ==============================================================
    groups = []
    for label, group in future.groupby(TARGET):
        if label in (1, 2):
            groups.append(group)
        else:
            groups.append(group.sample(frac=0.25, random_state=SEED + int(label)))
    label_shift = pd.concat(groups).sample(frac=1, random_state=SEED)

    # ==============================================================
    # STEP 7: Concept drift P(Y|X) - simulate systematic label changes
    # ==============================================================
    concept = create_concept_drift(future, 0.30)
    concept_15 = create_concept_drift(future, 0.15)
    concept_45 = create_concept_drift(future, 0.45)

    # ==============================================================
    # STEP 8: Emerging class - Toluene (6)
    # ==============================================================
    # Batch 6 class-6 records are reserved for supervised adaptation.
    # Batches 7-10 are the separate, untouched final emerging-class test.
    adaptation = dataset.loc[(dataset["batch"] == 6) &
                             (dataset[TARGET] == EMERGING_CLASS)].copy()
    emerging = dataset.loc[dataset["batch"] >= 7].copy()

    # ==============================================================
    # STEP 9: Verify correct scenario construction and no leakage
    # ==============================================================
    assert set(train[TARGET]) == {1, 2, 3, 4, 5}
    assert set(emerging[TARGET]) == set(GASES)
    assert not set(train.index) & set(validation.index)
    assert not set(train.index) & set(test.index)
    assert not set(validation.index) & set(test.index)
    assert not set(historical.index) & set(future.index)
    assert not set(historical.index) & set(emerging.index)
    assert not set(adaptation.index) & set(emerging.index)

    assert covariate[TARGET].equals(future.loc[covariate.index, TARGET])
    assert label_shift[TARGET].equals(future.loc[label_shift.index, TARGET])
    for frame, rate in [(concept_15, .15), (concept, .30), (concept_45, .45)]:
        assert frame[FEATURES].equals(future[FEATURES])
        assert frame.index.equals(future.index)
        assert (frame[TARGET] != future[TARGET]).sum() == round(rate * len(future))

    # ==============================================================
    # STEP 10: Save all datasets using the SAME historical-fitted scaler
    # ==============================================================
    datasets = {
        "historical_data": historical,
        "historical_train": train,
        "historical_validation": validation,
        "historical_test": test,
        "future_data": future,
        "covariate_shift": covariate,
        "label_shift": label_shift,
        "concept_drift": concept,
        "concept_drift_15": concept_15,
        "concept_drift_45": concept_45,
        "emerging_class": emerging,
        "emerging_adaptation": adaptation,
    }

    records = []
    provenance = []
    for name, frame in datasets.items():
        save_prepared(frame, name + ".csv", data_dir, preprocessor)
        changed_count = int((frame[TARGET] != raw.loc[frame.index, TARGET]).sum())
        records.append({"dataset": name, "records": len(frame), "features": 128,
                        "classes": frame[TARGET].nunique(),
                        "mean_feature_1_raw": frame["feature_1"].mean(),
                        "changed_labels": changed_count})
        provenance.append(pd.DataFrame({"dataset": name,
                                        "csv_row": np.arange(len(frame)),
                                        "raw_record_id": frame.index,
                                        "batch": frame["batch"].to_numpy(),
                                        "original_label": raw.loc[frame.index, TARGET].to_numpy(),
                                        "scenario_label": frame[TARGET].to_numpy()}))

    summary = pd.DataFrame(records)
    summary.to_csv(results_dir / "person1_dataset_summary.csv", index=False)
    pd.concat(provenance, ignore_index=True).to_csv(
        results_dir / "person1_record_manifest.csv", index=False)

        # Statistical Analysis

    comparisons = {
        "historical_train": train,
        "future_data": future,
        "covariate_shift": covariate,
        "label_shift": label_shift,
        "concept_drift": concept,
        "concept_drift_15": concept_15,
        "concept_drift_45": concept_45,
        "emerging_class": emerging
    }

    feature_means = pd.DataFrame({

        name: frame[FEATURES].mean()

        for name, frame in comparisons.items()

    }).T

    feature_means.index.name = "dataset"

    feature_means.to_csv(
        results_dir / "person1_feature_means.csv"
    )

    proportions = pd.DataFrame({

        name: frame[TARGET].value_counts(
            normalize=True
        ).reindex(GASES, fill_value=0)

        for name, frame in comparisons.items()

    }).rename(index=GASES)

    proportions.to_csv(
        results_dir / "person1_all_class_proportions.csv"
    )

        # KS Distribution Comparison

    ks_rows = []

    for ref_name, reference in [

        ("historical_train", train),
        ("future_data", future)

    ]:

        for name, frame in comparisons.items():

            if name == ref_name or name == "historical_train":
                continue

            for feature in FEATURES:

                distance = empirical_ks_distance(
                    reference[feature].dropna(),
                    frame[feature].dropna()
                )

                ks_rows.append({
                    "reference": ref_name,
                    "compared": name,
                    "feature": feature,
                    "ks_statistic": distance
                })

    ks_table = pd.DataFrame(ks_rows)

    ks_table.to_csv(
        results_dir / "person1_ks_distances.csv",
        index=False
    )

    print("\nKS Statistical Analysis:")

    print(
        ks_table.loc[
            ks_table["feature"] == "feature_1"
        ].to_string(index=False)
    )

        # Concept Drift: Similar Record Comparison

    neighbors = NearestNeighbors(n_neighbors=1)

    neighbors.fit(
        preprocessor.transform(train[FEATURES])
    )

    distances, positions = neighbors.kneighbors(
        preprocessor.transform(future[FEATURES])
    )

    matched = train.iloc[positions.ravel()]

    paired = pd.DataFrame({

        "future_record_id": future.index,

        "future_batch":
            future["batch"].to_numpy(),

        "nearest_historical_record_id":
            matched.index,

        "nearest_historical_label":
            matched[TARGET].to_numpy(),

        "scaled_feature_distance":
            distances.ravel(),

        "original_future_label":
            future[TARGET].to_numpy(),

        "drift_label_15":
            concept_15[TARGET].to_numpy(),

        "drift_label_30":
            concept[TARGET].to_numpy(),

        "drift_label_45":
            concept_45[TARGET].to_numpy()

    })

    paired.to_csv(
        results_dir / "person1_concept_drift_pairs.csv",
        index=False
    )

    make_plots(raw, train, future, covariate, label_shift, concept,
               emerging, results_dir)

    print("\nFINAL DATASETS")
    print(summary.to_string(index=False))
    print("\nAll verification checks passed.")
    print("CSV files:", data_dir.resolve())
    print("Plots and statistics:", results_dir.resolve())
    print("Use historical_train.csv for fitting and historical_validation.csv for tuning.")
    print("The scenario datasets share future records; evaluate each separately.")


if __name__ == "__main__":
    main()
