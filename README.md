# Optimization and XAI for Classification under Distribution Shifts

## Project Overview

This project investigates optimization algorithms and Explainable Artificial Intelligence (XAI) techniques for gas sensor classification under different distribution shifts.

The project uses the Gas Sensor Array Drift Dataset and covers data preparation, feature selection, classifier optimization, model evaluation, SHAP-based explanations, XAI-based retraining, and emerging-class adaptation.

The main objectives are to:
- Prepare the dataset and simulate different distribution-shift scenarios.
- Apply optimization algorithms for feature selection and hyperparameter tuning.
- Compare classification models and optimization methods.
- Use SHAP to generate feature-attribution representations.
- Retrain classifiers using SHAP-based features.
- Evaluate model performance across historical and shifted datasets.

## Dataset

The raw dataset files (`batch1.dat` through `batch10.dat`) are included in the `Dataset/` directory. No separate download is required.

The dataset contains 128 sensor features and six gas classes. Class 6 is treated as an emerging class during the later adaptation stage.

## Requirements and Setup

Run the following commands from the project root using Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## How to Run the Project

Run the scripts in the following order to reproduce the project workflow.

### Part 1: Dataset Preparation

Prepare the raw dataset, historical splits, and distribution-shift scenarios:

```powershell
.venv\Scripts\python.exe code/person1_dataset_preparation.py
```

### Part 2: Optimization-Based Feature Selection

Run the feature-selection algorithms (GA, SA, and BPSO):

```powershell
.venv\Scripts\python.exe code/person2_feature_selection.py --budget 200 --runs 3
```

This step generates the selected feature datasets under `data/selected/` and experiment outputs under `results/person2/`.

For a quick smoke test, use `--budget 20 --runs 1`. Smoke-test results should not be used as the final experimental results.

### Part 3: Classification and Optimization

Run the classifier comparison and optimization experiments:

```powershell
.venv\Scripts\python.exe optimization/model_comparison.py
.venv\Scripts\python.exe optimization/ga_hyperparameter_optimization.py
.venv\Scripts\python.exe optimization/gradient_methods_comparison.py
.venv\Scripts\python.exe optimization/gradient_methods_tuning.py
.venv\Scripts\python.exe optimization/metaheuristics_comparison.py
.venv\Scripts\python.exe optimization/evaluate_optimized_model.py
```

The experiments compare classification models, gradient-based optimization methods, and metaheuristic algorithms.

### Part 4: Explainable AI

Generate SHAP-based feature explanations and feature-importance outputs:

```powershell
.venv\Scripts\python.exe explainable_ai/shap_analysis.py
.venv\Scripts\python.exe explainable_ai/feature_importance.py
```

### Part 5: XAI-Based Retraining and Emerging-Class Adaptation

Run the XAI retraining and adaptation implementation:

```powershell
.venv\Scripts\python.exe "part5_xai_retraining (1).py"
```

This script generates SHAP-based datasets, trains and optimizes XAI classifiers, and evaluates emerging-class adaptation. Models and experiment outputs are saved in the `models/` and `results/` directories.

### Part 6: Final Model Comparison

Run the final comparison across the different evaluation scenarios:

```powershell
.venv\Scripts\python.exe final_comparison/final_comparison.py
```

The final comparison evaluates the Original, Optimized, XAI Retrained, and XAI Optimized models.

## Results and Outputs

Precomputed experiment results, evaluation metrics, and visualization plots are included in the `results/` directory.

Important output directories include:

- `results/person2/` — feature-selection results and convergence outputs.
- `results/person3/` — classifier comparison and optimization results.
- `results/part5/` and `results/` — XAI retraining, adaptation, and evaluation outputs.
- `results/final_comparison/` — final model comparisons, per-class metrics, computational costs, hyperparameters, and plots.

Trained models are stored in `models/`, while SHAP-based datasets are available in `xai_datasets/` and `explainable_ai/xai_datasets/`.

## Key Findings

- Feature selection reduced the original feature space from 128 to 47 features.
- The XAI Optimized model achieved the highest Macro F1-score among the four evaluated model configurations across the six distribution-shift scenarios.
- Emerging-class adaptation enabled the updated classifier to recognize Class 6, achieving a recall of 68.53% on the emerging-class evaluation.
- SHAP-based representations provided useful feature-attribution information, while introducing additional computational overhead.
- The observed performance improvements should not be attributed to SHAP alone, since hyperparameter differences, particularly the regularization parameter C, also affect model performance.

## Experimental Limitations

The distribution-shift scenarios are constructed from later dataset batches and may share records; they should not be considered independent datasets.

Concept drift is simulated by modifying labels while keeping the feature rows unchanged. It therefore represents a controlled experiment rather than an observed change in gas-sensor behavior.

The original classifier was trained without Class 6. Recognizing the emerging class requires labeled examples and an adaptation step.

## Reproducibility Note

The saved model files were created using different Scikit-learn versions. Loading serialized models across different library versions may cause compatibility warnings or unexpected behavior. For reproducibility, use consistent library versions when retraining and evaluating the models.

## Project Report

The final project report is available in:

- `Final_Optimization_Project_Report.docx`
- `Final_Optimization_Project_Report.pdf`

The script uses repository-relative paths and saves the XAI models, experiment configuration, and evaluation results in the models/ and results/ directories.

The final comparison script evaluates the saved models directly:

    python final_comparison/final_comparison.py
