# Gas Sensor Drift — Persons 1 and 2

Raw data are not included in the supplied materials. Download the Gas Sensor Array Drift Dataset from https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset and extract batch1.dat through batch10.dat into Dataset/.

From the project root in VS Code (Windows PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe code/person1_dataset_preparation.py
.venv\Scripts\python.exe code/person2_feature_selection.py --budget 200 --runs 3
```

Quick smoke run: use `--budget 20 --runs 1` instead (not final results). Default experiment uses 200 classifier fits per algorithm per seed, 3 seeds, plus one all-feature baseline. Runtime depends on hardware. All algorithms maximize macro-F1 minus 0.01 times selected fraction using the same fixed logistic regression and historical validation. GA retains elite without refitting; SA cools geometrically; BPSO uses sigmoid transfer. Winner is highest mean fitness, then best run of that algorithm. No final test scores are calculated. Report validation reuse as a limitation; Person 3 should evaluate untouched test only after tuning is complete.

Outputs: results/person2/{runs.csv,masks.csv,comparison.csv,convergence.csv,convergence.png,selected_features.json}; data/selected/ contains selected columns and labels for each available split. Person 1 script is retained unchanged. Its scenario subsets overlap and are not independent; label resampling and covariate filtering do not prove pure shifts. Concept drift is simulated, not observed gas relabeling. Verify adaptation has records and all validation classes are represented. Review raw dataset license and attribution before committing data; do not commit private credentials. No real results are bundled.

## Part 6: Final Model Comparison

The final evaluation compares four Logistic Regression configurations:

- Original: 47 selected sensor features before hyperparameter optimization.
- Optimized: 47 selected features with GA-optimized hyperparameters.
- XAI Retrained: 235 SHAP-based features.
- XAI Optimized: 235 SHAP-based features with GA optimization.

### Evaluation Scenarios

- Historical Test
- Covariate Shift
- Label Shift
- Concept Drift (15%, 30%, and 45%)
- Emerging Class

### Run the Final Evaluation

From the project root:

    python final_comparison/final_comparison.py

### Final Results

All final evaluation outputs are available in:

    results/final_comparison/

The directory contains:

- model_comparison.csv
- per_class_metrics.csv
- hyperparameters.csv
- computational_cost.csv
- dataset_verification.csv
- emerging_adaptation_comparison.csv
- execution_metadata.json
- accuracy_comparison.png
- macro_f1_comparison.png
- inference_cost.png
- results_and_discussion.md

### Key Findings

The XAI Optimized model achieved the highest Macro F1-score across all six distribution-shift scenarios.

GA feature selection reduced the original feature space from 128 to 47 features.

Emerging-class adaptation increased Class 6 recall from 0% to 68.53%.

SHAP-based representations improved robustness under distribution shifts but introduced additional computational overhead.

### Part 5: XAI-Based Retraining

The XAI retraining and emerging-class adaptation implementation is available in:

    part5_xai_retraining (1).py

Run the script from the project root:

    python "part5_xai_retraining (1).py"

The script uses repository-relative paths and saves the XAI models, experiment configuration, and evaluation results in the models/ and results/ directories.

The final comparison script evaluates the saved models directly:

    python final_comparison/final_comparison.py
