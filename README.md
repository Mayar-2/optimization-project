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
