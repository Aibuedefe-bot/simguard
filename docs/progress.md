# Progress

Phases 1 to 9 were built on 28 Dec 2026. Phase 10 (deployment) is skipped for now.
Decisions and reasons are in `decisions.md`.

## Run it (PowerShell, from the project folder)

    .\.venv-simswap\Scripts\Activate.ps1
    python -m src.models.train
    python -m src.evaluation.final_test
    python -m streamlit run dashboard/app.py

Other commands: `python -m pytest`, `python -m uvicorn api.main:app`, `python -m src.models.check_registry`, `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Learn it

`notebooks/04_model_tutorial.ipynb` walks through training, evaluation and SHAP in short steps, using the same `src/` code. It only reads the saved test results.

## Phase check

| Phase | Status |
|---|---|
| 1 Problem, 2 Audit | Done |
| 3 Data | Done without SQL: one command loads and validates the CSV |
| 4 EDA, 4b Cleaning check | Done. There was no cleaned file, so only the raw file was checked |
| 5 Features, 6 Models | Done |
| 7 MLflow | Retraining gives identical scores. **Still open:** the runs were made before the first commit, so train again to record one |
| 8 Evaluation, 9 API and dashboard | Done |

`notebooks/03_features.ipynb` still imputes on all rows. The project code does not use it: imputation now happens in `src/features/build.py`, on training rows only.

## What was built

### 1. Project folders and git

- Files: `.gitignore`, `data/raw/`, `notebooks/`
- Key point: `/data/` starts with a slash so that only the top folder is ignored. Without it, git also skipped `src/data/`.
- Interview question: Why keep the dataset out of git? *Git stores every version forever. We share the link and log the file's hash instead.*

### 2. Loading and validation

- Files: `src/data/load.py`
- Key point: `validate` collects every problem before raising, so one run shows them all.
- Interview question: What if bad rows arrive? *The load fails with a clear message. Silently dropping rows could delete fraud.*

### 3. Split

- Files: `src/data/split.py`
- Key point: `stratify` keeps fraud at 1% in all three parts.
- Interview question: Why not split by time? *There are no dates and each customer appears once, so a stratified split is the best available.*

### 4. Hypotheses

- Files: `src/evaluation/hypotheses.py`
- Key point: Cliff's delta measures how often fraud rows rank higher than legitimate ones.
- Interview question: Why effect sizes and not p-values? *With 300,000 rows almost everything is significant. Effect size shows whether it matters.*

### 5. Features

- Files: `src/features/build.py`
- Key point: One `ColumnTransformer` is fitted on training rows and reused by the API.
- Interview question: How do you avoid training and serving differences? *Both use the same saved pipeline, and a test checks that they give the same score.*

### 6. Metrics and baselines

- Files: `src/evaluation/metrics.py`, `src/models/rules.py`
- Key point: `cheapest_threshold` minimises 50 x missed fraud + false alarms.
- Interview question: Why not accuracy? *Saying "legitimate" every time scores 99% and catches nothing.*

### 7. Models and MLflow

- Files: `src/models/train.py`
- Key point: Every run logs its settings, metrics, data hash and git commit.
- Interview question: Why deploy logistic regression over XGBoost? *It tied on validation, and it is simpler, faster and easier to explain.*

### 8. Experiments

- Files: `src/models/experiments.py`
- Key point: SMOTENC sits inside the pipeline, so only training rows are resampled.
- Interview question: How did you check for leakage? *I shuffled the labels. The score fell to 0.01, the fraud rate.*

### 9. Calibration and thresholds

- Files: `src/evaluation/thresholds.py`
- Key point: Half of validation fits the calibration and the other half checks it.
- Interview question: Where does 0.0196 come from? *Flag when 50p > 1 - p, which gives p > 1/51.*

### 10. SHAP and scoring

- Files: `src/models/predict.py`
- Key point: Reasons come from positive SHAP values, never a fixed list.
- Interview question: What did explainability find? *The model treated customer segments differently for no reason. PR-AUC of 1.000 hid it, so I dropped the column.*

### 11. Final test

- Files: `src/evaluation/final_test.py`
- Key point: It runs after every choice is fixed.
- Interview question: Is a perfect score good news? *No. It says the synthetic data is easy, so I also report a harder SIM and device only model.*

### 12. API

- Files: `api/`
- Key point: Unknown fields are refused, so a phone number cannot be sent by accident.
- Interview question: How do you handle bad input? *Pydantic checks types and ranges and returns 422 before the model runs.*

### 13. Dashboard

- Files: `dashboard/app.py`
- Key point: Two pages use the trained model live, one for a single customer and one for a whole CSV. The Overview figures come from `reports/dashboard.json`, written by the final test.
- Interview question: Why show a synthetic-data warning? *Without it, near-perfect scores would mislead whoever looks at it.*

## Next

1. Train again so MLflow records the commit, then commit the new `models/full.joblib`.
2. Put the app online: push to GitHub, then deploy `dashboard/app.py` on Streamlit Community Cloud with Python 3.11.
3. Phase 10 when wanted: Docker, README, diagram and demo.
