"""Compare all models on validation data, log them to MLflow, then save the final ones.

Run: python -m src.models.train
"""
import hashlib
import subprocess

import joblib
import mlflow
import numpy as np
import shap
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import CONFIG, ROOT, SEED, TARGET, path
from src.data.load import load_raw
from src.data.split import split
from src.evaluation.metrics import cheapest_threshold, evaluate
from src.features.build import FEATURE_SETS, make_preprocessor
from src.models.rules import RULE_THRESHOLD, rule_score

CLASSIFIERS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,
    "lightgbm": LGBMClassifier,
}
COST = CONFIG["missed_fraud_cost"]
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
SHOWN = ["pr_auc", "recall_at_fpr_0.1pct", "recall_at_fpr_1pct", "precision", "recall", "f1", "mcc", "fp_per_100k", "cost"]


def make_model(name, columns):
    settings = dict(CONFIG["models"][name], random_state=SEED)
    if name != "logistic_regression":
        settings["n_jobs"] = -1
    if name == "lightgbm":
        settings["verbose"] = -1
    return Pipeline([
        ("prepare", make_preprocessor(columns, scale=name == "logistic_regression")),
        ("classifier", CLASSIFIERS[name](**settings)),
    ])


def split_validation(val):
    """Half to fit the calibration, half to check thresholds."""
    return train_test_split(val, test_size=0.5, stratify=val[TARGET], random_state=SEED)


def build_bundle(feature_set, train, val, version="untracked"):
    """Fit and calibrate the final model, with everything needed to score one event."""
    columns = FEATURE_SETS[feature_set]
    pipeline = make_model(CONFIG["final_model"], columns).fit(train[columns], train[TARGET])
    calibration, _ = split_validation(val)
    model = CalibratedClassifierCV(FrozenEstimator(pipeline), method="sigmoid")
    model.fit(calibration[columns], calibration[TARGET])
    sample = train[columns].sample(min(1000, len(train)), random_state=SEED)
    background = pipeline.named_steps["prepare"].transform(sample)
    return {
        "model": model,
        "pipeline": pipeline,
        "explainer": shap.LinearExplainer(pipeline.named_steps["classifier"], background),
        "columns": columns,
        # Expected cost is lowest when we flag at p > 1 / (1 + cost ratio).
        "medium_threshold": 1 / (1 + COST),
        "high_threshold": CONFIG["high_risk_probability"],
        "version": version,
    }


def git_commit():
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "no commit yet"


def log_model(model, inputs, **options):
    """Log the fitted pipeline with its column types. No customer rows are stored."""
    return mlflow.sklearn.log_model(model, name="model", signature=infer_signature(inputs.head(100)),
                                    pip_requirements=str(ROOT / "requirements.txt"), **options)


def compare(feature_set, train, val, tags):
    """Score the baselines and every model on validation, one MLflow run each."""
    columns, y = FEATURE_SETS[feature_set], val[TARGET]
    results = {
        "constant (flag no one)": evaluate(y, np.zeros(len(y)), 0.5, COST),
        "hand-written rule": evaluate(y, rule_score(val[columns]), RULE_THRESHOLD, COST),
    }
    for name in CLASSIFIERS:
        with mlflow.start_run(run_name=f"{feature_set}-{name}"):
            model = make_model(name, columns).fit(train[columns], train[TARGET])
            score = model.predict_proba(val[columns])[:, 1]
            threshold = cheapest_threshold(y, score, COST)
            results[name] = evaluate(y, score, threshold, COST)
            mlflow.set_tags(tags)
            mlflow.log_params({**CONFIG["models"][name], "seed": SEED, "features": ",".join(columns),
                               "fraud_rate": train[TARGET].mean(), "threshold": threshold})
            mlflow.log_metrics(results[name])
            mlflow.log_artifact(ROOT / "configs/config.yaml")
            log_model(model, train[columns])
        print(feature_set, name, f"PR-AUC {results[name]['pr_auc']:.4f}", flush=True)
    return results


def as_table(results):
    lines = ["| Model | " + " | ".join(SHOWN) + " |", "|---|" + "---|" * len(SHOWN)]
    for name, m in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{m[k]:,.0f}" if k in ("fp_per_100k", "cost") else f"{m[k]:.4f}" for k in SHOWN) + " |")
    return "\n".join(lines)


def main():
    train, val, _ = split(load_raw())
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("simguard")
    tags = {"git_commit": git_commit(), "data_sha256": hashlib.sha256(path("raw_csv").read_bytes()).hexdigest()}

    text = ["# Model comparison", "",
            f"Validation data: {len(val):,} rows, {val[TARGET].mean():.2%} fraud (a random model scores PR-AUC 0.01).",
            f"Each model uses its own cheapest threshold on this same data, at {COST} false alarms per missed fraud,",
            "so precision, recall and cost are slightly optimistic. The settings are not tuned. The data is synthetic.", ""]
    path("models").mkdir(exist_ok=True)
    for feature_set in FEATURE_SETS:
        text += [f"## Features: {feature_set}", "", as_table(compare(feature_set, train, val, tags)), ""]
        bundle = build_bundle(feature_set, train, val)
        with mlflow.start_run(run_name=f"final-{feature_set}"):
            mlflow.set_tags(tags)
            mlflow.log_params({"model": CONFIG["final_model"], "features": ",".join(bundle["columns"]), "seed": SEED,
                               "medium_threshold": bundle["medium_threshold"], "high_threshold": bundle["high_threshold"]})
            mlflow.log_artifact(ROOT / "configs/config.yaml")
            info = log_model(bundle["model"], train[bundle["columns"]], registered_model_name=f"simguard-{feature_set}")
        bundle["version"] = f"simguard-{feature_set}-v{info.registered_model_version}"
        joblib.dump(bundle, path("models") / f"{feature_set}.joblib")
        print("saved", bundle["version"], flush=True)
    (ROOT / "reports/model_comparison.md").write_text("\n".join(text), encoding="utf-8")


if __name__ == "__main__":
    main()
