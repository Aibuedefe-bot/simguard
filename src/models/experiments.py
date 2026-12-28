"""Checks on validation data: ablation (H6), label shuffle and imbalance handling.

Run: python -m src.models.experiments
"""
import numpy as np
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from src.config import CONFIG, ROOT, SEED, TARGET
from src.data.load import load_raw
from src.data.split import split
from src.evaluation.metrics import recall_at_fpr
from src.features.build import ACCOUNT, DEVICE, FEATURE_SETS, OTP, SIM
from src.models.train import make_model

FULL = FEATURE_SETS["full"]
LIMITED = FEATURE_SETS["limited"]


def scores(model, columns, train, val, target=TARGET):
    p = model.fit(train[columns], train[target]).predict_proba(val[columns])[:, 1]
    return average_precision_score(val[target], p), recall_at_fpr(val[target], p, 0.001)


def table(title, rows):
    return [f"## {title}", "", "| Run | PR-AUC | Recall at 0.1% FPR |", "|---|---|---|"] + [
        f"| {name} | {pr:.4f} | {rec:.4f} |" for name, (pr, rec) in rows.items()] + [""]


def main():
    df = load_raw()
    df["shuffled"] = np.random.default_rng(SEED).permutation(df[TARGET])
    train, val, _ = split(df)
    final = CONFIG["final_model"]

    ablation = {
        "SIM only": SIM,
        "SIM and device": SIM + DEVICE,
        "SIM, device and OTP": SIM + DEVICE + OTP,
        "All features": FULL,
        "All, without Hours_Since_SIM_Replacement": [c for c in FULL if c != SIM[0]],
        "All, without SIM_Replacement_Count_12M": [c for c in FULL if c != SIM[1]],
        "All, without the account columns": [c for c in FULL if c not in ACCOUNT],
    }
    ablation = {name: scores(make_model(final, c), c, train, val) for name, c in ablation.items()}

    shuffled = {f"{m}, shuffled labels": scores(make_model(m, FULL), FULL, train, val, "shuffled") for m in (final, "xgboost")}

    settings = dict(CONFIG["models"]["xgboost"], random_state=SEED, n_jobs=-1)
    ratio = (train[TARGET] == 0).sum() / train[TARGET].sum()
    flags = ["Device_IMEI_Change", "New_Device_Login"]
    imbalance = {
        "No change": XGBClassifier(**settings),
        "Class weights": XGBClassifier(**settings, scale_pos_weight=ratio),
        # Inside the pipeline, so only training rows are ever resampled.
        "SMOTENC to 1:10": SamplingPipeline([
            ("smote", SMOTENC(categorical_features=flags, sampling_strategy=0.1, random_state=SEED)),
            ("classifier", XGBClassifier(**settings))]),
    }
    imbalance = {name: scores(m, LIMITED, train, val) for name, m in imbalance.items()}

    text = "\n".join(
        ["# Experiments", "", f"Validation data: {len(val):,} rows, {val[TARGET].mean():.2%} fraud. Synthetic data.", ""]
        + table(f"H6 ablation ({final})", ablation)
        + table("Label shuffle: should fall to about 0.01", shuffled)
        + table("Imbalance handling (XGBoost, SIM and device columns only)", imbalance))
    (ROOT / "reports/experiments.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
