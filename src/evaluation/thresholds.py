"""Check calibration, thresholds and missed fraud on the validation half not used for calibration.

Run: python -m src.evaluation.thresholds
"""
import numpy as np
from sklearn.metrics import brier_score_loss

from src.config import CONFIG, ROOT, TARGET
from src.data.load import load_raw
from src.data.split import split
from src.evaluation.metrics import cheapest_threshold, evaluate
from src.features.build import FEATURE_SETS
from src.models.predict import contributions, load_bundle
from src.models.train import split_validation


def report(name, check):
    bundle = load_bundle(name)
    rows, y = check[bundle["columns"]], check[TARGET].to_numpy()
    raw = bundle["pipeline"].predict_proba(rows)[:, 1]
    p = bundle["model"].predict_proba(rows)[:, 1]
    lines = [f"## Features: {name}", "",
             f"Mean predicted probability: {raw.mean():.4f} before calibration, {p.mean():.4f} after. Actual fraud rate: {y.mean():.4f}.",
             f"Brier score (lower is better): {brier_score_loss(y, raw):.5f} before, {brier_score_loss(y, p):.5f} after.", "",
             "| Missed fraud : false alarm | Threshold 1/(1+ratio) | Missed | False alarms | Cost | Lowest cost possible here |",
             "|---|---|---|---|---|---|"]
    for ratio in CONFIG["cost_sensitivity"]:
        chosen = evaluate(y, p, 1 / (1 + ratio), ratio)
        best = evaluate(y, p, cheapest_threshold(y, p, ratio), ratio)
        lines.append(f"| {ratio} : 1 | {1 / (1 + ratio):.4f} | {chosen['fn']} | {chosen['fp']} | {chosen['cost']} | {best['cost']} |")

    levels = np.select([p >= bundle["high_threshold"], p >= bundle["medium_threshold"]], ["HIGH", "MEDIUM"], "LOW")
    lines += ["", "| Band | Rows | Fraud | Fraud rate |", "|---|---|---|---|"]
    for level in ("LOW", "MEDIUM", "HIGH"):
        m = levels == level
        lines.append(f"| {level} | {m.sum():,} | {y[m].sum()} | {y[m].mean() if m.any() else 0:.2%} |")

    importance = contributions(rows, bundle).abs().mean().sort_values(ascending=False).head(8)
    lines += ["", "Global importance, mean absolute SHAP value in log-odds: "
              + ", ".join(f"`{c}` {v:.2f}" for c, v in importance.items()) + "."]

    missed = rows[(y == 1) & (levels != "HIGH")].assign(probability=p[(y == 1) & (levels != "HIGH")])
    lines += ["", f"### Fraud not placed in the HIGH band ({len(missed)}), lowest score first", "", "```",
              missed.sort_values("probability").head(15).round(3).T.to_string(), "```", ""]
    return lines


if __name__ == "__main__":
    _, val, _ = split(load_raw())
    _, check = split_validation(val)
    text = ["# Calibration, thresholds and missed fraud", "",
            f"{len(check):,} validation rows that calibration did not see, {check[TARGET].mean():.2%} fraud. Synthetic data.", ""]
    for name in FEATURE_SETS:
        text += report(name, check)
    (ROOT / "reports/thresholds.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))
