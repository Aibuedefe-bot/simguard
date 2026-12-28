"""Score the test set once, after every choice is made.

Run: python -m src.evaluation.final_test
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import CONFIG, ROOT, SEED, TARGET
from src.data.load import load_raw
from src.data.split import split
from src.evaluation.dashboard_data import summarise, warning_signs
from src.evaluation.metrics import evaluate
from src.models.predict import assess, load_bundle
from src.models.rules import RULE_THRESHOLD, rule_score
from src.models.train import COST, as_table

BOOTSTRAPS = 200


def interval(y, p):
    """95% bootstrap interval for PR-AUC."""
    rng = np.random.default_rng(SEED)
    picks = (rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS))
    return np.percentile([average_precision_score(y[i], p[i]) for i in picks], [2.5, 97.5])


def false_positive_rates(test, flagged, column):
    legit = test[TARGET] == 0
    return pd.Series(flagged, index=test.index)[legit].groupby(test.loc[legit, column]).mean()


def milliseconds_per_event(test, bundle):
    """Average time to score and explain one event."""
    events = test[bundle["columns"]].head(100).to_dict("records")
    start = time.perf_counter()
    for e in events:
        assess(e, bundle)
    return (time.perf_counter() - start) * 1000 / len(events)


def precision_at(rate, m):
    fpr = m["fp"] / (m["fp"] + m["tn"])
    return m["recall"] * rate / (m["recall"] * rate + fpr * (1 - rate))


def main():
    _, _, test = split(load_raw())
    y = test[TARGET].to_numpy()
    results = {"constant (flag no one)": evaluate(y, np.zeros(len(y)), 0.5, COST),
               "hand-written rule": evaluate(y, rule_score(test), RULE_THRESHOLD, COST)}
    notes = []
    dashboard = {"rows": len(y), "fraud": int(y.sum()), "warning_signs": warning_signs(test), "models": {}}
    for name in ("full", "limited"):
        bundle = load_bundle(name)
        p = bundle["model"].predict_proba(test[bundle["columns"]])[:, 1]
        threshold = bundle["medium_threshold"]
        label = f"{CONFIG['final_model']}, {name}"
        m = results[label] = evaluate(y, p, threshold, COST)
        low, high = interval(y, p)
        segments = false_positive_rates(test, p >= threshold, "Customer_Segment")
        regions = false_positive_rates(test, p >= threshold, "Telecom_Circle")
        notes += [f"## {label} ({bundle['version']})", "",
                  f"- PR-AUC 95% interval: {low:.4f} to {high:.4f}.",
                  f"- Confusion matrix: {m['tp']} fraud caught, {m['fn']} missed, {m['fp']} false alarms, {m['tn']:,} correctly allowed.",
                  f"- If fraud were 0.1% instead of 1%, precision would be about {precision_at(0.001, m):.1%} (now {m['precision']:.1%}).",
                  "- False positive rate by segment: " + ", ".join(f"{k} {v:.2%}" for k, v in segments.items()) + ".",
                  f"- False positive rate by region: {regions.min():.2%} to {regions.max():.2%}.", ""]
        speed = milliseconds_per_event(test, bundle)
        notes[-1:] = [f"- Time to score and explain one event: {speed:.1f} ms on this computer.", ""]
        dashboard["models"][name] = summarise(test, bundle, p, m)

    (ROOT / "reports/dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    (ROOT / "reports/test_metrics.json").write_text(json.dumps(
        {"rows": len(y), "fraud_rate": float(y.mean()), "threshold": threshold, "results": results}, indent=2), encoding="utf-8")
    text = "\n".join(["# Final evaluation", "",
                      "**The data is synthetic. These results show that the pipeline works, not that it catches real fraud.**", "",
                      f"Test set: {len(y):,} rows, {y.mean():.2%} fraud. Models flag at {threshold:.4f}, set before this test.", "",
                      as_table(results), ""] + notes)
    (ROOT / "reports/test_results.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
