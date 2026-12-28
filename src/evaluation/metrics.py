"""Metrics for rare fraud. Accuracy is left out on purpose."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_curve


def cheapest_threshold(y, score, missed_cost):
    """Threshold with the lowest missed_cost * FN + FP. Flag when score >= threshold."""
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    fraud, legit = np.sum(y), len(y) - np.sum(y)
    cost = missed_cost * (1 - tpr) * fraud + fpr * legit
    return thresholds[np.argmin(cost)]


def recall_at_fpr(y, score, max_fpr):
    """Best recall while flagging at most `max_fpr` of legitimate rows."""
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return tpr[fpr <= max_fpr].max()


def evaluate(y, score, threshold, missed_cost):
    y, score = np.asarray(y), np.asarray(score)
    flagged = score >= threshold
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, flagged, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    return {
        "pr_auc": average_precision_score(y, score),
        "recall_at_fpr_0.1pct": recall_at_fpr(y, score, 0.001),
        "recall_at_fpr_0.5pct": recall_at_fpr(y, score, 0.005),
        "recall_at_fpr_1pct": recall_at_fpr(y, score, 0.01),
        "precision": precision,
        "recall": recall,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "mcc": matthews_corrcoef(y, flagged),
        "fp_per_100k": 100_000 * fp / len(y),
        "cost": missed_cost * fn + fp,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
