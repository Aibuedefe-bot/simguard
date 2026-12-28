"""Test H1 to H5 with effect sizes, on training rows only.

Run: python -m src.evaluation.hypotheses
"""
from sklearn.metrics import roc_auc_score

from src.config import ROOT, TARGET
from src.data.load import load_raw
from src.data.split import split

# (hypothesis, column, direction expected in fraud)
CHECKS = [
    ("H1 recent SIM replacement", "Hours_Since_SIM_Replacement", -1),
    ("H2 frequent replacements", "SIM_Replacement_Count_12M", 1),
    ("H3 new device activity", "Device_IMEI_Change", 1),
    ("H3 new device activity", "Device_Change_Count_30D", 1),
    ("H3 new device activity", "New_Device_Login", 1),
    ("H4 OTP failures and bursts", "Failed_OTP_Attempts", 1),
    ("H4 OTP failures and bursts", "SMS_OTP_Count", 1),
    ("H4 OTP failures and bursts", "OTP_Request_Velocity", 1),
    ("H5 unusual transactions", "UPI_Transaction_Velocity", 1),
    ("H5 unusual transactions", "UPI_Amount_Last_24H", 1),
    ("H5 unusual transactions", "Beneficiary_Added_Last_24H", 1),
    ("H5 unusual transactions", "New_Beneficiary_Count", 1),
    ("H5 unusual transactions", "Large_Transaction_Flag", 1),
]
MEDIUM_EFFECT = 0.33  # common cut-off for a medium Cliff's delta


def cliffs_delta(y, values):
    """-1 to 1. How much more often a fraud row has the higher value than a legitimate row."""
    return 2 * roc_auc_score(y, values) - 1


if __name__ == "__main__":
    train, _, _ = split(load_raw())
    y = train[TARGET]
    lines = ["# Hypotheses H1 to H5", "",
             f"Training rows only: {len(train):,} rows, {y.mean():.2%} fraud. H6 is in `model_comparison.md`.",
             f"Supported means Cliff's delta is at least {MEDIUM_EFFECT} in the expected direction.", "",
             "| Hypothesis | Column | Median legit | Median fraud | Cliff's delta | Verdict |",
             "|---|---|---|---|---|---|"]
    for name, column, sign in CHECKS:
        delta = cliffs_delta(y, train[column])
        medians = train.groupby(TARGET)[column].median()
        verdict = "supported" if delta * sign >= MEDIUM_EFFECT else "not supported"
        lines.append(f"| {name} | `{column}` | {medians[0]:,.0f} | {medians[1]:,.0f} | {delta:+.3f} | {verdict} |")
    lines += ["", "The data is synthetic, so a supported hypothesis only shows how the generator was written."]
    text = "\n".join(lines) + "\n"
    (ROOT / "reports/hypotheses.md").write_text(text, encoding="utf-8")
    print(text)
