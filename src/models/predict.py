"""Score one event. The API and the dashboard both use this, so they cannot disagree."""
from functools import lru_cache

import joblib
import pandas as pd

from src.config import path
from src.data.load import MAY_BE_MISSING

# A positive SHAP value on the column adds this reason. Values below the minimum are noise.
REASONS = {
    "Hours_Since_SIM_Replacement": "RECENT_SIM_REPLACEMENT",
    "SIM_Replacement_Count_12M": "FREQUENT_SIM_REPLACEMENTS",
    "Device_IMEI_Change": "IMEI_CHANGED",
    "Device_Change_Count_30D": "DEVICE_CHANGES",
    "New_Device_Login": "NEW_DEVICE_LOGIN",
    "SMS_OTP_Count": "MANY_OTPS_SENT",
    "Failed_OTP_Attempts": "FAILED_OTPS",
    "OTP_Request_Velocity": "FAST_OTP_REQUESTS",
    "UPI_Transaction_Velocity": "FAST_TRANSACTIONS",
    "UPI_Amount_Last_24H": "HIGH_TRANSACTION_AMOUNT",
    "Beneficiary_Added_Last_24H": "BENEFICIARY_JUST_ADDED",
    "New_Beneficiary_Count": "NEW_BENEFICIARIES",
    "Large_Transaction_Flag": "LARGE_TRANSACTION",
}
MIN_CONTRIBUTION = 0.5  # in log-odds
ACTIONS = {
    "LOW": ("ALLOW", "Allow the action."),
    "MEDIUM": ("STEP_UP", "Ask for extra verification that does not use SMS to this number."),
    "HIGH": ("REVIEW", "Hold the sensitive action, send it to a human reviewer and offer a recovery route."),
}


@lru_cache
def load_bundle(feature_set="full"):
    return joblib.load(path("models") / f"{feature_set}.joblib")


def risk_level(probability, bundle):
    if probability >= bundle["high_threshold"]:
        return "HIGH"
    return "MEDIUM" if probability >= bundle["medium_threshold"] else "LOW"


def contributions(rows, bundle):
    """SHAP value of every prepared feature, in log-odds, before calibration."""
    prepared = bundle["pipeline"].named_steps["prepare"].transform(rows[bundle["columns"]])
    return pd.DataFrame(bundle["explainer"].shap_values(prepared), columns=prepared.columns, index=rows.index)


def assess_many(customers, bundle):
    """Score a whole table. Raises ValueError if a needed column is absent or holds bad values."""
    absent = [c for c in bundle["columns"] if c not in customers]
    if absent:
        raise ValueError(f"Missing columns: {', '.join(absent)}")
    rows = customers[bundle["columns"]].apply(pd.to_numeric, errors="coerce")
    unreadable = rows.isna() & customers[bundle["columns"]].notna()
    blank = rows.drop(columns=MAY_BE_MISSING, errors="ignore").isna()
    bad = [c for c in rows if unreadable[c].any() or (rows[c] < 0).any() or (c in blank and blank[c].any())]
    if bad:
        raise ValueError(f"Blank, negative or non-number values in: {', '.join(bad)}")
    chance = bundle["model"].predict_proba(rows)[:, 1]
    return pd.DataFrame({"chance": chance, "risk": [risk_level(p, bundle) for p in chance]}, index=customers.index)


def assess(event, bundle):
    """`event` maps column names to values. A missing recharge value may be None."""
    row = pd.DataFrame([event])[bundle["columns"]].astype(float)
    probability = float(bundle["model"].predict_proba(row)[0, 1])
    level = risk_level(probability, bundle)
    decision, advice = ACTIONS[level]
    shap_values = contributions(row, bundle).iloc[0].sort_values(ascending=False)
    top = [c for c in shap_values.index if c in REASONS and shap_values[c] >= MIN_CONTRIBUTION][:4]
    return {
        "fraud_probability": round(probability, 4),
        "risk_level": level,
        "decision": decision,
        "advice": advice,
        "risk_indicators": [{"code": REASONS[c], "contribution": round(float(shap_values[c]), 2)} for c in top],
        "model_version": bundle["version"],
    }
