"""Summaries of the scored test set for the dashboard. Called by final_test, so nothing is made up."""
import numpy as np

from src.config import CONFIG, TARGET


def warning_signs(test):
    """Share of fraud and of genuine rows that show each sign."""
    r = CONFIG["rules"]
    signs = {
        f"SIM replaced in the last {r['recent_swap_hours']} hours": test["Hours_Since_SIM_Replacement"] <= r["recent_swap_hours"],
        f"{r['failed_otps']} or more wrong one-time codes": test["Failed_OTP_Attempts"] >= r["failed_otps"],
        "New payee added today": test["Beneficiary_Added_Last_24H"] > 0,
        "Login from a new device": test["New_Device_Login"] == 1,
    }
    fraud = test[TARGET] == 1
    rows = [{"sign": name, "fraud": float(m[fraud].mean()), "genuine": float(m[~fraud].mean())} for name, m in signs.items()]
    return sorted(rows, key=lambda row: -row["fraud"])


def summarise(test, bundle, probability, metrics):
    y = test[TARGET].to_numpy()
    log_odds = bundle["pipeline"].decision_function(test[bundle["columns"]])
    edges = np.linspace(log_odds.min(), log_odds.max(), 41)
    share = {name: (np.histogram(log_odds[y == label], edges)[0] / (y == label).sum()).tolist()
             for label, name in ((0, "genuine"), (1, "fraud"))}

    high = probability >= bundle["high_threshold"]
    return {
        "metrics": metrics,
        "held": int(high.sum()),
        "extra_check": int(((probability >= bundle["medium_threshold"]) & ~high).sum()),
        "distribution": {"middle": ((edges[:-1] + edges[1:]) / 2).tolist(), **share},
    }
