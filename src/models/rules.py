"""Hand-written baseline: a recent swap plus other warning signs."""
from src.config import CONFIG


def rule_score(df):
    """0 without a recent swap, otherwise 1 plus the number of other signs (columns that are present)."""
    r = CONFIG["rules"]
    recent = df["Hours_Since_SIM_Replacement"] <= r["recent_swap_hours"]
    signs = df["New_Device_Login"].astype(int)
    if "Failed_OTP_Attempts" in df:
        signs = signs + (df["Failed_OTP_Attempts"] >= r["failed_otps"]) + (df["Beneficiary_Added_Last_24H"] > 0)
    return recent * (1 + signs)


RULE_THRESHOLD = 2  # recent swap plus at least one other sign
