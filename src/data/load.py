"""Load the raw CSV and fail loudly if it is not what we expect.

Run: python -m src.data.load
"""
import pandas as pd

from src.config import CONFIG, TARGET, path

FLAGS = ["KYC_Updated_Recently", "Device_IMEI_Change", "New_Device_Login",
         "Large_Transaction_Flag", "Roaming_Flag"]
COUNTS = ["SIM_Replacement_Count_12M", "Device_Change_Count_30D", "SMS_OTP_Count",
          "Failed_OTP_Attempts", "OTP_Request_Velocity", "Recharge_Frequency_30D",
          "UPI_Transaction_Velocity", "Beneficiary_Added_Last_24H", "New_Beneficiary_Count"]
AMOUNTS = ["Account_Age_Days", "Hours_Since_SIM_Replacement", "UPI_Amount_Last_24H",
           "Last_Recharge_Value", "Average_Recharge_Value_90D"]
MAY_BE_MISSING = ["Last_Recharge_Value", "Average_Recharge_Value_90D"]


def validate(df):
    """Raise ValueError listing every problem found."""
    needed = ["Customer_ID", "Telecom_Circle", "Customer_Segment", TARGET] + FLAGS + COUNTS + AMOUNTS
    absent = [c for c in needed if c not in df]
    if absent:
        raise ValueError(f"Missing columns: {absent}")

    problems = []
    if df["Customer_ID"].duplicated().any():
        problems.append("Customer_ID repeats")
    for c in needed:
        if c not in MAY_BE_MISSING and df[c].isna().any():
            problems.append(f"{c} has missing values")
    for c in FLAGS + [TARGET]:
        if not df[c].isin([0, 1]).all():
            problems.append(f"{c} has values other than 0 and 1")
    for c in COUNTS + AMOUNTS:
        if not pd.api.types.is_numeric_dtype(df[c]):
            problems.append(f"{c} is not numeric")
        elif (df[c] < 0).any():
            problems.append(f"{c} has negative values")
    if problems:
        raise ValueError("Bad data: " + "; ".join(problems))
    return df


def load_raw():
    df = validate(pd.read_csv(path("raw_csv")))
    found = (len(df), int(df[TARGET].sum()))
    expected = (CONFIG["expected_rows"], CONFIG["expected_fraud"])
    if found != expected:
        raise ValueError(f"Expected (rows, fraud) {expected}, found {found}")
    return df


if __name__ == "__main__":
    data = load_raw()
    print(f"Loaded and validated {len(data):,} rows, {data[TARGET].sum():,} fraud")
