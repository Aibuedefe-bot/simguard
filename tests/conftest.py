import numpy as np
import pandas as pd
import pytest

from src.models.train import build_bundle

N, FRAUD = 3000, 300


@pytest.fixture(scope="session")
def data():
    """Small made-up table with the real columns, so tests need neither the CSV nor a saved model."""
    rng = np.random.default_rng(0)
    y = np.zeros(N, dtype=int)
    y[:FRAUD] = 1
    df = pd.DataFrame({
        "Customer_ID": [f"C{i}" for i in range(N)],
        "Telecom_Circle": "Kerala",
        "Customer_Segment": rng.choice(["Prepaid", "Postpaid"], N),
        "Is_Fraud": y,
        "Account_Age_Days": rng.integers(30, 5000, N),
        "Hours_Since_SIM_Replacement": np.where(y, rng.uniform(1, 200, N), rng.uniform(50, 5000, N)),
        "Last_Recharge_Value": rng.uniform(19, 3999, N),
        "Average_Recharge_Value_90D": rng.uniform(19, 3999, N),
        "UPI_Amount_Last_24H": rng.uniform(10, 9000, N) * (1 + 3 * y),
    })
    for c in ["KYC_Updated_Recently", "Roaming_Flag"]:
        df[c] = rng.integers(0, 2, N)
    for c in ["Device_IMEI_Change", "New_Device_Login", "Large_Transaction_Flag"]:
        df[c] = rng.binomial(1, 0.1 + 0.5 * y)
    for c in ["SIM_Replacement_Count_12M", "Device_Change_Count_30D", "SMS_OTP_Count", "Failed_OTP_Attempts",
              "OTP_Request_Velocity", "Recharge_Frequency_30D", "UPI_Transaction_Velocity",
              "Beneficiary_Added_Last_24H", "New_Beneficiary_Count"]:
        df[c] = rng.poisson(1 + 2 * y)
    df.loc[::50, "Last_Recharge_Value"] = np.nan
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


@pytest.fixture(scope="session")
def bundle(data):
    return build_bundle("full", data.iloc[:2000], data.iloc[2000:], version="test")
