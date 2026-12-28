"""Feature lists and the one preprocessing pipeline used by training and the API."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SIM = ["Hours_Since_SIM_Replacement", "SIM_Replacement_Count_12M"]
DEVICE = ["Device_IMEI_Change", "Device_Change_Count_30D", "New_Device_Login"]
OTP = ["SMS_OTP_Count", "Failed_OTP_Attempts", "OTP_Request_Velocity"]
MONEY = ["UPI_Transaction_Velocity", "UPI_Amount_Last_24H", "Beneficiary_Added_Last_24H",
         "New_Beneficiary_Count", "Large_Transaction_Flag"]
ACCOUNT = ["Account_Age_Days", "KYC_Updated_Recently", "Roaming_Flag", "Recharge_Frequency_30D",
           "Last_Recharge_Value", "Average_Recharge_Value_90D"]

# Left out: Customer_ID (an identifier), Telecom_Circle and Customer_Segment (no signal, and
# the model treated segments differently for no reason), and the two *_Is_Missing flags
# (no signal, and they only repeat what the gaps say).
FEATURE_SETS = {
    "full": SIM + DEVICE + OTP + MONEY + ACCOUNT,
    "limited": SIM + DEVICE,  # what a telecom sees without the bank's OTP and payment data
}
LOG_COLUMNS = ["Hours_Since_SIM_Replacement", "UPI_Amount_Last_24H"]


def make_preprocessor(columns, scale=False):
    """Fill gaps with the median. `scale` adds log1p and scaling, for linear models only."""
    logged = [c for c in columns if scale and c in LOG_COLUMNS]
    plain = [c for c in columns if c not in logged]
    scaler = [StandardScaler()] if scale else []
    log = FunctionTransformer(np.log1p, feature_names_out="one-to-one")

    steps = [("numeric", make_pipeline(SimpleImputer(strategy="median"), *scaler), plain)]
    if logged:
        steps.append(("logged", make_pipeline(SimpleImputer(strategy="median"), log, *scaler), logged))
    return ColumnTransformer(steps, verbose_feature_names_out=False).set_output(transform="pandas")
