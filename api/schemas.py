"""Input rules for one event. Names match the dataset columns."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Event(BaseModel):
    # Unknown fields are refused, so nobody can send a phone number or IMSI by accident.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    Account_Age_Days: int = Field(ge=0, le=36_500)
    Hours_Since_SIM_Replacement: float = Field(ge=0)
    SIM_Replacement_Count_12M: int = Field(ge=0, le=365)
    KYC_Updated_Recently: Literal[0, 1]
    Device_IMEI_Change: Literal[0, 1]
    Device_Change_Count_30D: int = Field(ge=0, le=1000)
    New_Device_Login: Literal[0, 1]
    SMS_OTP_Count: int = Field(ge=0, le=1000)
    Failed_OTP_Attempts: int = Field(ge=0, le=1000)
    OTP_Request_Velocity: int = Field(ge=0, le=1000)
    Last_Recharge_Value: float | None = Field(default=None, ge=0)
    Average_Recharge_Value_90D: float | None = Field(default=None, ge=0)
    Recharge_Frequency_30D: int = Field(ge=0, le=1000)
    UPI_Transaction_Velocity: int = Field(ge=0, le=1000)
    UPI_Amount_Last_24H: float = Field(ge=0)
    Beneficiary_Added_Last_24H: int = Field(ge=0, le=1000)
    New_Beneficiary_Count: int = Field(ge=0, le=1000)
    Large_Transaction_Flag: Literal[0, 1]
    Roaming_Flag: Literal[0, 1]


class Reason(BaseModel):
    code: str
    contribution: float


class Assessment(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    fraud_probability: float
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    decision: Literal["ALLOW", "STEP_UP", "REVIEW"]
    advice: str
    risk_indicators: list[Reason]
    model_version: str
