import pytest
from fastapi.testclient import TestClient

import api.main as main

URL = "/api/v1/fraud/assess"
LEGIT = {
    "Account_Age_Days": 1500, "Hours_Since_SIM_Replacement": 4000,
    "SIM_Replacement_Count_12M": 0, "KYC_Updated_Recently": 0, "Device_IMEI_Change": 0,
    "Device_Change_Count_30D": 0, "New_Device_Login": 0, "SMS_OTP_Count": 0, "Failed_OTP_Attempts": 0,
    "OTP_Request_Velocity": 0, "Last_Recharge_Value": None, "Average_Recharge_Value_90D": 500,
    "Recharge_Frequency_30D": 3, "UPI_Transaction_Velocity": 1, "UPI_Amount_Last_24H": 900,
    "Beneficiary_Added_Last_24H": 0, "New_Beneficiary_Count": 0, "Large_Transaction_Flag": 0, "Roaming_Flag": 0,
}
FRAUD = LEGIT | {
    "Hours_Since_SIM_Replacement": 5, "SIM_Replacement_Count_12M": 4, "Device_IMEI_Change": 1, "New_Device_Login": 1,
    "SMS_OTP_Count": 8, "Failed_OTP_Attempts": 6, "OTP_Request_Velocity": 6, "UPI_Transaction_Velocity": 7,
    "UPI_Amount_Last_24H": 30000, "Beneficiary_Added_Last_24H": 4, "New_Beneficiary_Count": 4, "Large_Transaction_Flag": 1,
}


@pytest.fixture
def client(bundle, monkeypatch):
    monkeypatch.setattr(main, "load_bundle", lambda: bundle)
    with TestClient(main.app) as c:
        yield c


def test_legitimate_event_is_allowed(client):
    body = client.post(URL, json=LEGIT).json()
    assert (body["risk_level"], body["decision"]) == ("LOW", "ALLOW")


def test_suspicious_event_goes_to_review_with_reasons(client):
    body = client.post(URL, json=FRAUD).json()
    assert (body["risk_level"], body["decision"]) == ("HIGH", "REVIEW")
    assert body["risk_indicators"]


@pytest.mark.parametrize("change", [
    {"SMS_OTP_Count": -1},
    {"New_Device_Login": 2},
    {"Hours_Since_SIM_Replacement": "soon"},
    {"Customer_Segment": "Prepaid"},
    {"Phone_Number": "not accepted"},
])
def test_bad_input_is_rejected(client, change):
    assert client.post(URL, json=LEGIT | change).status_code == 422


def test_missing_field_is_rejected(client):
    assert client.post(URL, json={k: v for k, v in LEGIT.items() if k != "SMS_OTP_Count"}).status_code == 422


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test"}
