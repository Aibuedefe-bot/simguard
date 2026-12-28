import pytest

from src.config import TARGET
from src.data.load import validate
from src.data.split import split


def test_good_data_passes(data):
    assert validate(data) is data


@pytest.mark.parametrize("column, value, message", [
    ("Is_Fraud", 2, "other than 0 and 1"),
    ("SMS_OTP_Count", -1, "negative"),
    ("Customer_ID", "C1", "repeats"),
    ("UPI_Amount_Last_24H", None, "missing values"),
])
def test_bad_data_fails(data, column, value, message):
    bad = data.copy()
    bad.loc[:1, column] = value
    with pytest.raises(ValueError, match=message):
        validate(bad)


def test_missing_column_fails(data):
    with pytest.raises(ValueError, match="Missing columns"):
        validate(data.drop(columns="SMS_OTP_Count"))


def test_split_has_no_shared_customers_and_keeps_fraud_rate(data):
    parts = split(data)
    assert [len(p) for p in parts] == [1800, 600, 600]
    ids = [set(p["Customer_ID"]) for p in parts]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    for p in parts:
        assert p[TARGET].mean() == pytest.approx(data[TARGET].mean(), abs=0.002)
