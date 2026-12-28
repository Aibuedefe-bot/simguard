import numpy as np
import pytest

from src.evaluation.metrics import cheapest_threshold, evaluate, recall_at_fpr
from src.features.build import FEATURE_SETS, make_preprocessor
from src.models.predict import assess, assess_many, contributions, risk_level

FULL = FEATURE_SETS["full"]


def test_imputer_learns_from_training_rows_only(data):
    train = data.iloc[:1000]
    prepared = make_preprocessor(FULL).fit(train[FULL])
    row = data[FULL].iloc[[1500]].assign(Last_Recharge_Value=np.nan)
    assert prepared.transform(row)["Last_Recharge_Value"].iloc[0] == train["Last_Recharge_Value"].median()


def test_identity_and_group_columns_are_not_features():
    for columns in FEATURE_SETS.values():
        assert not {"Is_Fraud", "Customer_ID", "Customer_Segment", "Telecom_Circle"} & set(columns)


def test_metrics_on_a_case_worked_out_by_hand():
    y, score = np.array([0, 0, 0, 1, 1]), np.array([0.1, 0.2, 0.6, 0.5, 0.9])
    m = evaluate(y, score, 0.7, missed_cost=50)
    assert (m["tp"], m["fp"], m["fn"], m["tn"], m["cost"]) == (1, 0, 1, 3, 50)
    assert cheapest_threshold(y, score, missed_cost=50) == 0.5  # one false alarm beats one missed fraud
    assert recall_at_fpr(y, score, 0.0) == 0.5


def test_one_event_scores_the_same_as_the_batch(data, bundle):
    batch = bundle["model"].predict_proba(data[FULL].head(20))[:, 1]
    single = [assess(e, bundle)["fraud_probability"] for e in data[FULL].head(20).to_dict("records")]
    assert single == pytest.approx(batch, abs=1e-4)


def test_a_file_scores_the_same_as_single_events(data, bundle):
    rows = data.head(20)
    single = [assess(e, bundle)["risk_level"] for e in rows[FULL].to_dict("records")]
    assert assess_many(rows, bundle)["risk"].tolist() == single


@pytest.mark.parametrize("value", [-1, None, "many"])
def test_a_file_with_bad_values_is_refused(data, bundle, value):
    bad = data.head(5).astype({"SMS_OTP_Count": object})
    bad.loc[bad.index[0], "SMS_OTP_Count"] = value
    with pytest.raises(ValueError, match="SMS_OTP_Count"):
        assess_many(bad, bundle)


def test_shap_values_add_up_to_the_model_score(data, bundle):
    rows = data.head(20)
    total = contributions(rows, bundle).sum(axis=1) + bundle["explainer"].expected_value
    assert total.to_numpy() == pytest.approx(bundle["pipeline"].decision_function(rows[FULL]))


def test_band_edges(bundle):
    medium, high = bundle["medium_threshold"], bundle["high_threshold"]
    assert medium == pytest.approx(1 / 51)
    assert [risk_level(p, bundle) for p in (0, medium, high, 1)] == ["LOW", "MEDIUM", "HIGH", "HIGH"]
