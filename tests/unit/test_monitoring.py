import pandas as pd

from flows.monitoring_flow import (
    load_serving_baseline,
    prepare_current_features,
)
from olist_mlops.schema import INPUT_COLUMNS


def test_load_serving_baseline():
    baseline = load_serving_baseline.fn()

    assert baseline.shape == (5000, 19)
    assert list(baseline.columns) == INPUT_COLUMNS


def test_prepare_empty_predictions():
    predictions = pd.DataFrame(columns=["features"])

    current = prepare_current_features.fn(predictions)

    assert current.shape == (0, 19)
    assert list(current.columns) == INPUT_COLUMNS


def test_prepare_current_features():
    baseline = load_serving_baseline.fn()
    sample = baseline.iloc[0].to_dict()

    predictions = pd.DataFrame({"features": [sample]})
    current = prepare_current_features.fn(predictions)

    assert current.shape == (1, 19)
    assert list(current.columns) == INPUT_COLUMNS

    pd.testing.assert_frame_equal(
        current,
        baseline.iloc[[0]].reset_index(drop=True),
        check_dtype=False,
    )


def test_normal_data_drift():
    from flows.monitoring_flow import detect_data_drift

    baseline = load_serving_baseline.fn()
    current = baseline.sample(n=500, random_state=42)

    share, detected = detect_data_drift.fn(baseline, current)

    assert 0 <= share <= 1
    assert detected is False


def test_injected_data_drift():
    from flows.monitoring_flow import detect_data_drift

    baseline = load_serving_baseline.fn()
    current = baseline.sample(n=500, random_state=42).copy()

    current["promised_days_from_approval"] *= 0.6
    current["approval_lag_hours"] += 36
    current["total_freight"] *= 2
    current["freight_to_price_ratio"] *= 2
    current["mean_distance_km"] *= 1.6
    current["max_distance_km"] *= 1.6
    current["same_state_item_share"] = 0.0

    share, detected = detect_data_drift.fn(baseline, current)

    assert share >= 0.25
    assert detected is True


def test_calculate_performance():
    from flows.monitoring_flow import calculate_performance

    predictions = pd.DataFrame(
        {
            "id": range(500),
            "created_at": pd.date_range("2026-01-01", periods=500, freq="min"),
            "is_late": [1] * 50 + [0] * 450,
            "late_probability": [0.9] * 50 + [0.1] * 450,
        }
    )

    assert calculate_performance.fn(predictions) == (500, 1.0, 1.0)


def test_insufficient_labels():
    from flows.monitoring_flow import calculate_performance

    predictions = pd.DataFrame(
        {
            "is_late": [1] * 10 + [0] * 90,
            "late_probability": [0.9] * 10 + [0.1] * 90,
        }
    )

    assert calculate_performance.fn(predictions) is None


def test_retraining_trigger():
    from unittest.mock import patch, MagicMock
    from flows.monitoring_flow import trigger_retraining

    with (
        patch("flows.monitoring_flow.run_deployment") as deployment,
        patch("flows.monitoring_flow.get_db_connection") as connect,
    ):
        conn = MagicMock()
        connect.return_value = conn

        trigger_retraining.fn(1)

        deployment.assert_called_once_with(
            name="training-flow/retrain",
            timeout=0,
        )

        conn.close.assert_called_once()


def test_retraining_cooldown():
    from unittest.mock import patch, MagicMock
    from flows.monitoring_flow import retraining_allowed

    with patch("flows.monitoring_flow.get_db_connection") as connect:
        conn = MagicMock()
        connect.return_value = conn

        cursor = conn.cursor.return_value.__enter__.return_value

        cursor.fetchone.return_value = (False,)
        assert retraining_allowed.fn() is True

        cursor.fetchone.return_value = (True,)
        assert retraining_allowed.fn() is False


def test_json_roundtrip_features():
    import json

    from olist_mlops.schema import COLUMN_SPECS

    baseline = load_serving_baseline.fn()

    payloads = json.loads(baseline.head(10).to_json(orient="records"))

    predictions = pd.DataFrame({"features": payloads})
    current = prepare_current_features.fn(predictions)

    assert current.shape == (10, 19)
    assert list(current.columns) == INPUT_COLUMNS

    for column in INPUT_COLUMNS:
        if COLUMN_SPECS[column].integer:
            assert str(current[column].dtype) == "int32"

    pd.testing.assert_frame_equal(
        current,
        baseline.head(10).reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
    )
