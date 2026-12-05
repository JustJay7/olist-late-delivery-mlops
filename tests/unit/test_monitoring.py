import pandas as pd
import pytest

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
    from simulator import simulate

    baseline = load_serving_baseline.fn()
    # The same 500 orders the simulator sends with --drift --seed 42
    current = simulate.pick_orders(simulate.load_replay(), 500, seed=42, drift=True)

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

    # PR-AUC, recall in the riskiest 10% and Evidently's ROC AUC are all perfect here
    assert calculate_performance.fn(predictions) == (500, 1.0, 1.0, 1.0)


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


def test_retraining_cooldown_and_new_traffic():
    from datetime import datetime, timedelta
    from unittest.mock import patch, MagicMock
    from flows.monitoring_flow import retraining_allowed

    last = datetime(2026, 12, 4, 18, 0)
    with patch("flows.monitoring_flow.get_db_connection") as connect:
        conn = MagicMock()
        connect.return_value = conn
        cursor = conn.cursor.return_value.__enter__.return_value

        # (in cooldown, last retrain, newest prediction)
        cursor.fetchone.return_value = (True, last, last + timedelta(minutes=5))
        assert retraining_allowed.fn() is False  # inside the cooldown

        cursor.fetchone.return_value = (False, None, last)
        assert retraining_allowed.fn() is True  # never retrained yet

        cursor.fetchone.return_value = (False, last, last + timedelta(minutes=1))
        assert retraining_allowed.fn() is True  # new traffic since the last retrain

        cursor.fetchone.return_value = (False, last, last - timedelta(minutes=1))
        assert retraining_allowed.fn() is False  # same window the last retrain reacted to


def test_evidently_roc_auc_matches_scikit_learn():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    from flows.monitoring_flow import evidently_roc_auc

    rng = np.random.default_rng(42)
    is_late = rng.integers(0, 2, 300)
    late_probability = np.clip(0.3 * is_late + 0.7 * rng.random(300), 0, 1)
    labelled = pd.DataFrame({"is_late": is_late, "late_probability": late_probability})

    assert evidently_roc_auc(labelled) == pytest.approx(roc_auc_score(is_late, late_probability))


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
