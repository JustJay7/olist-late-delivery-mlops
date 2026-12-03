"""Integration test: the model API running in its own Docker container.

CI builds services/api/Dockerfile, starts the container with the test model from
scripts/make_test_model.py and runs these tests against it over HTTP, so they cover what
the unit tests can't: the image installs, the model loads inside the container, and
/predict and /metrics answer on the real port.
"""

import json

import pandas as pd
import requests

from olist_mlops import config
from olist_mlops.schema import INPUT_COLUMNS


def held_out_orders(n):
    # Real orders the model never trained on, in the exact JSON shape the simulator sends.
    # to_json turns NaN into null, which is how a missing category reaches the API.
    baseline = pd.read_parquet(config.ROOT / "data/reference/serving_baseline.parquet")
    return json.loads(baseline[INPUT_COLUMNS].head(n).to_json(orient="records"))


def test_health(api_url):
    response = requests.get(f"{api_url}/health", timeout=5)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predicts_real_held_out_orders(api_url):
    for i, order in enumerate(held_out_orders(20)):
        order["order_id"] = f"integration-{i}"

        response = requests.post(f"{api_url}/predict", json=order, timeout=10)

        assert response.status_code == 200, response.text
        result = response.json()
        assert result["order_id"] == f"integration-{i}"
        assert 0 <= result["late_probability"] <= 1
        assert isinstance(result["flagged"], bool)
        assert result["model_version"] == "test"


def test_bad_order_is_rejected_before_the_model(api_url):
    order = held_out_orders(1)[0]
    order["customer_state"] = "XX"

    response = requests.post(f"{api_url}/predict", json=order, timeout=10)

    assert response.status_code == 422
    assert "customer_state" in response.text


def test_metrics_count_the_predictions(api_url):
    requests.post(f"{api_url}/predict", json=held_out_orders(1)[0], timeout=10)

    metrics = requests.get(f"{api_url}/metrics", timeout=5).text

    # Prometheus scrapes this counter for request rate and errors in Grafana.
    assert 'handler="/predict"' in metrics
    assert "http_requests_total" in metrics
