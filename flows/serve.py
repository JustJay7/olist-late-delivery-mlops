"""Startup logic of the pipeline container (decision 8).

1. Wait until MLflow and Prefect answer.
2. If no model has the alias champion yet, run the training flow once, so the API has a
   model to load on a fresh `docker compose up`.
3. Serve the deployments: training-flow/retrain (on demand, started by monitoring when drift
   crosses the threshold) and monitoring-flow/monitor (every 2 minutes).

Run locally from the repo root:  python -m flows.serve
(needs MLFLOW_TRACKING_URI and PREFECT_API_URL; the container sets both)
"""

import importlib.util
import os
import time
import urllib.request

import mlflow
from mlflow import MlflowClient
from prefect import serve

from flows.training_flow import ALIAS, MODEL_NAME, training_flow

MONITOR_EVERY_SECONDS = 120


def wait_for(url: str, name: str, timeout_s: int = 300) -> None:
    """Block until url answers with HTTP 200, so the first run does not fail on a cold start."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    print(f"{name} is up.", flush=True)
                    return
        except OSError:
            pass
        if time.monotonic() > deadline:
            raise TimeoutError(f"{name} did not answer at {url} within {timeout_s}s")
        time.sleep(3)


def champion_exists() -> bool:
    """True when the registry already has a version with the alias champion."""
    try:
        MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS)
    except mlflow.exceptions.MlflowException:
        return False
    return True


def build_deployments() -> list:
    """The retrain deployment always; the monitor deployment once Jingyu's flow is in the image."""
    # A retrain skips the Hyperopt sweep so the new champion is live within minutes.
    retrain = training_flow.to_deployment(
        name="retrain", parameters={"use_labels": True, "hyperopt_trials": 0}
    )
    deployments = [retrain]
    if importlib.util.find_spec("flows.monitoring_flow") is None:
        print("flows/monitoring_flow.py not found: serving retrain only.", flush=True)
    else:
        from flows.monitoring_flow import monitoring_flow

        deployments.append(
            monitoring_flow.to_deployment(name="monitor", interval=MONITOR_EVERY_SECONDS)
        )
    return deployments


def main() -> None:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5001")
    prefect_api = os.environ.get("PREFECT_API_URL", "http://127.0.0.1:4200/api")
    mlflow.set_tracking_uri(tracking_uri)
    wait_for(f"{tracking_uri.rstrip('/')}/health", "MLflow")
    wait_for(f"{prefect_api.rstrip('/')}/health", "Prefect")

    if champion_exists():
        print(f"{MODEL_NAME}@{ALIAS} exists, skipping the first training run.", flush=True)
    else:
        print(f"No {MODEL_NAME}@{ALIAS} yet: training once before serving.", flush=True)
        training_flow()

    serve(*build_deployments())


if __name__ == "__main__":
    main()
