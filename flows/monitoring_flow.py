"""Monitor live predictions, detect drift and trigger model retraining."""

import os

import pandas as pd
import psycopg2
from dotenv import load_dotenv
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import RocAuc
from evidently.presets import DataDriftPreset
from prefect import flow, task, get_run_logger
from prefect.deployments import run_deployment
from sklearn.metrics import average_precision_score

from olist_mlops.config import ROOT
from olist_mlops.evaluation import recall_at_budget
from olist_mlops.schema import (
    COLUMN_SPECS,
    INPUT_COLUMNS,
    NUMERIC_COLUMNS,
    CATEGORICAL_COLUMNS,
)

load_dotenv(ROOT / ".env")

BASELINE_PATH = ROOT / "data" / "reference" / "serving_baseline.parquet"
WINDOW_SIZE = 500
MIN_LABELLED = 200
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.25"))
COOLDOWN_MINUTES = 15
RETRAIN_DEPLOYMENT = "training-flow/retrain"


def get_db_connection():
    """Connect to the application PostgreSQL database."""
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )


@task
def load_recent_predictions():
    """Load recent predictions together with available true labels."""
    query = """
        SELECT
            p.id,
            p.created_at,
            p.order_id,
            p.features,
            p.late_probability,
            p.flagged,
            p.model_version,
            p.source,
            l.is_late
        FROM predictions AS p
        LEFT JOIN labels AS l
            ON p.order_id = l.order_id
        ORDER BY p.created_at DESC, p.id DESC
        LIMIT %s
    """

    conn = get_db_connection()

    try:
        with conn.cursor() as cursor:
            cursor.execute(query, (WINDOW_SIZE,))
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]

        return pd.DataFrame(rows, columns=columns)

    finally:
        conn.close()


@task
def load_serving_baseline():
    """Load the reference data used for drift monitoring."""
    baseline = pd.read_parquet(BASELINE_PATH)
    return baseline[INPUT_COLUMNS].copy()


@task
def prepare_current_features(predictions):
    """Convert stored JSON features into typed model input columns."""
    if predictions.empty:
        return pd.DataFrame(columns=INPUT_COLUMNS)

    features = pd.DataFrame(predictions["features"].tolist())
    features = features[INPUT_COLUMNS].copy()

    for column in NUMERIC_COLUMNS:
        features[column] = pd.to_numeric(features[column], errors="raise")

        if COLUMN_SPECS[column].integer:
            features[column] = features[column].astype("int32")
        else:
            features[column] = features[column].astype("float64")

    for column in CATEGORICAL_COLUMNS:
        features[column] = features[column].astype("object")

    return features


@task
def detect_data_drift(baseline, current):
    """Measure feature drift using Evidently statistical tests."""
    schema = DataDefinition(
        numerical_columns=NUMERIC_COLUMNS,
        categorical_columns=CATEGORICAL_COLUMNS,
    )

    reference_dataset = Dataset.from_pandas(
        baseline[INPUT_COLUMNS],
        data_definition=schema,
    )

    current_dataset = Dataset.from_pandas(
        current[INPUT_COLUMNS],
        data_definition=schema,
    )

    report = Report(
        [
            DataDriftPreset(
                columns=INPUT_COLUMNS,
                num_method="ks",
                cat_method="chisquare",
                num_threshold=0.05,
                cat_threshold=0.05,
                drift_share=DRIFT_THRESHOLD,
            )
        ]
    )

    snapshot = report.run(current_dataset, reference_dataset)
    results = snapshot.dict()

    for metric in results["metrics"]:
        if metric["metric_name"].startswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
            return share, share >= DRIFT_THRESHOLD

    raise RuntimeError("DriftedColumnsCount was not found in the report.")


def evidently_roc_auc(labelled: pd.DataFrame) -> float:
    """ROC AUC of the logged probabilities against the true labels, computed by Evidently."""
    data = pd.DataFrame(
        {
            "is_late": labelled["is_late"].astype(int).to_numpy(),
            "late_probability": labelled["late_probability"].astype(float).to_numpy(),
        }
    )
    definition = DataDefinition(
        classification=[
            BinaryClassification(
                target="is_late", prediction_probas="late_probability", pos_label=1
            )
        ]
    )
    snapshot = Report([RocAuc()]).run(Dataset.from_pandas(data, data_definition=definition), None)
    for metric in snapshot.dict()["metrics"]:
        if metric["metric_name"].startswith("RocAuc"):
            return float(metric["value"])
    raise RuntimeError("RocAuc was not found in the report.")


@task
def calculate_performance(predictions):
    """Model performance on the labelled predictions, once there are enough of them.

    Evidently computes ROC AUC. PR-AUC and recall in the riskiest 10% are the project's own
    metrics (section 1 of the README) and use the same functions as training, so live numbers
    are comparable with the cross-validation results.
    """
    labelled = predictions.dropna(subset=["is_late", "late_probability"]).copy()

    n_labelled = len(labelled)

    if n_labelled < MIN_LABELLED:
        return None

    labelled = labelled.sort_values(
        ["created_at", "id"],
        ascending=True,
    )

    y_true = labelled["is_late"].astype(int).to_numpy()
    y_score = labelled["late_probability"].astype(float).to_numpy()

    # With only one class there is nothing to rank, so none of the three metrics exists.
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return n_labelled, None, None, None

    pr_auc = float(average_precision_score(y_true, y_score))
    recall_top10 = recall_at_budget(y_true, y_score)
    roc_auc = evidently_roc_auc(labelled)

    return n_labelled, pr_auc, recall_top10, roc_auc


@task
def save_drift_metrics(n_rows, share, dataset_drift):
    """Store drift metrics and return the inserted record ID."""
    query = """
        INSERT INTO drift_metrics (
            n_rows,
            share_drifted_columns,
            dataset_drift,
            retrain_triggered
        )
        VALUES (%s, %s, %s, FALSE)
        RETURNING id
    """

    conn = get_db_connection()

    try:
        with conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    query,
                    (n_rows, share, dataset_drift),
                )
                metric_id = cursor.fetchone()[0]

        return metric_id

    finally:
        conn.close()


@task
def save_performance_metrics(n_labelled, pr_auc, recall_top10, roc_auc):
    """Store live model performance metrics."""
    query = """
        INSERT INTO performance_metrics (
            n_labelled,
            pr_auc,
            recall_top10,
            roc_auc
        )
        VALUES (%s, %s, %s, %s)
    """

    conn = get_db_connection()

    try:
        with conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    query,
                    (n_labelled, pr_auc, recall_top10, roc_auc),
                )

    finally:
        conn.close()


@task
def retraining_allowed():
    """Allow a retrain only after the cooldown, and only if new predictions came in since the
    last one. Without new traffic the window is the one the last retrain already reacted to, so
    a drift that persists would otherwise start a new retrain every cooldown.
    """
    query = """
        SELECT
            EXISTS (
                SELECT 1
                FROM drift_metrics
                WHERE retrain_triggered = TRUE
                  AND run_at >= NOW() - (%s * INTERVAL '1 minute')
            ),
            (SELECT MAX(run_at) FROM drift_metrics WHERE retrain_triggered = TRUE),
            (SELECT MAX(created_at) FROM predictions)
    """

    conn = get_db_connection()

    try:
        with conn.cursor() as cursor:
            cursor.execute(query, (COOLDOWN_MINUTES,))
            in_cooldown, last_retrain, newest_prediction = cursor.fetchone()

        if in_cooldown:
            return False
        if last_retrain is None:
            return True
        return newest_prediction is not None and newest_prediction > last_retrain

    finally:
        conn.close()


@task
def trigger_retraining(metric_id):
    """Submit the retraining deployment and record the trigger."""
    run_deployment(
        name=RETRAIN_DEPLOYMENT,
        timeout=0,
    )

    conn = get_db_connection()

    try:
        with conn:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    UPDATE drift_metrics
                    SET retrain_triggered = TRUE
                    WHERE id = %s
                    """,
                    (metric_id,),
                )

    finally:
        conn.close()


@flow(name="monitoring-flow")
def monitoring_flow():
    """Monitor live feature drift and model performance."""
    logger = get_run_logger()

    predictions = load_recent_predictions()
    baseline = load_serving_baseline()
    current = prepare_current_features(predictions)

    logger.info("Reference data shape: %s", baseline.shape)
    logger.info("Current data shape: %s", current.shape)

    if current.empty:
        logger.info("No predictions available yet.")
        return

    performance = calculate_performance(predictions)

    if performance is not None:
        n_labelled, pr_auc, recall_top10, roc_auc = performance

        save_performance_metrics(
            n_labelled,
            pr_auc,
            recall_top10,
            roc_auc,
        )

        logger.info(
            "Performance: n_labelled=%s, PR-AUC=%s, Recall Top 10%%=%s, ROC AUC=%s",
            n_labelled,
            pr_auc,
            recall_top10,
            roc_auc,
        )
    else:
        logger.info("Not enough labelled predictions for performance metrics.")

    if len(current) < WINDOW_SIZE:
        logger.info(
            "Waiting for a full monitoring window: %s/%s",
            len(current),
            WINDOW_SIZE,
        )
        return

    share, dataset_drift = detect_data_drift(baseline, current)

    metric_id = save_drift_metrics(
        len(current),
        share,
        dataset_drift,
    )

    logger.info(
        "Drift share: %.4f, dataset drift: %s",
        share,
        dataset_drift,
    )

    if dataset_drift:
        if retraining_allowed():
            trigger_retraining(metric_id)
            logger.warning("Data drift detected. Retraining requested.")
        else:
            logger.info(
                "Data drift detected, but retraining waits for the cooldown or for new traffic."
            )
    else:
        logger.info("No dataset drift detected.")


if __name__ == "__main__":
    monitoring_flow()
