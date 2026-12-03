"""Generate a one-off training-serving skew report."""

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from olist_mlops.config import ROOT
from olist_mlops.data import time_split
from olist_mlops.ingest import build_orders
from olist_mlops.schema import (
    INPUT_COLUMNS,
    NUMERIC_COLUMNS,
    CATEGORICAL_COLUMNS,
)

BASELINE_PATH = ROOT / "data" / "reference" / "serving_baseline.parquet"
REPORT_PATH = ROOT / "docs" / "training_serving_skew.html"


def main():
    """Compare historical training data with the serving baseline."""
    orders = build_orders()
    train, _ = time_split(orders)

    training_features = train[INPUT_COLUMNS].copy()
    serving_features = pd.read_parquet(BASELINE_PATH)[INPUT_COLUMNS].copy()

    schema = DataDefinition(
        numerical_columns=NUMERIC_COLUMNS,
        categorical_columns=CATEGORICAL_COLUMNS,
    )

    reference = Dataset.from_pandas(
        training_features,
        data_definition=schema,
    )

    current = Dataset.from_pandas(
        serving_features,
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
                drift_share=0.25,
            )
        ]
    )

    snapshot = report.run(current, reference)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(REPORT_PATH))

    print(f"Training data shape: {training_features.shape}")
    print(f"Serving data shape: {serving_features.shape}")

    for metric in snapshot.dict()["metrics"]:
        if metric["metric_name"].startswith("DriftedColumnsCount"):
            share = float(metric["value"]["share"])
            print(f"Training-serving skew share: {share:.2%}")
            break

    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
