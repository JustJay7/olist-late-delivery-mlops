"""Retrain data and the pipeline container's deployments (flows/serve.py)."""

import json

import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, TEMPORARILY_UNAVAILABLE

import flows.serve as serve
from flows.serve import build_deployments
from flows.training_flow import (
    CHECK_SHARE,
    MIN_CHECK_ORDERS,
    add_labelled_orders,
    champion_version,
    comparison_orders,
    final_fit_rows,
    labelled_orders_from_rows,
    should_promote,
)
from olist_mlops import config
from olist_mlops.features import validate
from olist_mlops.ingest import SAMPLE_DIR
from olist_mlops.schema import INPUT_COLUMNS, TARGET


@pytest.fixture(scope="module")
def sample():
    return pd.read_parquet(SAMPLE_DIR / "orders_sample.parquet")


def as_db_rows(orders: pd.DataFrame) -> pd.DataFrame:
    """What the predictions JOIN labels query returns: features as JSON, like Postgres JSONB."""
    features = json.loads(orders[INPUT_COLUMNS].to_json(orient="records"))
    return pd.DataFrame(
        {
            "order_id": orders["order_id"].to_numpy(),
            "created_at": pd.date_range("2026-11-30", periods=len(orders), freq="min", tz="UTC"),
            "features": features,
            "is_late": orders[TARGET].astype(bool).to_numpy(),
        }
    )


def test_labelled_rows_become_valid_training_rows(sample):
    rows = as_db_rows(sample.head(20))
    rows.loc[0, "features"] = json.dumps(rows.loc[0, "features"])  # a driver may return text
    labelled = labelled_orders_from_rows(rows)
    assert len(labelled) == 20
    assert labelled[TARGET].isin([0, 1]).all() and labelled["is_live"].all()
    assert labelled["order_purchase_timestamp"].dt.tz is None
    validate(labelled)  # same schema rules as training data and the API


def test_no_labels_gives_an_empty_frame_with_the_right_columns():
    empty = labelled_orders_from_rows(pd.DataFrame(columns=["order_id", "created_at"]))
    assert empty.empty and set(INPUT_COLUMNS + [TARGET, "order_id"]) <= set(empty.columns)


def test_live_orders_join_training_and_leave_the_holdout(sample):
    history, holdout = sample.iloc[:400], sample.iloc[400:]
    labelled = labelled_orders_from_rows(as_db_rows(holdout.head(30)))
    train, test = add_labelled_orders(history, holdout, labelled)
    assert len(train) == 430 and len(test) == 70
    assert not set(test["order_id"]) & set(labelled["order_id"])
    assert train["order_purchase_timestamp"].is_monotonic_increasing
    assert train["is_live"].tail(30).all()


def test_an_order_in_both_history_and_live_traffic_is_trained_on_once(sample):
    history, holdout = sample.iloc[:400], sample.iloc[400:]
    labelled = labelled_orders_from_rows(as_db_rows(history.head(10)))  # already in history
    train, _ = add_labelled_orders(history, holdout, labelled)
    assert len(train) == 400 and train["order_id"].is_unique
    assert train.set_index("order_id").loc[labelled["order_id"], "is_live"].all()


def test_final_fit_drops_the_gap_but_keeps_every_live_order(sample):
    history = pd.concat([sample] * 5, ignore_index=True)  # 2,500 historical rows
    labelled = labelled_orders_from_rows(as_db_rows(sample.head(50))).assign(
        order_id=lambda d: "live" + d.index.astype(str)  # new orders, not in the history
    )
    train, _ = add_labelled_orders(history, sample.iloc[:0], labelled)
    fit = final_fit_rows(train)
    assert len(fit) == len(history) - config.CV_GAP + 50
    assert fit["is_live"].sum() == 50


def test_pipeline_serves_the_retrain_deployment_with_labels():
    retrain = build_deployments()[0]
    assert retrain.name == "retrain"
    assert retrain.parameters == {"use_labels": True, "hyperopt_trials": 0}


def test_only_one_retrain_runs_at_a_time():
    retrain = build_deployments()[0]
    assert retrain.concurrency_limit == 1
    assert retrain.concurrency_options.collision_strategy == "CANCEL_NEW"


class _Version:
    def __init__(self, candidate, version="1", created_ms=0):
        self.tags = {"candidate": candidate} if candidate else {}
        self.version = version
        self.creation_timestamp = created_ms


class _Registered:
    def __init__(self, aliases):
        self.aliases = aliases


class _Client:
    """Stands in for MlflowClient: either a registry state or an error to raise."""

    def __init__(self, aliases=None, error=None):
        self.aliases, self.error = aliases, error

    def get_registered_model(self, name):
        if self.error is not None:
            raise self.error
        return _Registered(self.aliases)

    def get_model_version(self, name, version):
        return _Version("logistic_regression", version)


def test_no_registered_model_or_no_alias_means_no_champion():
    missing = MlflowException("not found", error_code=RESOURCE_DOES_NOT_EXIST)
    assert champion_version(_Client(error=missing)) is None
    assert champion_version(_Client(aliases={})) is None
    assert champion_version(_Client(aliases={"champion": "3"})).version == "3"


def test_other_mlflow_errors_are_raised_not_read_as_no_champion(monkeypatch):
    outage = MlflowException("unavailable", error_code=TEMPORARILY_UNAVAILABLE)
    with pytest.raises(MlflowException):
        champion_version(_Client(error=outage))
    monkeypatch.setattr(serve, "MlflowClient", lambda: _Client(error=outage))
    with pytest.raises(MlflowException):
        serve.champion_exists()  # the container restarts instead of training again


def test_first_model_becomes_champion():
    assert should_promote({"name": "logistic_regression"}, None, train=None)


def test_a_retrain_of_the_champions_model_must_score_at_least_as_well():
    winner, current = {"name": "logistic_regression"}, _Version("logistic_regression")
    assert should_promote(winner, current, None, new_pr_auc=0.17, champion_pr_auc=0.16)
    assert should_promote(winner, current, None, new_pr_auc=0.16, champion_pr_auc=0.16)
    assert not should_promote(winner, current, None, new_pr_auc=0.15, champion_pr_auc=0.16)


def test_retrain_is_checked_on_live_orders_the_champion_never_saw(sample):
    history = pd.concat([sample] * 2, ignore_index=True).assign(
        order_id=lambda d: d["order_id"] + d.index.astype(str)
    )
    n_fresh = 1000
    rows = as_db_rows(pd.concat([sample] * 3, ignore_index=True).iloc[: n_fresh + 100])
    rows["order_id"] = "live" + rows.index.astype(str)
    labelled = labelled_orders_from_rows(rows)
    train, test = add_labelled_orders(history, sample.iloc[:0], labelled)
    cutoff = labelled["order_purchase_timestamp"].iloc[99]  # champion registered after order 100
    current = _Version("logistic_regression", created_ms=int(cutoff.value // 1_000_000))

    check, source = comparison_orders(train, test, current)
    assert source == "newest_live_orders" and len(check) == int(n_fresh * CHECK_SHARE)
    assert len(check) >= MIN_CHECK_ORDERS and check["is_live"].all()
    # Only the newest fresh orders are held out; older fresh orders stay in training.
    fresh = train[train["is_live"] & (train["order_purchase_timestamp"] > cutoff)]
    assert check["order_purchase_timestamp"].min() >= fresh["order_purchase_timestamp"].quantile(
        0.6
    )


def test_too_few_fresh_orders_fall_back_to_the_2018_holdout(sample):
    labelled = labelled_orders_from_rows(as_db_rows(sample.head(50)))
    train, test = add_labelled_orders(sample.iloc[50:400], sample.iloc[400:], labelled)
    check, source = comparison_orders(train, test, _Version("logistic_regression"))
    assert source == "holdout_2018" and check is test
