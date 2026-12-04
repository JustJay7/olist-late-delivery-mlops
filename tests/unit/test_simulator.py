"""The simulator sends valid orders, shifts the order mix under --drift, and labels them."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2_contingency, ks_2samp

from olist_mlops import config
from olist_mlops.ingest import REFERENCE_DIR, SAMPLE_DIR
from olist_mlops.schema import INPUT_COLUMNS, NULLABLE_COLUMNS, TARGET
from services.api.schemas import OrderInput
from simulator import simulate


@pytest.fixture(scope="module")
def sample():
    return pd.read_parquet(SAMPLE_DIR / "orders_sample.parquet")


@pytest.fixture(scope="module")
def replay():
    return simulate.load_replay()


def drift_threshold() -> float:
    for line in (config.ROOT / ".env.example").read_text().splitlines():
        if line.startswith("DRIFT_THRESHOLD="):
            return float(line.split("=", 1)[1])
    raise AssertionError("DRIFT_THRESHOLD missing from .env.example")


def drifted_share(current: pd.DataFrame, reference: pd.DataFrame) -> float:
    """Share of the 19 inputs that differ at p < 0.05: KS for numbers, chi-squared for
    categories, which is what Evidently uses at windows of 1,000 rows or fewer."""
    flagged = 0
    for column in INPUT_COLUMNS:
        cur, ref = current[column], reference[column]
        if cur.dtype == object:
            cur, ref = cur.fillna("missing"), ref.fillna("missing")
            cats = sorted(set(cur) | set(ref))
            table = np.array(
                [cur.value_counts().reindex(cats, fill_value=0), ref.value_counts().reindex(cats)]
            )
            flagged += chi2_contingency(np.nan_to_num(table))[1] < 0.05
        else:
            flagged += ks_2samp(cur.dropna(), ref.dropna()).pvalue < 0.05
    return flagged / len(INPUT_COLUMNS)


def test_drift_weights_multiply_for_each_reason():
    orders = pd.DataFrame(
        {
            "customer_state": ["SP", "BA", "SP", "SP", "CE"],
            "max_distance_km": [100.0, 100.0, 1500.0, None, 2000.0],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-04-10", "2018-04-10", "2018-04-10", "2018-05-10", "2018-05-10"]
            ),
        }
    )
    weights = simulate.drift_weights(orders).tolist()
    # Ordinary, north-east, long route, May with a missing distance, all three at once
    assert weights == [1, 5, 3, 2, 5 * 3 * 2]


def test_drift_sends_real_orders_unchanged(replay):
    drifted = simulate.pick_orders(replay, 500, seed=0, drift=True)
    assert drifted["order_id"].is_unique
    # Every value, the true outcome included, is exactly the replay order's own
    original = replay.loc[drifted.index, ["order_id", *INPUT_COLUMNS, TARGET]]
    assert drifted[["order_id", *INPUT_COLUMNS, TARGET]].equals(original)


def test_drift_shifts_the_mix_and_the_late_rate(replay):
    normal = simulate.pick_orders(replay, 2000, seed=0)
    drifted = simulate.pick_orders(replay, 2000, seed=0, drift=True)

    def north_east(o):
        return o["customer_state"].isin(simulate.NORTH_EAST).mean()

    assert north_east(drifted) > 1.5 * north_east(normal)
    assert drifted["max_distance_km"].mean() > normal["max_distance_km"].mean()
    assert (drifted["order_purchase_timestamp"].dt.month == 5).mean() > (
        normal["order_purchase_timestamp"].dt.month == 5
    ).mean()
    # The labels are real, so lateness rises with the data and model metrics can move too
    assert drifted[TARGET].mean() > 1.5 * normal[TARGET].mean()


def test_drift_crosses_the_threshold_and_normal_traffic_does_not(replay):
    baseline = pd.read_parquet(REFERENCE_DIR / "serving_baseline.parquet")
    threshold = drift_threshold()
    false_alarms = missed = 0
    for seed in range(20):
        normal = simulate.pick_orders(replay, 500, seed=seed)
        drifted = simulate.pick_orders(replay, 500, seed=seed, drift=True)
        false_alarms += drifted_share(normal, baseline) > threshold
        missed += drifted_share(drifted, baseline) <= threshold
    assert missed == 0
    # 19 tests at p < 0.05 means an odd normal window can cross by chance (1 in 150 measured)
    assert false_alarms <= 1


def test_payloads_are_plain_json_with_nulls_for_missing(sample):
    with_missing = sample[sample[NULLABLE_COLUMNS].isna().any(axis=1)].head(5)
    assert len(with_missing) > 0
    payloads = simulate.to_payloads(with_missing, "simulator")
    assert len(payloads) == len(with_missing)
    for payload, (_, row) in zip(payloads, with_missing.iterrows()):
        assert payload["order_id"] == row["order_id"]
        assert payload["source"] == "simulator"
        assert set(payload) == {"order_id", "source", *INPUT_COLUMNS}
        assert type(payload["purchase_hour"]) is int
        for column in NULLABLE_COLUMNS:
            assert (payload[column] is None) == pd.isna(row[column])


def test_every_replay_order_passes_the_api_validation(replay):
    # --drift only picks among these orders, so this covers drifted traffic as well
    for payload in simulate.to_payloads(replay, "simulator"):
        OrderInput(**payload)  # raises on any value the API would answer with a 422


def test_pick_orders_is_a_seeded_sample_in_purchase_order(replay):
    first = simulate.pick_orders(replay, 300, seed=1)
    assert len(first) == 300
    assert (
        first["order_id"].tolist() == simulate.pick_orders(replay, 300, seed=1)["order_id"].tolist()
    )
    assert first["order_purchase_timestamp"].is_monotonic_increasing
    assert first["order_purchase_timestamp"].min() >= config.TEST_START
    # Spread over the whole replay period, not only its first weeks
    assert first["order_purchase_timestamp"].dt.month.nunique() >= 3
    assert len(simulate.pick_orders(replay, 10**6)) == len(replay)


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code, self._body, self.text = status_code, body or {}, "bad input"
        self.ok = status_code < 400

    def json(self):
        return self._body


class FakeSession:
    """Accepts every order except the ones in reject, and flags every second one."""

    def __init__(self, reject=()):
        self.posted, self.reject = [], set(reject)

    def get(self, url, timeout):
        return FakeResponse(200)

    def post(self, url, json, timeout):
        self.posted.append(json)
        if json["order_id"] in self.reject:
            return FakeResponse(422)
        return FakeResponse(200, {"flagged": len(self.posted) % 2 == 0})


def run_main(monkeypatch, sample, argv, reject=()):
    session, written = FakeSession(reject), []
    monkeypatch.setattr(simulate, "load_replay", lambda: sample)
    monkeypatch.setattr(simulate.requests, "Session", lambda: session)
    monkeypatch.setattr(simulate, "connect_db", lambda: _FakeConn())
    monkeypatch.setattr(simulate, "write_labels", lambda conn, labels: written.extend(labels))
    code = simulate.main(argv)
    return code, session.posted, written


class _FakeConn:
    def close(self):
        pass


def test_main_posts_orders_and_labels_only_the_accepted_ones(monkeypatch, sample):
    reject = set(sample["order_id"].head(3))
    code, posted, labels = run_main(
        monkeypatch, sample, ["-n", "150", "--rate", "0", "--seed", "0"], reject
    )
    assert code == 0
    assert len(posted) == 150
    assert {p["source"] for p in posted} == {"simulator"}
    sent_ids = {p["order_id"] for p in posted}
    truth = dict(zip(sample["order_id"], sample[TARGET].astype(bool)))
    assert {order_id for order_id, _ in labels} == sent_ids - reject
    assert all(truth[order_id] == is_late for order_id, is_late in labels)


def test_main_with_drift_sends_real_orders_tagged_as_drift(monkeypatch, sample):
    _, posted, labels = run_main(monkeypatch, sample, ["--drift", "-n", "20", "--rate", "0"])
    assert {p["source"] for p in posted} == {"simulator-drift"}
    rows = sample.set_index("order_id")
    for payload in posted:
        real = rows.loc[payload["order_id"]]
        assert payload["promised_days_from_approval"] == pytest.approx(
            real["promised_days_from_approval"]
        )
        assert payload["customer_state"] == real["customer_state"]
    truth = dict(zip(sample["order_id"], sample[TARGET].astype(bool)))
    assert all(truth[order_id] == is_late for order_id, is_late in labels)


def test_main_without_labels_never_touches_the_database(monkeypatch, sample):
    def no_db():
        raise AssertionError("connect_db should not be called with --no-labels")

    monkeypatch.setattr(simulate, "connect_db", no_db)
    monkeypatch.setattr(simulate, "load_replay", lambda: sample)
    monkeypatch.setattr(simulate.requests, "Session", lambda: FakeSession())
    assert simulate.main(["--no-labels", "-n", "5", "--rate", "0"]) == 0


def test_bad_arguments_are_refused():
    with pytest.raises(SystemExit):
        simulate.parse_args(["-n", "0"])
    with pytest.raises(SystemExit):
        simulate.parse_args(["--rate", "-1"])
