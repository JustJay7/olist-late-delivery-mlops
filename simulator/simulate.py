"""Replays unseen 2018 orders as live traffic to the model API, with a switch that injects drift.

Each order is posted to the API's /predict, like the web form does, and its true outcome is
written to the labels table in Postgres, so monitoring can join labels to logged predictions.
The orders come from the replay part of the serving split (ingest.split_serving): Apr-Jul 2018
orders that training never sees and that are not in the drift baseline.

    docker compose run --rm simulator            500 normal orders
    docker compose run --rm simulator --drift    500 drifted orders
    python -m simulator.simulate --help          all options (runs from a laptop too)
"""

import argparse
import json
import os
import sys
import time

import pandas as pd
import requests

from olist_mlops.ingest import build_orders, split_serving
from olist_mlops.schema import INPUT_COLUMNS, TARGET

# The drift scenario (playbook decision 10): resample the replay orders so that north-eastern
# customers, long routes and May 2018 (the truckers' strike) turn up more often. The orders are
# real and unchanged, so each one keeps its true outcome, and the late rate rises with the data
# (about 4% to 8%), which lets monitoring see model performance drop as well as data drift.
NORTH_EAST = {"AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"}
NORTH_EAST_WEIGHT = 5
LONG_ROUTE_KM = 889
LONG_ROUTE_WEIGHT = 3
STRIKE_MONTH = 5
STRIKE_WEIGHT = 2

LABEL_BATCH = 100  # labels are written every 100 accepted orders, so a stopped run keeps most


def load_replay() -> pd.DataFrame:
    """The 16,333 replay orders, built from the committed raw tables (about 5 seconds)."""
    _, replay = split_serving(build_orders())
    return replay


def drift_weights(orders: pd.DataFrame) -> pd.Series:
    """How much more often each order is picked under --drift (1 for an ordinary order)."""
    weights = pd.Series(1.0, index=orders.index)
    weights[orders["customer_state"].isin(NORTH_EAST)] *= NORTH_EAST_WEIGHT
    # A missing distance compares as False, so an order without one is never up-weighted.
    weights[orders["max_distance_km"] > LONG_ROUTE_KM] *= LONG_ROUTE_WEIGHT
    weights[orders["order_purchase_timestamp"].dt.month == STRIKE_MONTH] *= STRIKE_WEIGHT
    return weights


def pick_orders(
    replay: pd.DataFrame, n: int, seed: int | None = None, drift: bool = False
) -> pd.DataFrame:
    """A random sample of n orders, sent in purchase order.

    Random rather than the first n, so normal traffic covers Apr-Jul like the baseline does.
    Replaying only April would look like drift to monitoring even without --drift. With drift,
    the sample is weighted by drift_weights(); no order is picked twice in one run.
    """
    weights = drift_weights(replay) if drift else None
    picked = replay.sample(n=min(n, len(replay)), weights=weights, random_state=seed)
    return picked.sort_values("order_purchase_timestamp")


def to_payloads(orders: pd.DataFrame, source: str) -> list[dict]:
    """One /predict request body per order: the 19 inputs, the real order_id and the source.

    Going through to_json turns NaN into null and numpy numbers into plain JSON numbers.
    """
    records = json.loads(orders[["order_id", *INPUT_COLUMNS]].to_json(orient="records"))
    return [{**record, "source": source} for record in records]


def wait_for_api(session: requests.Session, api_url: str, timeout: float) -> None:
    """Block until the API answers /health. On the first start it waits for a trained model."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if session.get(f"{api_url}/health", timeout=5).ok:
                return
        except requests.RequestException:
            pass
        if time.monotonic() > deadline:
            raise SystemExit(f"The API at {api_url} did not answer /health within {timeout:.0f}s.")
        print(f"Waiting for the API at {api_url} ...", flush=True)
        time.sleep(5)


def post_order(
    session: requests.Session, api_url: str, payload: dict, deadline: float
) -> requests.Response | None:
    """POST one order. A 503 means no model is loaded yet, so retry until the deadline."""
    while True:
        try:
            response = session.post(f"{api_url}/predict", json=payload, timeout=10)
        except requests.RequestException:
            return None
        if response.status_code != 503 or time.monotonic() > deadline:
            return response
        print("The API has no model loaded yet; retrying in 10s ...", flush=True)
        time.sleep(10)


def connect_db():
    """Connect to the app database with the same settings the other services read from .env."""
    import psycopg2  # imported here so --no-labels runs without a database driver

    return psycopg2.connect(
        host=os.environ.get("POSTGRES_HOST", "localhost"),
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        dbname=os.environ["POSTGRES_DB"],
    )


def write_labels(conn, labels: list[tuple[str, bool]]) -> None:
    """Insert true outcomes. An order replayed again keeps its first label, which is the same."""
    if not labels:
        return
    from psycopg2.extras import execute_values

    with conn, conn.cursor() as cur:
        execute_values(
            cur,
            "INSERT INTO labels (order_id, is_late) VALUES %s ON CONFLICT (order_id) DO NOTHING",
            labels,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--drift", action="store_true", help="apply the drift scenario")
    parser.add_argument("-n", type=int, default=500, help="orders to send (default 500)")
    parser.add_argument(
        "--rate", type=float, default=10.0, help="orders per second, 0 for no pause (default 10)"
    )
    parser.add_argument("--seed", type=int, default=None, help="fix the sample, for a rerun")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("API_URL", "http://localhost:8000"),
        help="model API address (default $API_URL, else http://localhost:8000)",
    )
    parser.add_argument(
        "--wait", type=float, default=600, help="seconds to wait for the API (default 600)"
    )
    parser.add_argument(
        "--no-labels", action="store_true", help="post orders only, without writing labels"
    )
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("-n must be at least 1")
    if args.rate < 0:
        parser.error("--rate cannot be negative")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = "simulator-drift" if args.drift else "simulator"

    orders = pick_orders(load_replay(), args.n, args.seed, drift=args.drift)
    payloads = to_payloads(orders, source)
    is_late = dict(zip(orders["order_id"], orders[TARGET].astype(bool)))

    session = requests.Session()
    wait_for_api(session, args.api_url, args.wait)
    conn = None if args.no_labels else connect_db()
    deadline = time.monotonic() + args.wait

    print(f"Sending {len(payloads)} {source} orders to {args.api_url}/predict", flush=True)
    accepted, rejected, failed, flagged = 0, 0, 0, 0
    pending: list[tuple[str, bool]] = []
    interval = 1 / args.rate if args.rate else 0.0
    next_send = time.monotonic()
    for i, payload in enumerate(payloads, start=1):
        response = post_order(session, args.api_url, payload, deadline)
        if response is None or response.status_code >= 500:
            failed += 1
        elif response.status_code == 422:
            rejected += 1
            print(f"Rejected {payload['order_id']}: {response.text[:200]}", flush=True)
        elif response.ok:
            accepted += 1
            flagged += bool(response.json().get("flagged"))
            pending.append((payload["order_id"], is_late[payload["order_id"]]))
        else:
            failed += 1
        if conn is not None and len(pending) >= LABEL_BATCH:
            write_labels(conn, pending)
            pending = []
        if i % 100 == 0:
            print(f"  {i}/{len(payloads)} sent", flush=True)
        next_send += interval
        time.sleep(max(0.0, next_send - time.monotonic()))

    if conn is not None:
        write_labels(conn, pending)
        conn.close()

    flagged_share = flagged / accepted if accepted else 0.0
    print(
        f"Done: {accepted} accepted, {rejected} rejected (422), {failed} failed. "
        f"{flagged_share:.1%} of accepted orders flagged as high risk."
    )
    if not args.no_labels:
        print(f"Labels written to Postgres for the {accepted} accepted orders.")
    return 0 if accepted else 1


if __name__ == "__main__":
    sys.exit(main())
