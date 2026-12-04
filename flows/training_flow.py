"""Training pipeline as a Prefect flow: ingest, validate, split, cross-validate, register.

Reproduces the INSY 674 model selection (locked decision 5): the B1 baseline and the three
tuned candidates are scored with the same time-series CV, each logged as its own MLflow run,
and the winner is registered as olist-late-delivery with the alias champion.

Run locally:  python flows/training_flow.py
"""

import json
import os

import matplotlib
import mlflow
import numpy as np
import pandas as pd
import skops.io as sio
from mlflow import MlflowClient
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from prefect import flow, get_run_logger, task
from prefect.runtime import flow_run
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from olist_mlops import config
from olist_mlops.data import time_split
from olist_mlops.evaluation import cv_splitter, recall_at_budget, scorers
from olist_mlops.features import make_preprocess
from olist_mlops.ingest import build_orders
from olist_mlops.schema import COLUMN_SPECS, INPUT_COLUMNS

matplotlib.use("Agg")  # plots are saved to MLflow, never shown
import matplotlib.pyplot as plt  # noqa: E402

EXPERIMENT = "olist-late-delivery"
MODEL_NAME = "olist-late-delivery"
ALIAS = "champion"
BASELINE = "b1_baseline"
REFERENCE = "logistic_regression"
RS = config.RANDOM_STATE

# Brazil's 5 official regions, used to check that flagging works as well in every part of the
# country (Fairness deck: metrics per group).
REGIONS = {
    "North": ["AC", "AM", "AP", "PA", "RO", "RR", "TO"],
    "Northeast": ["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"],
    "Center-West": ["DF", "GO", "MS", "MT"],
    "Southeast": ["ES", "MG", "RJ", "SP"],
    "South": ["PR", "RS", "SC"],
}
STATE_TO_REGION = {state: region for region, states in REGIONS.items() for state in states}

# Hyperopt search space around the 674 logistic regression (AutoML deck): the strength of the
# L1 penalty and the cut-off below which a category is grouped as rare.
SWEEP_SPACE = {
    "C": hp.loguniform("C", np.log(1e-3), np.log(10)),
    "min_frequency": hp.choice("min_frequency", [5, 10, 20, 50, 100, 200]),
}

# A retrain of the champion's own model is compared with the champion on the newest live
# orders that arrived after the champion was registered: the newest CHECK_SHARE of them are held
# out of the new fit, so neither model has trained on them, and the retrain still learns from
# the rest. With fewer than MIN_CHECK_ORDERS held out, the Apr to Jul 2018 holdout is used.
CHECK_SHARE = 0.3
MIN_CHECK_ORDERS = 300

# The latest prediction for each live order that already has its true outcome. The API logs
# predictions (with the 19 inputs as JSON) and the simulator writes labels (db/init.sql).
LABELLED_ORDERS_SQL = """
    SELECT DISTINCT ON (p.order_id) p.order_id, p.created_at, p.features, l.is_late
    FROM predictions AS p
    JOIN labels AS l USING (order_id)
    ORDER BY p.order_id, p.created_at DESC
"""


# ---------------------------------------------------------------- candidates (decision 5)
def make_candidates() -> dict[str, Pipeline]:
    """The four models of 674 section 5, with the settings the tuning selected there."""
    b1_pre = ColumnTransformer(
        [
            (
                "days",
                Pipeline(
                    [
                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("scale", StandardScaler()),
                    ]
                ),
                ["promised_days_from_approval"],
            ),
            (
                "state",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100),
                ["customer_state"],
            ),
        ],
        sparse_threshold=0,
    )
    return {
        # B1: the two most obvious signals. Every model has to beat it.
        BASELINE: Pipeline(
            [("pre", b1_pre), ("clf", LogisticRegression(max_iter=1000, random_state=RS))]
        ),
        # l1_ratio=1 is the scikit-learn 1.9 spelling of penalty="l1" (decision 2).
        REFERENCE: Pipeline(
            [
                ("pre", make_preprocess(min_frequency=20)),
                (
                    "clf",
                    LogisticRegression(
                        C=0.15728326259078687,
                        l1_ratio=1,
                        solver="liblinear",
                        max_iter=5000,
                        random_state=RS,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("pre", make_preprocess(min_frequency=100)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=18,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RS,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("pre", make_preprocess(min_frequency=100)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.01351182947645082,
                        max_iter=395,
                        max_leaf_nodes=27,
                        min_samples_leaf=227,
                        l2_regularization=4.86964094152089,
                        max_features=0.4371880036934016,
                        early_stopping=False,
                        random_state=RS,
                    ),
                ),
            ]
        ),
    }


def passes_rule(challenger_folds: np.ndarray, reference_folds: np.ndarray) -> bool:
    """674 champion rule: better on at least 4 of 5 folds, and mean gain above one SE.

    Paired by fold, so a hard fold counts against both models equally.
    """
    gain = np.asarray(challenger_folds) - np.asarray(reference_folds)
    se = gain.std(ddof=1) / np.sqrt(len(gain))
    return bool((gain > 0).sum() >= 4 and gain.mean() > se)


def cv_scores(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Per-fold PR-AUC, lift and recall, with the same folds for every model."""
    cv = cv_splitter()
    res = cross_validate(model, X, y, cv=cv, scoring=scorers(), n_jobs=1)
    val_rate = np.array([y.iloc[va].mean() for _, va in cv.split(X)])
    folds = pd.DataFrame({k.removeprefix("test_"): v for k, v in res.items() if "test_" in k})
    # Lift divides by each fold's own late rate, which moves a lot over time (D8).
    folds["lift"] = folds["pr_auc"] / val_rate
    folds.index = pd.RangeIndex(1, len(folds) + 1, name="fold")
    return folds


def make_logistic_regression(C: float, min_frequency: int) -> Pipeline:
    """The 674 logistic regression with a given penalty strength and rare-category cut-off."""
    return Pipeline(
        [
            ("pre", make_preprocess(min_frequency=int(min_frequency))),
            (
                "clf",
                LogisticRegression(
                    C=C, l1_ratio=1, solver="liblinear", max_iter=5000, random_state=RS
                ),
            ),
        ]
    )


def recall_by_region(
    states: pd.Series, y_true: pd.Series, scores: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Share of each region's late orders that the champion flags at the deployed cut-off."""
    frame = pd.DataFrame(
        {
            "region": states.map(STATE_TO_REGION).to_numpy(),
            "late": np.asarray(y_true).astype(bool),
            "flagged": np.asarray(scores) >= threshold,
        }
    )
    rows = []
    for region, part in frame.groupby("region", sort=False):
        late = part["late"]
        rows.append(
            {
                "region": region,
                "orders": len(part),
                "late_orders": int(late.sum()),
                "flag_rate": float(part["flagged"].mean()),
                "recall_top10": float(part.loc[late, "flagged"].mean()) if late.any() else np.nan,
            }
        )
    order = list(REGIONS)
    return pd.DataFrame(rows).set_index("region").reindex(order).dropna(how="all").reset_index()


def importance_figure(importance) -> plt.Figure:
    """Horizontal bar chart of the drop in PR-AUC when each input is shuffled."""
    table = pd.DataFrame(
        {
            "feature": INPUT_COLUMNS,
            "mean": importance.importances_mean,
            "std": importance.importances_std,
        }
    ).sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(table["feature"], table["mean"], xerr=table["std"], color="#4C72B0")
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Drop in PR-AUC when the input is shuffled (Apr to Jul 2018 holdout)")
    ax.set_title("Permutation importance of the champion")
    fig.tight_layout()
    return fig


def labelled_orders_from_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Turn joined prediction and label rows into training rows (id, time, 19 inputs, target)."""
    columns = ["order_id", "order_purchase_timestamp", *INPUT_COLUMNS, config.TARGET, "is_live"]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    features = [json.loads(f) if isinstance(f, str) else f for f in rows["features"]]
    out = pd.DataFrame(features, index=rows.index).reindex(columns=INPUT_COLUMNS)
    for col, spec in COLUMN_SPECS.items():
        if spec.kind == "numeric":
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["order_id"] = rows["order_id"].astype(str)
    # Live orders carry the time they were scored, which keeps them after the 2017-18 history.
    scored_at = pd.to_datetime(rows["created_at"], utc=True).dt.tz_localize(None)
    out["order_purchase_timestamp"] = scored_at
    out[config.TARGET] = rows["is_late"].astype(int)
    out["is_live"] = True
    return out[columns]


def add_labelled_orders(
    train: pd.DataFrame, test: pd.DataFrame, labelled: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append labelled live orders to the training data and drop them from the holdout.

    The simulator replays the Apr to Jul 2018 orders, so without the drop an order could be
    trained on and then scored again in the holdout check. An order that is also in the history
    is kept once, as its live row, so no order is trained on twice.
    """
    train = train.assign(is_live=False)
    if labelled.empty:
        return train, test
    test = test[~test["order_id"].isin(labelled["order_id"])]
    history = train[~train["order_id"].isin(labelled["order_id"])]
    train = pd.concat([history, labelled], ignore_index=True)
    train = train.sort_values("order_purchase_timestamp", kind="stable").reset_index(drop=True)
    return train, test


def final_fit_rows(train: pd.DataFrame) -> pd.DataFrame:
    """Rows for the final fit: history minus its last CV_GAP orders, plus every live order.

    The last CV_GAP historical orders had no known outcome on 1 Apr 2018 (D6). Live orders only
    reach the data once labelled, so all of them are kept.
    """
    live = train["is_live"].astype(bool) if "is_live" in train else pd.Series(False, train.index)
    history = train[~live]
    return pd.concat([history.iloc[: len(history) - config.CV_GAP], train[live]])


def champion_version(client: MlflowClient) -> ModelVersion | None:
    """The version that has the alias champion, or None when there is none yet.

    Only "the model or the alias does not exist" means no champion. Any other MLflow error
    (the server restarting, a timeout) is raised, so it can never look like an empty registry
    and hand the alias to a model that was not checked.
    """
    try:
        registered = client.get_registered_model(MODEL_NAME)
    except MlflowException as err:
        if err.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise
    if ALIAS not in registered.aliases:
        return None
    return client.get_model_version(MODEL_NAME, str(registered.aliases[ALIAS]))


def fresh_orders(train: pd.DataFrame, current: ModelVersion) -> pd.DataFrame:
    """Live orders scored after the champion was registered, so the champion never saw them."""
    if "is_live" not in train:
        return train.iloc[:0]
    registered_at = pd.to_datetime(current.creation_timestamp, unit="ms")
    live = train["is_live"].astype(bool)
    return train[live & (train["order_purchase_timestamp"] > registered_at)]


def comparison_orders(
    train: pd.DataFrame, test: pd.DataFrame, current: ModelVersion
) -> tuple[pd.DataFrame, str]:
    """Orders that neither the champion nor its retrain has trained on, and where they come from.

    The newest live orders show how both models do on today's traffic, which is what a drift
    retrain is meant to improve. With too few of them, the Apr to Jul 2018 holdout is used.
    """
    fresh = fresh_orders(train, current).sort_values("order_purchase_timestamp", kind="stable")
    newest = fresh.tail(int(len(fresh) * CHECK_SHARE))
    if len(newest) >= MIN_CHECK_ORDERS and newest[config.TARGET].nunique() == 2:
        return newest, "newest_live_orders"
    return test, "holdout_2018"


def should_promote(
    winner: dict,
    current: ModelVersion | None,
    train: pd.DataFrame,
    new_pr_auc: float | None = None,
    champion_pr_auc: float | None = None,
) -> bool:
    """Decide whether the new version takes the champion alias.

    - No champion yet: the winner becomes it.
    - Same candidate as the champion, retrained on newer data: the same settings would score
      the same on the same folds, so the CV rule cannot tell them apart. Instead both fitted
      models are scored on orders neither has trained on, and the retrain takes the alias only
      if its PR-AUC there is at least the champion's. Newer data alone is not enough.
    - A different candidate: it must pass the 674 rule against the champion, re-scored on the
      same data and folds so the comparison is fair.
    """
    if current is None:
        return True
    if current.tags.get("candidate") == winner["name"]:
        return new_pr_auc >= champion_pr_auc
    old = clone(mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{current.version}"))
    old_folds = cv_scores(old, train[INPUT_COLUMNS], train[config.TARGET])["pr_auc"]
    return passes_rule(winner["folds"]["pr_auc"], old_folds)


# ---------------------------------------------------------------- tasks
@task
def ingest() -> pd.DataFrame:
    """One row per order, built from the committed raw tables, no notebook involved."""
    return build_orders()


@task
def validate(orders: pd.DataFrame) -> pd.DataFrame:
    """Stop the flow before training if the data breaks the shared schema."""
    missing = [c for c in INPUT_COLUMNS + [config.TARGET] if c not in orders.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if orders[config.TARGET].isna().any() or not orders[config.TARGET].isin([0, 1]).all():
        raise ValueError(f"{config.TARGET} must be 0 or 1 on every row.")
    for col, spec in COLUMN_SPECS.items():
        values = orders[col]
        if not spec.nullable and values.isna().any():
            raise ValueError(f"{col} has missing values but is not nullable.")
        if spec.kind == "numeric":
            outside = values.notna() & ~values.between(spec.min, spec.max)
            if outside.any():
                raise ValueError(f"{col} has {int(outside.sum())} values outside its range.")
        elif spec.allowed is not None:
            unknown = set(values.dropna()) - set(spec.allowed)
            if unknown:
                raise ValueError(f"{col} has unknown values: {sorted(unknown)}")
    return orders


@task
def split(orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on purchases before 1 Apr 2018. Later orders are serving traffic, never trained on."""
    orders = orders.sort_values("order_purchase_timestamp", kind="stable")
    return time_split(orders.reset_index(drop=True))


@task
def load_labelled_orders() -> pd.DataFrame:
    """Read the live orders whose outcome is known from Postgres (the retrain trigger's data)."""
    import psycopg2  # only the retrain needs a database driver

    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    )
    try:
        with conn.cursor() as cursor:
            cursor.execute(LABELLED_ORDERS_SQL)
            names = [d[0] for d in cursor.description]
            rows = pd.DataFrame(cursor.fetchall(), columns=names)
    finally:
        conn.close()
    get_run_logger().info("Loaded %d labelled live orders.", len(rows))
    return labelled_orders_from_rows(rows)


@task
def extend_training_data(
    train: pd.DataFrame, test: pd.DataFrame, labelled: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add the labelled live orders to training, so a retrain learns from the drifted traffic."""
    return add_labelled_orders(train, test, labelled)


@task
def evaluate_candidate(name: str, model: Pipeline, train: pd.DataFrame, flow_run: str) -> dict:
    """Cross-validate one candidate and log it as its own MLflow run."""
    X, y = train[INPUT_COLUMNS], train[config.TARGET]
    folds = cv_scores(model, X, y)
    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tags({"candidate": name, "prefect_flow_run": flow_run})
        mlflow.log_params(
            {f"clf__{k}": v for k, v in model.named_steps["clf"].get_params().items()}
            | {"n_train_orders": len(X), "cv_splits": config.N_CV_SPLITS, "cv_gap": config.CV_GAP}
        )
        mean, std = folds.mean(), folds.std()
        for metric in ["pr_auc", "lift", "recall_top10", "roc_auc", "recall_top5", "recall_top20"]:
            mlflow.log_metric(f"cv_{metric}", mean[metric])
            mlflow.log_metric(f"cv_{metric}_std", std[metric])
        for fold, value in folds["pr_auc"].items():
            mlflow.log_metric("fold_pr_auc", value, step=fold)
        mlflow.log_table(folds.reset_index(), artifact_file="cv_folds.json")
    return {"name": name, "run_id": run.info.run_id, "folds": folds}


@task
def hyperopt_sweep(train: pd.DataFrame, trials: int, flow_run: str) -> dict:
    """Search C and the rare-category cut-off with Hyperopt, one nested MLflow run per trial."""
    X, y = train[INPUT_COLUMNS], train[config.TARGET]
    with mlflow.start_run(run_name="hyperopt_logistic_regression") as parent:
        mlflow.set_tags({"candidate": "hyperopt_sweep", "prefect_flow_run": flow_run})
        mlflow.log_params({"max_evals": trials, "algo": "tpe", "n_train_orders": len(X)})

        def objective(params: dict) -> dict:
            folds = cv_scores(make_logistic_regression(**params), X, y)
            with mlflow.start_run(run_name="trial", nested=True):
                mlflow.log_params(params)
                for metric in ["pr_auc", "lift", "recall_top10"]:
                    mlflow.log_metric(f"cv_{metric}", folds[metric].mean())
            return {"loss": -folds["pr_auc"].mean(), "status": STATUS_OK}

        history = Trials()
        best = fmin(
            objective,
            SWEEP_SPACE,
            algo=tpe.suggest,
            max_evals=trials,
            trials=history,
            rstate=np.random.default_rng(RS),
            show_progressbar=False,
        )
        best_params = {
            "C": float(best["C"]),
            "min_frequency": [5, 10, 20, 50, 100, 200][best["min_frequency"]],
        }
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_cv_pr_auc", -min(history.losses()))
    get_run_logger().info("Hyperopt best %s, CV PR-AUC %.4f", best_params, -min(history.losses()))
    return {"run_id": parent.info.run_id, **best_params}


@task
def select_champion(results: list[dict]) -> dict:
    """Apply decision 5: beat B1, and replace logistic regression only by passing the rule."""
    logger = get_run_logger()
    by_name = {r["name"]: r for r in results}
    b1 = by_name[BASELINE]["folds"]["pr_auc"].mean()
    eligible = {
        n: r for n, r in by_name.items() if n != BASELINE and r["folds"]["pr_auc"].mean() > b1
    }
    if REFERENCE not in eligible:
        raise RuntimeError("Logistic regression does not beat B1; something changed in the data.")
    ref = eligible[REFERENCE]["folds"]["pr_auc"]
    challengers = [
        r for n, r in eligible.items() if n != REFERENCE and passes_rule(r["folds"]["pr_auc"], ref)
    ]
    winner = max(
        challengers, key=lambda r: r["folds"]["pr_auc"].mean(), default=eligible[REFERENCE]
    )
    logger.info("B1 CV PR-AUC %.4f. Winner: %s", b1, winner["name"])
    return winner


@task
def fit_and_register(
    winner: dict, candidates: dict[str, Pipeline], train: pd.DataFrame, test: pd.DataFrame
) -> str:
    """Refit the winner, register it, and move the alias only if it beats the current champion."""
    logger = get_run_logger()
    client = MlflowClient()
    current = champion_version(client)
    fit = final_fit_rows(train)

    retrain_of_champion = current is not None and current.tags.get("candidate") == winner["name"]
    if retrain_of_champion:
        # Keep the comparison orders out of the new fit, so the check is fair to the champion.
        check, check_source = comparison_orders(train, test, current)
        if check_source == "newest_live_orders":
            fit = fit.drop(index=check.index)
    model = clone(candidates[winner["name"]]).fit(fit[INPUT_COLUMNS], fit[config.TARGET])

    train_scores = model.predict_proba(fit[INPUT_COLUMNS])[:, 1]
    # The API flags an order when its score is above this: the riskiest 10% of training orders.
    flag_threshold = float(np.quantile(train_scores, 1 - config.FLAG_BUDGET))
    y_test, s_test = test[config.TARGET], model.predict_proba(test[INPUT_COLUMNS])[:, 1]

    with mlflow.start_run(run_id=winner["run_id"]):
        mlflow.log_metric("flag_threshold", flag_threshold)
        # Apr to Jul 2018 is never trained on, so this is an honest one-off check.
        mlflow.log_metric("holdout_pr_auc", average_precision_score(y_test, s_test))
        mlflow.log_metric("holdout_lift", average_precision_score(y_test, s_test) / y_test.mean())
        mlflow.log_metric("holdout_recall_top10", recall_at_budget(y_test, s_test))

        # Fairness: does flagging catch late orders equally well in every region?
        fairness = recall_by_region(test["customer_state"], y_test, s_test, flag_threshold)
        mlflow.log_table(fairness, artifact_file="fairness_by_region.json")
        for row in fairness.itertuples():
            slug = row.region.lower().replace("-", "_")
            mlflow.log_metric(f"holdout_recall_top10_{slug}", row.recall_top10)

        # Explainability: how much PR-AUC is lost when each input is shuffled.
        importance = permutation_importance(
            model,
            test[INPUT_COLUMNS],
            y_test,
            scoring="average_precision",
            n_repeats=5,
            random_state=RS,
        )
        mlflow.log_figure(importance_figure(importance), "permutation_importance.png")
        plt.close("all")
        mlflow.log_table(
            pd.DataFrame(
                {
                    "feature": INPUT_COLUMNS,
                    "importance_mean": importance.importances_mean,
                    "importance_std": importance.importances_std,
                }
            ),
            artifact_file="permutation_importance.json",
        )
        new_pr_auc = champion_pr_auc = None
        if retrain_of_champion:
            champion = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{current.version}")
            X_check, y_check = check[INPUT_COLUMNS], check[config.TARGET]
            new_pr_auc = average_precision_score(y_check, model.predict_proba(X_check)[:, 1])
            champion_pr_auc = average_precision_score(
                y_check, champion.predict_proba(X_check)[:, 1]
            )
            mlflow.log_metrics(
                {
                    "promotion_check_pr_auc": new_pr_auc,
                    "promotion_check_champion_pr_auc": champion_pr_auc,
                    "promotion_check_orders": len(check),
                }
            )
            mlflow.set_tag("promotion_check_orders_source", check_source)
        example = fit[INPUT_COLUMNS].head(5)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=MODEL_NAME,
            signature=infer_signature(example, model.predict_proba(example)),
            input_example=example,
            # MLflow 3 saves with skops, which only loads types listed here. We list the types
            # of the model we just trained, so nothing else can be smuggled into the file.
            skops_trusted_types=sio.get_untrusted_types(data=sio.dumps(model)),
        )
    version = str(info.registered_model_version)

    # Records which candidate this version is, so a later retrain knows what it replaces.
    client.set_model_version_tag(MODEL_NAME, version, "candidate", winner["name"])
    promote = should_promote(winner, current, train, new_pr_auc, champion_pr_auc)
    if promote:
        client.set_registered_model_alias(MODEL_NAME, ALIAS, version)
    logger.info(
        "Registered version %s; champion alias %s.", version, "moved" if promote else "kept"
    )
    return version


# ---------------------------------------------------------------- flow
@flow(name="training-flow")
def training_flow(use_labels: bool = False, hyperopt_trials: int = 30) -> str:
    """Train the four candidates, log them to MLflow and register the champion.

    use_labels: also train on the live orders that already have a true label. The retrain
    deployment sets it, so a drift-triggered retrain learns from the new traffic.
    hyperopt_trials: size of the Hyperopt sweep over the logistic regression (0 skips it, which
    keeps a drift-triggered retrain fast).
    """
    mlflow.set_experiment(EXPERIMENT)
    orders = validate(ingest())
    train, test = split(orders)
    if use_labels:
        train, test = extend_training_data(train, test, validate(load_labelled_orders()))
    candidates = make_candidates()
    results = [
        evaluate_candidate(name, model, train, flow_run.get_id() or "local")
        for name, model in candidates.items()
    ]
    if hyperopt_trials > 0:
        hyperopt_sweep(train, hyperopt_trials, flow_run.get_id() or "local")
    winner = select_champion(results)
    return fit_and_register(winner, candidates, train, test)


if __name__ == "__main__":
    os.environ.setdefault("MLFLOW_TRACKING_URI", "http://localhost:5001")
    training_flow()
