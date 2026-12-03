# Olist late-delivery risk: an end-to-end MLOps system

INSY 684, McGill MMA, Fall 2026. This project takes our INSY 674 model, which flags Olist orders likely to arrive late at the moment they are approved, and runs it as a production system on a laptop: an orchestrated training pipeline, experiment tracking and a model registry, a model API with a web frontend, and monitoring that detects drift and triggers retraining. One `docker compose up` starts everything.

| Member | GitHub | Owns |
| --- | --- | --- |
| Jay Malhotra | [@JustJay7](https://github.com/JustJay7) | Platform, CI/CD, integration |
| Mia Scalabrin | [@MiaMakarov](https://github.com/MiaMakarov) | Data ingestion and features |
| Tasnim Hassan | [@tasnimrh](https://github.com/tasnimrh) | Training flow and MLflow |
| Fidan Shiraliyeva | [@shiraliyeva](https://github.com/shiraliyeva) | Model API and Prometheus |
| Peace Isaac | [@LoluPH](https://github.com/LoluPH) | Frontend and Grafana |
| Hasan Malik | [@Hasan8036](https://github.com/Hasan8036) | Traffic simulator and drift |
| Jingyu Wu | [@Jing-yu-Wu](https://github.com/Jing-yu-Wu) | Monitoring and retraining trigger |

## 1. Problem

> TODO (Hasan): the problem from our 674 framing: who uses the model, what it predicts, why accuracy is the wrong metric, and what the ops team does with the top 10%.

## 2. Architecture

```mermaid
flowchart LR
  raw[(Olist raw CSVs)] -->|ingest + validate| train[Training flow - Prefect]
  prefect[Prefect server] -.->|runs| train
  prefect -.->|runs every 2 min| mon[Monitoring flow - Evidently]
  train -->|params, metrics, model| mlflow[MLflow tracking + registry]
  mlflow -->|run records| pg[(PostgreSQL)]
  mlflow -->|champion model| api[Model API - FastAPI]
  user((User)) --> fe[Frontend - Flask]
  fe -->|POST /predict| api
  sim[Traffic simulator - drift switch] -->|POST /predict| api
  sim -->|true labels| pg
  api -->|log prediction| pg
  prom[Prometheus] -->|scrape /metrics| api
  mon -->|read predictions + labels| pg
  mon -->|drift + performance metrics| pg
  mon -->|drift above threshold| train
  prom --> graf[Grafana dashboards + alerts]
  pg --> graf
```

A user's order goes from the frontend to the model API. The simulator posts unseen orders to the same endpoint and writes their true labels to Postgres. The API logs every prediction, the monitoring flow measures drift and performance from those logs, and when drift crosses the threshold it starts the training flow again.

## 3. Run it locally

Needs Docker Desktop (no Docker account required) and Git.

```bash
git clone https://github.com/JustJay7/olist-late-delivery-mlops.git
cd olist-late-delivery-mlops
cp .env.example .env
docker compose up --build
```

On the first start the pipeline trains and registers a model before the API can answer, which takes a few minutes. Then:

| What | Where |
| --- | --- |
| Frontend | http://localhost:8080 |
| Model API docs | http://localhost:8000/docs |
| MLflow | http://localhost:5001 |
| Prefect | http://localhost:4200 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

Send traffic, then switch on drift:

```bash
docker compose run --rm simulator
docker compose run --rm simulator --drift
```

Stop everything with `docker compose down`, or `docker compose down -v` to also delete the stored data and models.

## 4. Tools

| Tool | What it does here |
| --- | --- |
| docker compose | Starts and stops all 9 services with one command |
| Prefect | Runs training and monitoring as flows, on a schedule or on demand |
| MLflow | Tracks every training run and holds the registered `champion` model |
| FastAPI | Serves the champion model at `/predict`, in its own container |
| Flask | The web form users fill in, in its own container, calling the API |
| Simulator (Python script) | Replays unseen 2018 orders as live traffic, with a switch that injects drift |
| Evidently | Measures data drift and model performance from logged predictions |
| PostgreSQL | Stores predictions, true labels, Evidently metrics and MLflow's run records |
| Prometheus | Collects the API's request count, latency and errors from `/metrics` |
| Grafana | Dashboards and alerts over Prometheus and Postgres, saved as code |
| GitHub Actions | CI runs lint and tests on every push and PR; CD publishes the images to GitHub Container Registry on merge |

## 5. Data

**Source.** We use the public [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). It has about 100,000 orders from Olist's marketplace in Brazil (2016–2018) in 9 tables. The raw tables are committed gzipped in `data/raw/`. Everything else is built from them by code. A fresh clone always gets the same data, and nothing depends on a CSV made by hand.

**Code.** The data layer is in `src/olist_mlops/`. The training flow, the API, the frontend and the simulator all import it, so they follow the same data rules.

| File | What it does |
|---|---|
| `config.py` | Paths, key dates, the 10% flag budget and the random seed |
| `data.py` | Reads the raw orders, defines "late", filters the population and splits by date |
| `integration.py` | Joins the order features to the population and blocks columns that leak the outcome |
| `evaluation.py` | The metrics and the time-series CV |
| `ingest.py` | Builds the 85,371 orders in memory and writes the reference files |
| `schema.py` | The 19 model inputs and their allowed values |
| `features.py` | Preprocessing, input checks and the form-to-inputs function |

**How the data is built (`ingest.py`).** In 674 the merge script was a notebook step that saved a CSV. Now the training flow calls it as code on every run:

1. **Join:** `build_order_table()` joins the order, customer, item, product, seller and category tables into one row per order.
2. **Location:** `zip_centroids()` finds the median location of each zip prefix. `haversine_km()` uses it to get the seller-to-customer distance.
3. **Features:** the 674 approval-time features are computed for each order. These include basket totals, weight, distance and the main product category.
4. **Population:** `build_orders()` applies the population rules below and returns the 85,371 orders in time order.

**How the data is checked and prepared (`features.py`).**

- **`validate()`** checks every input against `schema.py`. If a value is missing, out of range or not a valid state, it stops with an error that names the column. The training flow checks its data against the same schema before training. The API builds its input checks from the same schema, so training data and live requests follow one set of rules.
- **`make_preprocess()`** is the 674 preprocessing, unchanged. The same steps run in training and in the served model.
- **`single_item_order()`** turns the frontend's one-item form into the 19 inputs. It works out the distance from the zip lookup and sets the item count to 1. The form has no approval time, so it uses the training median of 0.3 hours. The weekday and hour use Brazil time because the training data is in Brazil time and the containers run on UTC. It rejects a price of 0 and runs `validate()` before returning.

**Population funnel.** These filters in `data.build_population()` are kept from 674:

| Step | Orders left |
|---|---|
| Raw orders | 99,441 |
| Status is delivered | 96,478 |
| Has approval and delivery dates | 96,456 |
| Delivered after it was bought | 96,456 |
| Bought in 2017 or later (2016 has very few orders) | 96,189 |
| Promised by 1 Aug 2018 (censoring rule) | **85,371** |

5,986 of the 85,371 orders (7.0%) are late. An order counts as late (`is_late = 1`) if it arrived on a later day than the customer was promised.

**Censoring rule.** Recorded deliveries stop after 30 Aug 2018 (the raw orders go on until October, but almost no deliveries are logged after that date). Orders promised for the last weeks of August might not have arrived yet. A late one would look undelivered and get filtered out, which would make the late rate too low. So we only keep orders promised at least 30 days before 31 Aug 2018.

**Time split.** We train on older orders and hold out newer ones:

| Set | Bought | Orders | Late |
|---|---|---|---|
| Training | 5 Jan 2017 – 31 Mar 2018 | 64,038 | 8.0% |
| Held out | 1 Apr – 27 Jul 2018 | 21,333 | 4.1% |

**Serving baseline vs replayed orders.** The 21,333 held-out orders are never used for training. `ingest.split_serving()` splits them once (seed 42):

- **5,000 orders** go to `data/reference/serving_baseline.parquet`. Evidently compares live traffic against them to detect drift.
- **16,333 orders** are sent to the API by the traffic simulator as live requests.

Both groups come from the same months. Normal traffic shouldn't show drift, so only the simulator's drift mode should trigger it.

**Other committed files.** `data/reference/zip_lookup.parquet` holds the location of each of the 19,015 zip prefixes. `single_item_order()` uses it for distance. `data/sample/orders_sample.parquet` holds 500 training orders so the CI tests can run without the full dataset. You can rebuild all three parquet files with `python -m olist_mlops.ingest`. Tests check that the committed baseline still matches the split.

## 6. Training and experiment tracking

`flows/training_flow.py` turns the INSY 674 notebooks into one Prefect flow. Each step is a Prefect task, so every run is recorded in the Prefect UI and a failed step stops the flow in a visible place.

1. **Ingest:** `build_orders()` builds the 85,371-order table from the committed raw Olist tables.
2. **Validate:** every model input is checked against `schema.py` (columns, ranges, allowed states). Bad data stops the flow before any training.
3. **Split:** orders bought before 1 Apr 2018 are the training set. Later orders are kept as serving traffic and are never trained on.
4. **Evaluate:** the 4 candidates from 674 are scored with the same 5-fold time-series CV. Each one is logged as its own MLflow run with its parameters and the mean and standard deviation of `cv_pr_auc`, `cv_lift` and `cv_recall_top10`.
5. **Select:** the 674 champion rule. Every model must beat the B1 baseline, and a more complex model replaces logistic regression only if it is better on at least 4 of the 5 folds and its mean gain is larger than one standard error.
6. **Register:** the winner is refit without the last 2,000 training orders (their outcomes were not yet known on 1 Apr), logged with its `flag_threshold` (the score above which an order is in the riskiest 10%), registered as `olist-late-delivery` and given the alias `champion`. On a later run the alias only moves if the new model passes the same rule against the current champion.

**Results** (5-fold time-series CV, mean over folds):

| Model | PR-AUC | Lift | Recall in top 10% |
|---|---|---|---|
| Logistic regression (L1, C=0.157) | **0.168** | **1.98** | **23.7%** |
| Random forest | 0.161 | 1.81 | 21.2% |
| HistGradientBoosting | 0.157 | 1.79 | 20.7% |
| B1 baseline (promised days and state) | 0.150 | 1.76 | 20.1% |

Logistic regression is the champion. Both tree models beat it on only 1 of the 5 folds, so the rule keeps the simpler and more stable model. The numbers match INSY 674 exactly, which confirms that moving the notebooks into a pipeline changed nothing.

To run it: start MLflow and Prefect (section 3), then `python flows/training_flow.py`.

![MLflow: the 4 candidate runs sorted by CV PR-AUC](docs/images/mlflow_runs.png)

![MLflow registry: olist-late-delivery version 1 with alias champion](docs/images/mlflow_registry.png)

![Prefect: the training flow run and its 9 tasks](docs/images/prefect_flow.png)

> Next in this section: the 30-trial Hyperopt sweep, recall in the top 10% for each Brazilian region (fairness) and the permutation importance plot.

## 7. Model API

> TODO (Fidan): endpoints, an example request and response, input validation, how the champion is reloaded.

## 8. Frontend

> TODO (Peace): what the form asks for, a screenshot of a prediction and of a validation error.

## 9. Monitoring and drift
### Training-serving skew and live data drift

We distinguish between training-serving skew and ongoing data drift:

Training-serving skew compares the historical training dataset with the serving baseline. It is a one-off diagnostic and does not trigger retraining.
Live data drift compares the latest 500 predictions with the fixed serving baseline of 5,000 orders to identify changes in the production input distribution.

The monitoring flow uses Evidently 0.7.23 to evaluate all 19 model inputs defined in the shared schema. Numerical features are evaluated using the Kolmogorov–Smirnov test, while categorical features are evaluated using the Chi-squared test, both at a significance level of 0.05.

The drift share is calculated as the number of features with detected drift divided by 19.

### Monitoring results

| Scenario | Reference size | Current size | Drifted features | Drift share |
|---|---:|---:|---:|---:|
| Normal sample | 5,000 | 500 | 0/19 | 0.00% |
| Synthetic drift injection | 5,000 | 500 | 7/19 | 36.84% |
| Training-serving skew | 64,038 | 5,000 | 15/19 | 78.95% |

The normal and synthetic drift results were obtained through controlled local tests using a fixed random seed. End-to-end simulator results are subject to integration testing.

The relatively high training-serving skew reflects differences between historical periods and the sensitivity of statistical tests to large sample sizes. Statistical significance does not necessarily imply material performance deterioration.

The full [Training-Serving Skew Report](docs/training_serving_skew.html) can be reproduced by running:

```bash
python -m scripts.training_serving_skew
```

### Model performance monitoring

Recent predictions are joined with their available ground-truth labels using `order_id`. When at least 200 labelled predictions are available, the monitoring flow calculates: PR-AUC (Average Precision).And Recall at the top 10% risk budget, using the shared evaluation function.

Performance metrics are stored in `performance_metrics`, while feature drift results are stored in `drift_metrics`. Both tables provide data to the Grafana dashboard.

### Automated retraining

The pipeline is configured to execute `monitoring_flow` every two minutes through Prefect. When the detected drift share reaches or exceeds `DRIFT_THRESHOLD` (default 0.25), the monitoring flow requests the `training-flow/retrain` deployment.

A 15-minute cooldown prevents frequent retraining requests. The training pipeline also limits concurrent retraining runs and applies its model promotion criteria before replacing the champion model.

The retraining interface and cooldown logic have been tested locally using mocked deployment calls.

### Validation

Nine monitoring unit tests cover reference data loading, feature conversion, empty predictions, normal and injected drift, performance metrics, insufficient labels, retraining calls, and cooldown decisions.

```bash
python -m pytest tests/unit/test_monitoring.py -v
```

All nine tests passed locally.
>
> TODO (Hasan): the drift scenario and how to reproduce it.
>
> TODO (Peace): dashboard screenshots under normal traffic and after drift, the alert firing, and the retrain run in Prefect.

## 10. CI/CD

> TODO (Jay): the CI and CD workflows, branch rules, and where the images are published.

## 11. Tests
> TODO (everyone): one line per test file: what it checks and why it matters.

- `test_data.py`: the late definition and population rules, and that the raw data gives exactly 85,371 orders and the 64,038 / 21,333 split.
- `test_ingest.py`: `build_orders()` rebuilds the 674 dataset (85,371 orders, 5,986 late) in time order, and the distance formula is right.
- `test_integration.py`: the feature join keeps every order and its label, and fails if orders are missing.
- `test_evaluation.py`: recall in the top 10% counts only the flagged orders, and the scorers work in cross-validation.
- `test_features.py`: the schema has the 19 inputs, every input gets a preprocessing step, nothing is left empty after preprocessing, unseen categories don't crash, `purchase_month` is dropped and states are limited to Brazil.
- `test_reference_data.py`: the 5,000 / 16,333 split has no overlap, the committed baseline matches it, the CI sample has 500 orders with both classes, and each zip prefix appears once.
- `test_validation.py`: all 85,371 orders pass `validate()`; a missing column, out-of-range value, unknown state, empty price or price of 0 is rejected with the column named; the form builds the expected inputs in Brazil time.

## 12. How we worked

One feature branch per change, named `feature/your-task` (or `fix/`, `test/`, `docs/`). Every change goes through a pull request that a teammate reviews with real comments, CI must pass before merging, and merges use merge commits, never squash. Secrets live only in `.env` locally and in GitHub Actions secrets.
