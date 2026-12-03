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

The FastAPI service in `services/api/` serves the registered MLflow champion and predicts the probability of an order arriving late using information available at order approval. Both the frontend and the traffic simulator send requests to the same API, so all live predictions follow the same validation, preprocessing and logging rules.

**Code.**

| File | What it does |
|---|---|
| `main.py` | Defines the endpoints, manages model loading and refresh, generates predictions and handles errors |
| `schemas.py` | Builds the Pydantic request schema from the shared feature definitions |
| `model_loader.py` | Loads the MLflow champion, its version and its classification threshold |
| `database.py` | Connects to PostgreSQL and stores predictions |
| `Dockerfile` | Packages the API and its dependencies into a Docker image |
| `requirements.txt` | Pins the API's dependencies |

### Endpoints

| Endpoint | Method | What it does |
|---|---|---|
| `/health` | GET | Returns `{"status": "ok"}` if the API is running |
| `/predict` | POST | Validates an order, predicts late-delivery risk and logs the prediction |
| `/metrics` | GET | Exposes HTTP request counts, latency and status metrics for Prometheus |
| `/docs` | GET | Provides interactive Swagger documentation for testing the API |

The API is available at http://localhost:8000. The `/health` endpoint checks whether the API process is running, not whether the model or database is ready.

### Input validation

The API dynamically builds its Pydantic request schema from the 19 input features in `src/olist_mlops/schema.py`. Numerical ranges, integer requirements, allowed categorical values and nullability rules are inherited from the shared schema rather than defined separately in the API. This keeps training and serving input definitions consistent.

Two additional fields are accepted:

- `order_id`: an optional order identifier. If none is supplied, the API generates a UUID.
- `source`: identifies where the request came from (`frontend`, `simulator` or `simulator-drift`). Defaults to `frontend`.

Invalid requests return HTTP 422 with details identifying the invalid or missing fields. They do not reach the model or get stored in PostgreSQL.

### Example request and response

Send a POST request to `http://localhost:8000/predict`, or use the interactive documentation at http://localhost:8000/docs.

```json
{
  "order_id": "example-001",
  "source": "frontend",
  "promised_days_from_approval": 10,
  "approval_lag_hours": 2,
  "purchase_weekday": 3,
  "purchase_hour": 14,
  "item_count": 1,
  "distinct_product_count": 1,
  "seller_count": 1,
  "total_price": 100.0,
  "total_freight": 15.0,
  "freight_to_price_ratio": 0.15,
  "mean_product_weight_g": 500.0,
  "max_product_weight_g": 500.0,
  "total_product_volume_cm3": 1000.0,
  "mean_distance_km": 200.0,
  "max_distance_km": 200.0,
  "same_state_item_share": 1.0,
  "customer_state": "SP",
  "any_seller_state": "SP",
  "primary_product_category": "electronics"
}
```

Example response (illustrative):

```json
{
  "order_id": "example-001",
  "late_probability": 0.18,
  "flagged": true,
  "model_version": "1"
}
```

- `late_probability`: the model's estimated probability of late delivery, between 0 and 1.
- `flagged`: whether the probability meets or exceeds the champion's classification threshold.
- `model_version`: the exact MLflow model version used to generate the prediction.

The actual probability, flagged status and version depend on the currently registered champion. The classification threshold is retrieved from the model's training run rather than hardcoded at 0.5. It is selected during training based on the 10% flag budget, although the proportion flagged in live traffic can change.

### Model loading and automatic refresh

At startup, `model_loader.py` connects to MLflow and resolves the `champion` alias of the registered `olist-late-delivery` model. It retrieves the exact model version and the `flag_threshold` metric from the corresponding training run.

The registered model is a scikit-learn pipeline containing both preprocessing and classification. The API converts validated inputs into a one-row DataFrame using the shared feature order and calls `predict_proba()`. No preprocessing logic is duplicated in the API.

A background task checks the champion alias every 60 seconds:

1. Resolve the current champion version in MLflow.
2. Compare it with the version already loaded in memory.
3. If the version has changed, load the new model and its threshold.
4. Replace the existing model only after the new one has loaded successfully.

The model, threshold and version are stored together, ensuring that a prediction always uses the threshold associated with its model version. Model loading runs in a separate thread so the refresh does not block the API's asynchronous event loop.

If no model is available, `/predict` returns HTTP 503. If a refresh fails, the API logs the error and continues serving the previously loaded model. The background task retries on the next refresh cycle.

This allows the training flow to promote a new champion without requiring the API container to restart.

### Prediction logging

Every successful prediction in normal operation is stored in the PostgreSQL `predictions` table through `database.py`.

| Column | What it stores |
|---|---|
| `id` | Automatically generated database record ID |
| `created_at` | Timestamp generated by PostgreSQL |
| `order_id` | Order identifier used to match predictions with labels |
| `features` | All 19 model input features, stored as JSONB |
| `late_probability` | Predicted probability of late delivery |
| `flagged` | Whether the prediction meets the classification threshold |
| `model_version` | Model version used for the prediction |
| `source` | Origin of the prediction request |

These records provide the monitoring flow with the live feature distributions needed for drift detection. The `order_id` also allows predictions to be matched with actual delivery outcomes in the `labels` table for performance monitoring.

Database credentials are supplied through environment variables. SQL queries are parameterized to prevent SQL injection through input values, and transactions are committed on success or rolled back on failure. The database connection is closed after each insertion, including when an error occurs.

The API returns a successful prediction only after the database insertion succeeds. If PostgreSQL is unavailable or logging fails, the API records the exception in its application logs and returns HTTP 503. This prevents successful but unrecorded predictions from being silently excluded from monitoring.

### Error handling

| Scenario | HTTP status | Behaviour |
|---|---|---|
| Valid prediction and successful logging | 200 | Returns the prediction and stores it in PostgreSQL |
| Invalid or missing required input | 422 | Returns validation details without generating a prediction |
| No model available | 503 | Returns a model unavailability message |
| Database connection or insertion failure | 503 | Logs the error and returns a prediction logging unavailability message |
| Champion refresh failure | — | Retains the existing model and retries during the next refresh cycle |

### Prometheus monitoring

The API uses `prometheus-fastapi-instrumentator` to expose HTTP metrics through `/metrics`. Prometheus scrapes `api:8000/metrics` every five seconds using the configuration in `monitoring/prometheus/prometheus.yml`.

These metrics track API request volume, response latency and HTTP status codes, providing the operational metrics used by Grafana. This is separate from model monitoring: Prometheus monitors the API's behaviour, while Evidently uses the predictions and labels stored in PostgreSQL to monitor data drift and model performance.

Prometheus is available at http://localhost:9090. For example, the following PromQL query displays the API's request counters:

```promql
http_requests_total{job="api"}
```

### Standalone testing

The API can also run independently of Docker, the MLflow server and PostgreSQL using a locally trained test model.

`scripts/make_test_model.py` trains a lightweight logistic regression pipeline using the committed 500-order sample. It uses the shared preprocessing function and saves the trained pipeline and its classification threshold locally.

From the repository root, with the virtual environment activated and development dependencies installed:

**Windows (PowerShell):**

```powershell
python scripts/make_test_model.py
$env:MODEL_URI = "./test-model"
python -m uvicorn services.api.main:app --port 8000
```

**Linux/macOS:**

```bash
python scripts/make_test_model.py
export MODEL_URI="./test-model"
python -m uvicorn services.api.main:app --port 8000
```

The model output directory must not already exist when running the generation script. If needed, supply a different output path to the script and update `MODEL_URI` accordingly.

When `MODEL_URI` is set, the API bypasses the MLflow registry and loads the local model directly. The model version is returned as `test`, and prediction information is written to application logs instead of PostgreSQL. This keeps local test predictions out of the monitoring database.

The API can then be tested through http://localhost:8000/docs.

After testing, stop Uvicorn and remove the override:

```powershell
Remove-Item Env:MODEL_URI
```

On Linux/macOS:

```bash
unset MODEL_URI
```

The `MODEL_URI` override is intended exclusively for development and testing and must not be enabled during normal deployment. Generated test models are local artifacts and should not be committed to Git.

### Verification

The API was tested at three levels:

- **Unit tests:** mock the model and database interactions to verify endpoint behaviour, validation, prediction logging and error handling without external services.
- **Model serving tests:** train and serve a real model using the 500-order sample, check that probabilities are between 0 and 1, and verify that shorter promised delivery windows increase predicted risk for an otherwise identical order.
- **Docker integration tests:** serve the registered MLflow champion, verify automatic model switching, confirm Prometheus scraping and check that predictions are successfully inserted into PostgreSQL.

## 8. Frontend

> TODO (Peace): what the form asks for, a screenshot of a prediction and of a validation error.

## 9. Monitoring and drift

> TODO (Jingyu): training-serving skew vs drift, Evidently's tests at our window size, the measured drift shares and the threshold.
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
- `test_api.py`: checks the health and prediction endpoints, shared input validation, generated order IDs, Prometheus metrics, prediction logging arguments, and HTTP 503 responses when the model or database is unavailable.
- `test_model_serving.py`: trains and serves a real model using the committed 500-order sample, checks probability bounds and the relationship between promised delivery windows and predicted risk, and verifies standalone operation without PostgreSQL.
- `test_database.py`: checks parameterized SQL insertion, JSON feature adaptation, transaction context handling, exception propagation and database connection cleanup on success and failure.

## 12. How we worked

One feature branch per change, named `feature/your-task` (or `fix/`, `test/`, `docs/`). Every change goes through a pull request that a teammate reviews with real comments, CI must pass before merging, and merges use merge commits, never squash. Secrets live only in `.env` locally and in GitHub Actions secrets.
