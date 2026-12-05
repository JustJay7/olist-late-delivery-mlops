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

Olist is a Brazilian marketplace that connects small sellers to customers, and about 7% of its delivered orders (5,986 of 85,371) arrive after the date the customer was promised. A late order costs more than the delay: it drives low review scores, support tickets and lost repeat customers, and by the time it is visibly late it is too late to fix.

**Who uses the model.** Olist's operations team. The model scores every order at the moment its payment is approved and returns the probability that it will be delivered after the promised date. It only uses what is known at approval (price, freight, product size, seller and customer locations, the promised delivery time); anything known later, such as the carrier pickup date or the review, is banned as a feature so the model can't cheat.

**Why accuracy is the wrong metric.** Late orders are rare, so a model that predicts "on time" for every order is 93% accurate and catches no late order at all. What matters is how well the model ranks orders by risk, so we judge it on:

- **PR-AUC**, which measures ranking quality on the rare late class (0.168 for our champion, against 0.150 for a baseline using only the promised days and the customer's state)
- **Lift in the top 10%**: the late rate among flagged orders divided by the overall late rate (1.98, so a flagged order is about twice as likely to be late as an average one)
- **Recall in the top 10%**: the share of all late orders that land in the flagged group (23.7%)

**What the ops team does with the top 10%.** The team has the capacity to review about 10% of orders each day, so the API flags an order when its score is above the threshold that marks the riskiest 10% of training orders. For each flagged order the team can step in before anything goes wrong: nudge the seller to ship sooner, pick a faster carrier, or warn the customer and reset expectations. Reviewing the riskiest 10% instead of a random 10% finds about twice as many late orders for the same effort.

## 2. Architecture

```mermaid
flowchart LR
  subgraph pipe[pipeline container]
    train[Training flow - Prefect]
    mon[Monitoring flow - Evidently]
  end
  raw[(Olist raw CSVs)] -->|ingest + validate| train
  ref[(Serving baseline - 5,000 orders)] --> mon
  prefect[Prefect server] -.->|runs on demand| train
  prefect -.->|runs every 2 min| mon
  prefect -->|flow run state| pg
  train -->|params, metrics, model| mlflow[MLflow tracking + registry]
  mlflow -->|run records| pg[(PostgreSQL)]
  mlflow -->|champion, checked every 60 s| api[Model API - FastAPI]
  user((User)) --> fe[Frontend - Flask]
  fe -->|POST /predict| api
  sim[Traffic simulator - drift switch] -->|POST /predict| api
  sim -->|true labels| pg
  api -->|log prediction| pg
  prom[Prometheus] -->|scrape /metrics| api
  mon -->|read predictions + labels| pg
  mon -->|drift, ROC AUC, PR-AUC, recall| pg
  mon -->|drift above threshold starts retrain| train
  pg -->|labelled live orders| train
  prom --> graf[Grafana dashboards + alerts]
  pg --> graf
  gha[GitHub Actions CI/CD] -->|6 images on every merge to main| ghcr[(GitHub Container Registry)]
```

A user's order goes from the frontend to the model API. The simulator posts unseen orders to the same endpoint and writes their true labels to Postgres. The API logs every prediction. Every 2 minutes the monitoring flow compares the latest 500 with the serving baseline using Evidently, and scores the ones that have a label. When drift crosses the threshold it starts the training flow again, which retrains on the live orders whose outcome is now known, and the API loads the new champion within a minute. Both flows run in the pipeline container. Outside the stack, GitHub Actions tests every push and publishes the images on every merge to `main` (section 10).

## 3. Run it locally

Needs Docker Desktop (no Docker account required) and Git.

```bash
git clone https://github.com/JustJay7/olist-late-delivery-mlops.git
cd olist-late-delivery-mlops
cp .env.example .env
docker compose up --build
```

On the first start the pipeline trains and registers a model before the API can answer, which takes about 6 to 8 minutes on a laptop (it runs the full training flow, including the Hyperopt sweep). Until then the API answers 503, and the simulator waits for it. Then:

| What | Where |
| --- | --- |
| Frontend | http://localhost:8080 |
| Model API docs | http://localhost:8000/docs |
| MLflow | http://localhost:5001 |
| Prefect | http://localhost:4200 |
| Grafana | http://localhost:3000 |
| Prometheus | http://localhost:9090 |

The simulator starts with the stack. As soon as the API has a model it sends 500 normal orders (about a minute) and exits, so the dashboard has live traffic without any extra step. To send more normal traffic, then switch on drift:

```bash
docker compose run --rm simulator
docker compose run --rm simulator --drift
```

Stop everything with `docker compose down`, or `docker compose down -v` to also delete the stored data and models.

If you ran an earlier version of the stack, start with `docker compose down -v`. Postgres only creates the tables in `db/init.sql` on an empty volume, so an old volume leaves the API without a `predictions` table.

## 4. Tools

| Tool | What it does here |
| --- | --- |
| docker compose | `docker compose up` starts all 9 services and `docker compose down` stops them; the simulator sends its first 500 orders and exits |
| Prefect | Runs training and monitoring as flows, on a schedule or on demand |
| MLflow | Tracks every training run and holds the registered `champion` model |
| FastAPI | Serves the champion model at `/predict`, in its own container |
| Flask | The web form users fill in, in its own container, calling the API |
| Simulator (Python script) | Replays unseen 2018 orders as live traffic, with a switch that injects drift |
| Evidently | Measures data drift on the 19 inputs and the model's ROC AUC from logged predictions and their labels |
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
6. **Register:** the winner is refit without the last 2,000 training orders (their outcomes were not yet known on 1 Apr), logged with its `flag_threshold` (the score above which an order is in the riskiest 10%), registered as `olist-late-delivery` and given the alias `champion`. On a later run a different model type takes the alias only if it passes the same rule against the current champion, and a retrain of the champion's own model only if it scores at least as well as the champion on orders neither has trained on (see Pipeline container and retraining below).

**Results** (5-fold time-series CV, mean over folds):

| Model | PR-AUC | Lift | Recall in top 10% |
|---|---|---|---|
| Logistic regression (L1, C=0.157) | **0.168** | **1.98** | **23.7%** |
| Random forest | 0.161 | 1.81 | 21.2% |
| HistGradientBoosting | 0.157 | 1.79 | 20.7% |
| B1 baseline (promised days and state) | 0.150 | 1.76 | 20.1% |

Logistic regression is the champion. Both tree models beat it on only 1 of the 5 folds, so the rule keeps the simpler and more stable model. The numbers match INSY 674 exactly, which confirms that moving the notebooks into a pipeline changed nothing.

To run it on a laptop: start MLflow and Prefect (section 3), then `python -m flows.training_flow`.

![MLflow: the 4 candidate runs sorted by CV PR-AUC](docs/images/mlflow_runs.png)

![MLflow registry: olist-late-delivery version 1 with alias champion](docs/images/mlflow_registry.png)

![Prefect: the training flow run and its 10 tasks, including the Hyperopt sweep](docs/images/prefect_flow.png)

### Pipeline container and retraining

In the full stack the `pipeline` container runs `flows/serve.py`. It waits for MLflow and Prefect, trains once if no `olist-late-delivery@champion` exists, then serves two Prefect deployments: `training-flow/retrain` (started by the monitoring flow when drift crosses the threshold) and `monitoring-flow/monitor` (every 2 minutes). A retrain reads every live order that already has its true outcome (the latest prediction joined with `labels` in Postgres), adds those orders to the training data and removes them from the holdout, so no order is both trained on and scored. Each registered version is tagged with its candidate. A retrain of the champion's own model is compared with the champion on orders neither has trained on: the newest 30% of the live orders that arrived after the champion was registered, held out of the new fit, or the Apr to Jul 2018 holdout when fewer than 300 such orders exist. It takes the alias only if its PR-AUC there is at least the champion's (both scores are logged on the run as `promotion_check_*`), and the API picks up a new champion within 60 seconds. A different model type still has to pass the 674 rule against the champion. Only one retrain runs at a time, so a second drift trigger during a retrain is cancelled.

### Hyperopt sweep (AutoML)

A 30-trial Hyperopt sweep (TPE) searches the logistic regression's penalty strength `C` (0.001 to 10, log scale) and the rare-category cut-off (5 to 200 orders), with the same 5-fold time-series CV. Each trial is a nested MLflow run under `hyperopt_logistic_regression`.

| Setting | CV PR-AUC | Lift | Recall in top 10% |
|---|---|---|---|
| Best trial (C = 0.045, cut-off 100) | 0.169 | 1.91 | 21.7% |
| 674 setting, the champion (C = 0.157, cut-off 20) | 0.168 | **1.98** | **23.7%** |

The best trial gains 0.001 in PR-AUC, far inside the fold-to-fold spread (standard deviation 0.12), and it loses on lift and on recall in the top 10%, the metric ops actually work with. So the champion keeps the 674 setting: the sweep confirms last course's tuning instead of replacing it. Drift-triggered retrains skip the sweep so a new champion is live within minutes.

![MLflow: the Hyperopt parent run with its 30 nested trials](docs/images/mlflow_hyperopt.png)

### Fairness: late orders caught in each region

The champion flags an order when its score is above `flag_threshold`, the score of the riskiest 10% of training orders. On the Apr to Jul 2018 holdout (21,333 orders), the share of each region's late orders that get flagged is:

| Region | Orders | Late orders | Share of orders flagged | Late orders caught |
|---|---|---|---|---|
| North | 271 | 32 | 13.3% | 28.1% |
| Northeast | 1,767 | 233 | 43.1% | 64.4% |
| Center-West | 1,196 | 46 | 13.0% | 41.3% |
| Southeast | 15,258 | 490 | 7.6% | 29.2% |
| South | 2,841 | 75 | 7.2% | 13.3% |

Recall is uneven. The Northeast gets the most attention because its orders really are late more often (13.2% against 3.2% in the Southeast), but a late order in the South is caught only 13% of the time. With one fixed top-10% budget, most checks go to the Northeast. A budget per region would even this out at some cost in overall PR-AUC. We report the gap so the ops team can choose, and the per-region numbers are logged with every champion (`fairness_by_region.json` and the `holdout_recall_top10_<region>` metrics in MLflow).

### Permutation importance (explainability)

Shuffling one input at a time on the holdout and measuring the drop in PR-AUC shows what the champion relies on: the promised delivery window (0.063), the seller-to-customer distance (0.046), the customer's state (0.029), the freight paid (0.024) and whether the seller is in the customer's state (0.019). Product details (category, volume, weight) and the time of purchase add almost nothing. The model has learned that long trips across states with a tight promise arrive late, which matches how the ops team thinks about delays. The plot is logged with every champion as `permutation_importance.png`.

![Permutation importance of the champion on the Apr to Jul 2018 holdout](docs/images/permutation_importance.png)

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

A Flask page at http://localhost:8080 where someone on the operations team scores one order and gets the answer in plain words. It runs in its own container and calls the model API; it never loads the model itself.

**What the form asks for.** One single-item order, in three groups:

| Group | Fields |
| --- | --- |
| Route | Customer zip prefix and state, seller zip prefix and state |
| Item | Product category, price and freight (R$), weight (g), length, width and height (cm) |
| Promise | Promised delivery, in days |

The form opens filled in with a typical order from the training data (a Rio de Janeiro customer buying from a seller in Campinas), so it can be scored straight away. Prices accept a decimal comma, as Brazilian users type them.

**How an order becomes a prediction.**

1. `services/frontend/order.py` reads the form and passes it to `features.single_item_order()` (section 5). It lives with the training features and reads the same `schema.py` as training and the API, so the frontend has no feature code of its own to drift out of step. The order is timed now, in Brazil time like the training data. The approval lag is the typical 0.3 hours from training, and a zip prefix that isn't in the location table leaves the distance empty for the model to impute.
2. `single_item_order()` checks the inputs with `validate()`, the same rules as the API. A bad value is shown on the field the user typed and never reaches the API.
3. `services/frontend/app.py` posts the 19 inputs to `POST /predict`, tagged `source=frontend` so the monitoring can tell users from the simulator.
4. The result page gives the risk and whether the order is in the riskiest 10%, which is what the operations team acts on. A probability like 17% sounds low, but only 7% of the 85,371 orders arrived late, so 17% is more than twice the usual risk.

![Frontend: an order scored by champion version 1, likely late and in the riskiest 10%](docs/images/frontend_prediction.png)

**When something goes wrong,** the page says what happened instead of failing:

| Situation | What the user sees |
| --- | --- |
| A value is not a number, missing or out of range | The message on that field, highlighted in red; nothing is sent to the API |
| The API rejects an input (422) | Which form field it came from and why |
| The API is running but no model is loaded yet (503) | That the first training run takes a few minutes |
| The API can't be reached | That the API is down, and to try again in a minute |

![Frontend: 400 promised days rejected on the field before reaching the API](docs/images/frontend_validation_error.png)

Tests: `test_frontend_order.py` and `test_frontend_app.py` (section 11).

## 9. Monitoring and drift
### Training-serving skew and live data drift

We distinguish between training-serving skew and ongoing data drift:

- **Training-serving skew** compares the historical training dataset with the serving baseline. It is a one-off diagnostic and does not trigger retraining.
- **Live data drift** compares the latest 500 predictions with the fixed serving baseline of 5,000 orders to identify changes in the production input distribution.

The monitoring flow uses Evidently 0.7.23 to evaluate all 19 model inputs defined in the shared schema. Numerical features are evaluated using the Kolmogorov–Smirnov test, while categorical features are evaluated using the Chi-squared test, both at a significance level of 0.05.

The drift share is calculated as the number of features with detected drift divided by 19.

### Monitoring results

| Scenario | Reference size | Current size | Drifted features | Drift share |
|---|---:|---:|---:|---:|
| Normal sample | 5,000 | 500 | 0/19 | 0.00% |
| Simulator `--drift` (seed 42) | 5,000 | 500 | 9/19 | 47.37% |
| Training-serving skew | 64,038 | 5,000 | 15/19 | 78.95% |

The normal and simulator rows come from fixed-seed runs, the same ones the unit tests check. The run against the full stack is shown in "The drift demo, end to end" below.

The relatively high training-serving skew reflects differences between historical periods and the sensitivity of statistical tests to large sample sizes. Statistical significance does not necessarily imply material performance deterioration.

The full [Training-Serving Skew Report](docs/training_serving_skew.html) can be reproduced by running:

```bash
python -m scripts.training_serving_skew
```

### Model performance monitoring

Recent predictions are joined with their true labels on `order_id`. Once at least 200 of them have a label, the monitoring flow computes three metrics:

- **ROC AUC**, calculated by Evidently (`RocAuc`) from the logged probabilities and the labels
- **PR-AUC** and **recall in the riskiest 10%**, the project's own metrics from section 1, calculated with the same functions as training so the live numbers compare directly with the cross-validation results

Performance metrics are stored in `performance_metrics`, while feature drift results are stored in `drift_metrics`. Both tables provide data to the Grafana dashboard.

### Automated retraining

The pipeline is configured to execute `monitoring_flow` every two minutes through Prefect. When the detected drift share reaches or exceeds `DRIFT_THRESHOLD` (default 0.25), the monitoring flow requests the `training-flow/retrain` deployment.

A retrain is requested only when the 15-minute cooldown has passed and new predictions have arrived since the last retrain. Without new traffic the monitoring window is the same one the last retrain already reacted to, so a drift that persists would otherwise start a new retrain, and register a new model version, every 15 minutes. The training pipeline also limits concurrent retraining runs and applies its model promotion criteria before replacing the champion model.

The unit tests check the trigger, the cooldown and the new-traffic rule with a mocked deployment call, and the drift demo below shows a real retrain started by the monitoring flow.

### Validation

Eleven monitoring unit tests cover reference data loading, feature conversion, empty predictions, normal and injected drift, performance metrics (including Evidently's ROC AUC against scikit-learn), insufficient labels, retraining calls, and the cooldown and new-traffic rule.

```bash
python -m pytest tests/unit/test_monitoring.py -v
```

All eleven tests pass in CI.

### The drift scenario

The simulator replays a random sample of the 16,333 Apr-Jul 2018 orders that are neither in training nor in the drift baseline. Each order goes to `/predict` with its real `order_id`, and its true outcome goes to the `labels` table. A random sample rather than the first orders in time matters here: replaying only April would look like drift even without `--drift`.

With `--drift`, the simulator still sends real replay orders, but it picks them with weights, so the order mix shifts the way it did in Brazil in mid-2018. The orders themselves are not edited, so each one keeps its true outcome and the labels stay valid.

| Order type | Picked | Why |
| --- | --- | --- |
| Customer in a north-eastern state (AL, BA, CE, MA, PB, PE, PI, RN, SE) | 5 times as often | the region with the highest late rate (13.9%), far from most sellers |
| Route longer than 889 km | 3 times as often | late 10.7% of the time, against 6.1% for shorter routes |
| Bought in May 2018 | 2 times as often | the truckers' strike that month delayed deliveries |

Measured over 50 runs of 500 orders, against the 5,000-order serving baseline:

| | Normal | `--drift` |
| --- | --- | --- |
| North-eastern customers | 8% | 49% |
| Mean longest route | 549 km | 1,185 km |
| May orders | 32% | 46% |
| Late rate (true labels) | 3.8% | 8.4% |
| Share of the 19 inputs flagged as drifted | 0.03 | 0.43 (never below 0.37) |

The drifted share is always above the 0.25 `DRIFT_THRESHOLD`, so monitoring raises the alert and starts a retrain. Because the late rate really doubles, PR-AUC and recall move as well as the input distributions, and a retrain learns from orders whose outcomes are real. Normal traffic stays under the threshold in all but about 1 run in 150, which is chance with 19 tests at p < 0.05.

To reproduce it, start the stack (section 3) and let the simulator send its 500 normal orders, or send them again with the first command below. Then send 500 drifted ones with the second:

```bash
docker compose run --rm simulator
docker compose run --rm simulator --drift
```

`docker compose run --rm simulator --help` lists the other options: `-n`, `--rate`, `--seed`, `--no-labels` and `--api-url`.

Pass `--seed 42` (any number) to send exactly the same orders again. The simulator also runs from a laptop with `python -m simulator.simulate`, against `http://localhost:8000` by default.

### Dashboard and alerts

Grafana at http://localhost:3000 (user `admin`, password `GF_SECURITY_ADMIN_PASSWORD` from `.env`) opens on the "Olist late delivery: API and model" dashboard. Everything in it is code in `monitoring/grafana/`: the two datasources, the dashboard JSON and the alert rules are loaded when the container starts, so a fresh clone shows the same dashboard with no clicking. The dashboard can't be edited in the UI; change the JSON and restart Grafana, so the repo stays the only copy.

| Panel | Source | What it shows |
| --- | --- | --- |
| Request rate | Prometheus | Requests per second to `/predict`, split into 2xx, 4xx (bad input) and 5xx (failed) |
| p95 latency | Prometheus | 95% of predictions are answered faster than this |
| Error rate | Prometheus | Share of `/predict` requests that failed with a 5xx, with the 5% alert line |
| Drift | Postgres `drift_metrics` | Share of the 19 inputs that drifted in each monitoring run, with the 0.25 threshold line |
| PR-AUC | Postgres `performance_metrics` | PR-AUC on live orders whose delivery outcome is now known |
| Recall in the riskiest 10% | Postgres `performance_metrics` | Share of the late orders the model put in its riskiest 10% |

Two alerts, each firing after its condition has held for 2 minutes:

- **Drift share above threshold:** the latest monitoring run found more than 25% of the inputs drifted. This is the same threshold that starts a retrain (`DRIFT_THRESHOLD` in `.env`). Grafana doesn't read environment variables in alert files, so the alert writes 0.25 directly, with a comment to keep the two equal.
- **API error rate above 5%:** more than 5% of `/predict` requests failed with a 5xx. A 503 counts: it means no model is loaded, so users get no prediction. Bad input (4xx) doesn't count; that's the user's mistake, not an outage.

The alerts show as Firing under Alerting > Alert rules. On the very first start the error-rate alert can fire for a few minutes: the simulator is already sending orders while the pipeline trains the first model, and the API answers them with 503. It clears once the first champion is served. No contact point is set up, so they aren't sent anywhere; on a real team they would go to Slack or email.

### The drift demo, end to end

We ran the two simulator commands above against the full stack and recorded each step.

**1. Normal traffic.** 500 normal orders arrive at about 8 requests per second. The next monitoring run finds about 5% of the inputs drifted, well under the dashed 25% line, so nothing happens.

![Grafana after 500 normal orders: drift about 5%, under the 25% line](docs/images/drift_demo_normal.jpg)

**2. Drifted traffic.** A few minutes later, 500 drifted orders arrive (the second spike). The drift share jumps to about 48%, above the line. Recall in the riskiest 10% drops from about 36% to 22%: the model misses more of the late orders in the new mix. PR-AUC goes up, from about 0.09 to 0.18, because the drifted orders are late twice as often, which makes late orders easier to find, not because the model got better.

![Grafana after 500 drifted orders: drift about 48%, recall down to 22%](docs/images/drift_demo_after_drift.jpg)

**3. The alert fires.** "Drift share above threshold" turns red under Alerting > Alert rules. The error-rate alert stays green: the API answered every request.

![Grafana alert rules: the drift alert firing, the error-rate alert normal](docs/images/drift_demo_alert_firing.jpg)

**4. Retraining starts on its own.** The monitoring flow requested the `training-flow/retrain` deployment, and Prefect shows the retrain with the monitoring run as its parent. It loaded the 995 labelled live orders, trained and compared the candidates, and finished in 1 minute 11 seconds.

![Prefect: the retrain run started by the monitoring flow, completed](docs/images/drift_demo_retrain.jpg)

## 10. CI/CD

**CI** (`.github/workflows/ci.yml`) runs on every push to any branch and on every pull request into `main`. It has three jobs:

| Job | What it does |
| --- | --- |
| `lint` | `black --check` and `flake8`, at the versions pinned in `requirements-dev.txt` |
| `unit-tests` | Installs the pinned requirements and the `olist_mlops` package, then runs `pytest tests/unit` |
| `integration` | Builds the API image from `services/api/Dockerfile`, starts it as a container with the test model from `scripts/make_test_model.py`, and runs `tests/integration` against it over HTTP: `/health`, 20 real held-out orders, a bad order rejected with a 422, and the `/predict` counter in `/metrics` |

A newer push to the same branch cancels the older run, so the result on a PR always matches its latest commit.

**Branch rules.** `main` is protected by the `protect-main` ruleset, with an empty bypass list, so the rules apply to the repo owner too:

- every change reaches `main` through a pull request, approved by at least one teammate
- a new push to a PR dismisses its earlier approvals, so what gets merged is what was reviewed
- `lint`, `unit-tests` and `integration` must all pass
- merges use merge commits only, so each PR's commits stay in the history under their author
- force pushes and deleting `main` are blocked

`.github/CODEOWNERS` asks the owner of each folder to review any PR that touches it, and every PR fills in the template in `.github/pull_request_template.md` (what changed, how it was tested, which issue it closes).

**CD** (`.github/workflows/cd.yml`) runs on every merge into `main`. It builds the six images we write Dockerfiles for and pushes them to GitHub Container Registry, tagged with the commit SHA and with `latest`:

| Image | Built from |
| --- | --- |
| `ghcr.io/justjay7/olist-late-delivery-mlops/api` | `services/api/Dockerfile` |
| `ghcr.io/justjay7/olist-late-delivery-mlops/frontend` | `services/frontend/Dockerfile` |
| `ghcr.io/justjay7/olist-late-delivery-mlops/pipeline` | `services/pipeline/Dockerfile` |
| `ghcr.io/justjay7/olist-late-delivery-mlops/simulator` | `simulator/Dockerfile` |
| `ghcr.io/justjay7/olist-late-delivery-mlops/mlflow` | `services/mlflow/Dockerfile` |
| `ghcr.io/justjay7/olist-late-delivery-mlops/prefect` | `services/prefect/Dockerfile` |

The images are public and listed under the repo's Packages, for example `docker pull ghcr.io/justjay7/olist-late-delivery-mlops/api:latest`. CD logs in with the workflow's own `GITHUB_TOKEN`, so no registry password is stored anywhere. Postgres, Prometheus and Grafana run from their official images.

## 11. Tests

Unit tests (`tests/unit`, run by the `unit-tests` job on every push):

- `test_data.py`: the late definition and population rules, and that the raw data gives exactly 85,371 orders and the 64,038 / 21,333 split.
- `test_ingest.py`: `build_orders()` rebuilds the 674 dataset (85,371 orders, 5,986 late) in time order, and the distance formula is right.
- `test_integration.py`: the feature join keeps every order and its label, and fails if orders are missing.
- `test_evaluation.py`: recall in the top 10% counts only the flagged orders, and the scorers work in cross-validation.
- `test_training.py`: model vs baseline: the logistic regression beats B1 on unseen orders, and the champion rule needs a win in 4 of 5 folds with a mean gain above one standard error, so an identical model never replaces the champion.
- `test_pipeline.py`: labelled live orders from Postgres become valid training rows, join training once and leave the holdout; the final fit keeps every live order; the pipeline serves the retrain deployment with labels, one run at a time; only a missing model or alias counts as no champion; a retrain of the champion's model is promoted only if it scores at least as well on orders neither model trained on.
- `test_experiments.py`: every Brazilian state belongs to exactly one region, recall per region counts only flagged late orders, the Hyperopt sweep builds the 674 logistic regression with each trial's settings, and the importance plot has one bar per input.
- `test_features.py`: the schema has the 19 inputs, every input gets a preprocessing step, nothing is left empty after preprocessing, unseen categories don't crash, `purchase_month` is dropped and states are limited to Brazil.
- `test_reference_data.py`: the 5,000 / 16,333 split has no overlap, the committed baseline matches it, the CI sample has 500 orders with both classes, and each zip prefix appears once.
- `test_validation.py`: all 85,371 orders pass `validate()`; a missing column, out-of-range value, unknown state, empty price or price of 0 is rejected with the column named; the form builds the expected inputs in Brazil time.
- `test_api.py`: checks the health and prediction endpoints, shared input validation, generated order IDs, Prometheus metrics, prediction logging arguments, and HTTP 503 responses when the model or database is unavailable.
- `test_model_serving.py`: trains and serves a real model using the committed 500-order sample, checks probability bounds and the relationship between promised delivery windows and predicted risk, and verifies standalone operation without PostgreSQL.
- `test_database.py`: checks parameterized SQL insertion, JSON feature adaptation, transaction context handling, exception propagation and database connection cleanup on success and failure.
- `test_frontend_order.py`: the form gives exactly the 19 inputs the API accepts, as plain JSON with no NaN, in Brazil time and with the training approval lag; a bad or out-of-range value is reported on the form field the user typed.
- `test_frontend_app.py`: the result page says "Likely late" or "Probably on time" with the risk; a bad value never reaches the API; an API 422, a 503 with no model and an unreachable API each show a clear message instead of an error page.
- `test_simulator.py`: every replay order, drifted or not, passes the API's validation; `--drift` sends real orders unchanged with their true labels, shifts the mix towards north-eastern customers, long routes and May, and crosses the drift threshold while normal traffic does not; labels are written only for orders the API accepted, and `--no-labels` never touches the database.
- `test_monitoring.py`: the serving baseline loads with the 19 inputs; logged predictions, empty or round-tripped through JSONB, become the same feature table with the schema's integer types; 500 normal orders show no drift and the simulator's `--drift` orders cross the 0.25 threshold; PR-AUC, recall and Evidently's ROC AUC are computed on labelled orders (ROC AUC matches scikit-learn) and skipped when there are too few labels; drift above the threshold starts the `training-flow/retrain` deployment, and no second retrain starts inside the cooldown or without new traffic.
- `test_smoke.py`: the shared `olist_mlops` package imports, and CI runs on Python 3.12, the version all the pins were checked on.

Integration test (`tests/integration`, run by the `integration` job against the API container, see section 10):

- `test_api_container.py`: `/health` answers, 20 real held-out orders each get a probability between 0 and 1, an order with an unknown state is rejected with a 422 before reaching the model, and `/metrics` counts the `/predict` requests for Prometheus. Locally these tests skip unless `INTEGRATION_API_URL` points at a running API.

## 12. How we worked

One feature branch per change, named `feature/your-task` (or `fix/`, `test/`, `docs/`). Every change goes through a pull request that a teammate reviews with real comments, CI must pass before merging, and merges use merge commits, never squash. Secrets live only in each person's `.env`, which git ignores. CD logs in to the registry with the workflow's own `GITHUB_TOKEN`.

### Work breakdown

Each person owned one part of the system, opened the pull requests for it and reviewed other people's. Each part also has an issue on the project board, assigned to its owner. The PR numbers link the work to its history.

| Member | GitHub | What they built | PRs opened | PRs reviewed |
| --- | --- | --- | --- | --- |
| Jay Malhotra (project lead) | @JustJay7 | Repository setup, pinned requirements, the CI workflow and the `protect-main` ruleset (first commit); the Docker Compose stack with Postgres, MLflow and Prefect; CD publishing all six images to GHCR; the API integration test in CI; the OpenTelemetry pin; the issues and project board; the CI/CD section and the final README pass; the final check of the repo against the rubric | #25, #37, #42, #48, #50, #52, #54 | #24, #27, #34 to #36, #38, #40, #41, #49, #51, #53, #55 |
| Mia Scalabrin | @MiaMakarov | Data layer: the 19-input schema and preprocessing, the ported 674 data and evaluation modules, `build_orders()` ingestion, the serving baseline split, `validate()` and `single_item_order()`, the data section | #17 to #21, #28, #29, #36 | #25, #37, #42, #48, #50, #52, #54 |
| Tasnim Hassan | @tasnimrh | Training: the Prefect training flow with 4 candidates in MLflow and the champion in the registry, the pipeline container that trains the first model and serves the retrain and monitor deployments, retraining on labelled live orders with a promotion check, the Hyperopt sweep, fairness by region and permutation importance, the training section and this work breakdown | #22, #23, #38, #39, #51 | #17 to #21, #28, #29, #33, #34, #40, #41 |
| Fidan Shiraliyeva | @shiraliyeva (commits as @fshrlyva) | Model API: FastAPI with input validation, loading and refreshing the champion, Prometheus metrics and prediction logging to Postgres, the standalone test model, the API section | #24, #26, #41 | #22, #23, #38, #39 |
| Jingyu Wu | @Jing-yu-Wu | Monitoring: the Postgres schema for predictions, labels and metrics, and the monitoring flow that computes Evidently drift and ROC AUC plus PR-AUC and recall, stores them and triggers the retrain with a cooldown and a new-traffic rule; the training-serving skew report; the monitoring section | #27, #34, #55 | #33 |
| Hasan Malik | @Hasan8036 | Traffic simulator with the drift switch and true labels, drift made by resampling real orders so the labels stay valid, the problem section and the drift scenario section | #33, #40, #49 | #30, #35, #43 to #47 |
| Peace Isaac | @LoluPH | Frontend: the Flask form and result pages and their container; Grafana datasources, dashboard and alert rules as code; the end-to-end drift demo with its screenshots; the frontend, Grafana and drift demo sections | #30, #31, #35, #43 to #47, #53 | #26, #41 |
