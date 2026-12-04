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

![Prefect: the training flow run and its 9 tasks](docs/images/prefect_flow.png)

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

> TODO (Fidan): endpoints, an example request and response, input validation, how the champion is reloaded.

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

> TODO (Jingyu): training-serving skew vs drift, Evidently's tests at our window size, the measured drift shares and the threshold.
>
### The drift scenario

The simulator replays a random sample of the 16,333 Apr-Jul 2018 orders that are neither in training nor in the drift baseline. Each order goes to `/predict` with its real `order_id`, and its true outcome goes to the `labels` table. A random sample rather than the first orders in time matters here: replaying only April would look like drift even without `--drift`.

With `--drift`, the orders describe a holiday surge handled by a new long-haul carrier. Seven of the 19 inputs move, a share of 0.37, which is above the 0.25 `DRIFT_THRESHOLD`. The other 12 inputs and the true labels stay as they were, and every drifted value stays inside the ranges in `schema.py`, so the API accepts all of them.

Because the labels stay as they were, a drifted order keeps its real 2018 outcome even when its new inputs look riskier. The drift changes how the inputs relate to lateness, not only their distribution, so a retrain on this traffic may score worse than the current champion. The promotion check in the training flow then keeps the champion, which is the safe outcome: the demo shows drift being detected and a retrain being run, not a guaranteed better model.

| Input | Change |
| --- | --- |
| `promised_days_from_approval` | 40% shorter: Olist promises faster delivery |
| `approval_lag_hours` | 36 hours longer: payment approval backs up |
| `total_freight`, `freight_to_price_ratio` | doubled, at the same prices |
| `mean_distance_km`, `max_distance_km` | 60% longer: sellers are further away |
| `same_state_item_share` | 0: every item ships from another state |

To reproduce it, with the stack running (section 3), send 500 normal orders (about 50 seconds), then 500 drifted ones:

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

The alerts show as Firing under Alerting > Alert rules. No contact point is set up, so they aren't sent anywhere; on a real team they would go to Slack or email.

> TODO (Peace, after the drift demo in #15): dashboard under normal traffic and after drift, the drift alert firing, and the retrain run in Prefect.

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
- `test_frontend_order.py`: the form gives exactly the 19 inputs the API accepts, as plain JSON with no NaN, in Brazil time and with the training approval lag; a bad or out-of-range value is reported on the form field the user typed.
- `test_frontend_app.py`: the result page says "Likely late" or "Probably on time" with the risk; a bad value never reaches the API; an API 422, a 503 with no model and an unreachable API each show a clear message instead of an error page.

## 12. How we worked

One feature branch per change, named `feature/your-task` (or `fix/`, `test/`, `docs/`). Every change goes through a pull request that a teammate reviews with real comments, CI must pass before merging, and merges use merge commits, never squash. Secrets live only in `.env` locally and in GitHub Actions secrets.
