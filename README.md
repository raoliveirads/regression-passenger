# Passenger Forecast — Airport Traffic

[![CI](https://github.com/raoliveirads/regression-passenger/actions/workflows/ci.yml/badge.svg)](https://github.com/raoliveirads/regression-passenger/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package%20manager-DE5FE9?logo=uv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-pipeline-13ADC7?logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-tracking%20%26%20registry-0194E2?logo=mlflow&logoColor=white)
![pandera](https://img.shields.io/badge/pandera-data%20contracts-4B8BBE)
![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-image-2496ED?logo=docker&logoColor=white)
![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)
[![CCDS](https://img.shields.io/badge/CCDS-project%20template-328F97?logo=cookiecutter)](https://cookiecutter-data-science.drivendata.org/)

Predicting the total number of passengers on a departing flight, using only information available before departure (route, airline, aircraft type, scheduled time), from Brazil's civil aviation regulator (ANAC) airport movement data.

## Problem

Airport operators and airlines need passenger demand forecasts per flight to size operational resources (boarding gates, check-in staff, catering, revenue management). This project frames that as a tabular regression problem: one row = one departure, target = total passengers boarded (local + domestic connection + international connection). The model predicts demand **given that the flight operates**; cancellations are out of scope.

The primary metric is **MAE** (mean absolute error, in passengers per flight): reporting errors in the source should not dominate the evaluation. RMSE is tracked as a secondary metric.

## Results at a glance

| | MAE (passengers per flight) |
|---|---|
| Baseline: median by route + aircraft type | 18.95 |
| **Gradient boosting (final model)** | **17.05** (−1.89, 95% CI [−2.10, −1.69]) |

Measured once on October-December 2025, a period that influenced no modeling decision, with expectations committed before the evaluation. The details, including where the model is weaker than the baseline, are in [Robust validation and test](#robust-validation-and-test).

After deployment, on the first five months of 2026 (never seen in training): the model beat the baseline in 4 of 5 months (gain −1.2 to −1.9 passengers; February not significant), a fallback to the baseline for unseen route + aircraft pairs was adopted, and retraining with recent months was adopted by a pre-registered champion vs. challenger rule (−0.16 [−0.19, −0.14] on March-May). The served model is now **version 3**, trained up to May 2026. See [Deployment and monitoring](#deployment-and-monitoring).

## Data pipeline

**Source**: [ANAC — Airport Movement Data (RIMA)](https://www.gov.br/anac/pt-br/acesso-a-informacao/dados-abertos/areas-de-atuacao/operador-aeroportuario/dados-de-movimentacao-aeroportuaria), January 2024 to December 2025 (24 monthly CSV files) for development and evaluation, and January to May 2026 (`data/monitoring/raw`, the latest months published) for monitoring and retraining. One row of the final dataset is one departing flight.

The pipeline is declared as [DVC](https://dvc.org) stages in `dvc.yaml`, with data **and code** as dependencies: `uv run dvc repro` rebuilds only what changed, and `dvc.lock` pins, at every commit, the exact code, inputs and outputs. Each data stage validates its output against a [pandera](https://pandera.readthedocs.io) contract (`regression_passenger/schemas.py`) before writing it, so a dataset that breaks its contract is never saved.

```mermaid
flowchart LR
    raw[(data/raw.dvc)] --> interim[build_interim]
    interim --> processed[build_processed]
    processed --> features[build_features]
    capacity[(aircraft_capacity.csv)] --> features
    features --> splits[build_splits]
    splits --> baselines[evaluate_baselines]
    splits --> relevance[evaluate_feature_relevance]
    baselines --> relevance
    splits --> final[train_final]
    params[(params.yaml)] --> final
    recent[(data/monitoring/raw.dvc)] --> final
    final --> monitor[monitor *frozen*]
    final --> challenger[challenger *frozen*]
    recent --> monitor
    recent --> challenger
```

`evaluate_feature_relevance` reads both the splits and the baseline configuration selected by `evaluate_baselines`. `uv run dvc dag` draws the stages; Git-tracked inputs such as the capacity table are listed as dependencies in `dvc.yaml`. The stages `monitor` and `challenger` are frozen (`dvc freeze`): their reports describe registry version 2, and rerunning them with the current model would score it on its own training months (see [Deployment and monitoring](#deployment-and-monitoring)).

| Layer | Stage | Rows | What happens |
|---|---|---|---|
| raw | `dvc add` | 4,627,520 | Original monthly files, versioned with DVC (ANAC may revise published files) |
| interim | `build_interim` | 1,570,473 | Commercial aviation, departures only, passenger service types J/G/B/C, deduplicated by business key |
| processed | `build_processed` | 1,555,532 | Target added; zero-passenger flights and rows with missing values excluded; only pre-departure columns, with explicit types |
| features | `build_features` | 1,554,272 | Aircraft codes normalized; passenger counts above aircraft capacity excluded; calendar features added |
| splits | `build_splits` | 1,554,272 | Train 1,146,847, validation 203,176 and test 204,249 rows, split by scheduled departure |
| recent months | `train_final` | 332,516 | January to May 2026, prepared by the same functions and checked by their own contract; added to the final model's training data |

Files: `data/raw/*.csv`, `data/interim/departures.parquet`, `data/processed/departures.parquet`, `data/processed/features.parquet`, `data/processed/splits/{train,valid,test}.parquet` and `data/monitoring/raw/*.csv`.

### Key data decisions

- **Target**: total boarded passengers per departure (local + domestic connection + international connection).
- **Zero-passenger flights excluded (11,946; 0.76%)**: within passenger service types, zero passengers is a reporting failure, not demand (e.g. a 17-day window in Sep/2024 for one airline). The target is never imputed.
- **Rows with missing values excluded (2,995; 0.19%)**: almost all are a single small-aircraft operation at one airport that reports no scheduled time. Those flights fall outside the problem definition (flights with a scheduled departure). Known limitation: this segment is almost absent from training.
- **Leakage guard**: only columns known before departure are kept (10 of 27). Actual times, runway, stand, cargo and the passenger counts that sum to the target are dropped, and the processed contract (`strict=True`) rejects them if they come back.
- **Encoding of categorical features** is left to the model pipeline, fitted on training data only.

## Features and baselines

### Features (`build_features`)

Only stateless, row-wise transformations live here. Anything learned from other rows (group statistics, encodings, scaling) belongs to the model pipeline and is fitted on training data only.

- **Aircraft type normalization**: aircraft types are reported by each airport operator, and some airports record IATA codes or local suffixes. Codes are mapped to ICAO designators by aircraft identity, never by target similarity (99 → 56 codes). Unknown, ambiguous or physically impossible codes (e.g. a 3-seat helicopter reported with 168 passengers) become `UNKNOWN`; the flight is kept.
- **Physical plausibility**: flights reporting more passengers than the aircraft's maximum certified seating + 10% (lap infants) are excluded, 1,260 flights (0.08%). This is a physical rule from an external reference, not statistical outlier removal: a full but possible flight stays. Capacities live in `data/external/aircraft_capacity.csv`, hand-curated and versioned in Git; the 10 most frequent types (~87% of flights) were checked against public specifications.
- **Calendar features** from the scheduled (not actual) departure: hour, day of week, month, and days since 2024-01-01 (a fixed origin, so values don't shift with the loaded date range). The days-since-start trend is not used by the final model (see Robust validation).
- **Seat capacity** (`seats`): maximum certified seating of the aircraft type, from the same reference table; missing for `UNKNOWN` aircraft. Available to the models, but not used by the selected one (see Improvement cycle).

### Time-based split (`build_splits`)

| Part | Scheduled departure | Rows | Use |
|---|---|---|---|
| train | up to 2025-06-30 (18 months) | 1,146,847 | fitting baselines and models |
| valid | 2025-07-01 to 2025-09-30 | 203,176 | model comparison and tuning |
| test | 2025-10-01 to 2025-12-31 | 204,249 | a single final evaluation; its target is not read before that |

### Baselines (`evaluate_baselines`)

Group-statistic baselines with hierarchical shrinkage toward a coarser group. Mean and median are both evaluated; the median wins everywhere, as expected for MAE. Validation MAE, in passengers per flight:

| Baseline | Fallback | Valid MAE |
|---|---|---|
| global median | — | 36.94 |
| route (origin + airline) | airline → global | 27.13 |
| aircraft type | global | 19.55 |
| **route + aircraft type** | aircraft type → global | **18.26** |

**Baseline to beat: 18.26 passengers per flight** (about 13% of an average flight). Aircraft type alone removes most of the error: how many seats the aircraft has explains far more than how much the route sells.

### Feature relevance (`evaluate_feature_relevance`)

Each candidate feature is tested on top of the baseline: the median residual of each feature value is learned on train and added to the validation predictions, against a constant correction as a control. Gains over the control are small (≤ 0.07 passengers for hour, day of week and month; zero for flight nature and service type), so calendar effects, if any, are expected to come from interactions. About half of the raw hourly passenger pattern is explained by which aircraft and routes fly at each hour.

```bash
uv run dvc metrics show   # baselines and feature relevance metrics
```

## Modeling

Three model families were trained on the same features and compared on the validation split against the baseline to beat (18.26). Every encoding and scaling step lives inside a scikit-learn pipeline fitted on training data only.

| Family | Model | Encoding |
|---|---|---|
| linear | Ridge | one-hot (rare categories grouped), route and route + aircraft type as categories, calendar one-hot, standardized trend |
| bagging | Random Forest (20% bootstrap samples) | ordinal for low-cardinality categories; cross-fitted target encoding for route and route + aircraft type |
| boosting | Histogram gradient boosting, absolute-error loss | same as Random Forest |

Each family got the same light tuning budget: three values of its main regularization parameter (Ridge `alpha`; Random Forest `min_samples_leaf`; gradient boosting `max_leaf_nodes`), selected on validation. Heavier tuning is left for the next phase.

### Results with the same light tuning budget (validation, best run per family)

| Family | Valid MAE | Valid RMSE | Train − valid MAE | vs baseline | +1 year shift |
|---|---|---|---|---|---|
| **boosting** (63 leaves) | **17.36** | 24.26 | 0.10 | −0.90 | 0.00 |
| bagging (leaf size 10) | 17.96 | **23.76** | −0.53 | −0.30 | 0.00 |
| baseline (route + aircraft type) | 18.26 | 25.43 | 2.21 | — | — |
| linear (alpha 1) | 18.73 | 24.81 | 2.17 | +0.47 | +2.27 |

Built with `regression_passenger/modeling/compare.py` from the MLflow runs. The current `reports/model_comparison.csv` also includes the tuned and detrended models from the next section.

- **Fit**: validation is an easier period than training (the baseline itself scores 2.21 better on validation), so each gap is read against the baseline's. Ridge matches it (it does not fit the training data more than the baseline does); gradient boosting fits it moderately; Random Forest fits it the most and gains the least in MAE.
- **Trend**: the +1 year shift is the mean change in predictions when every validation flight is moved one year later. Ridge follows the passenger growth (+2.27 per flight per year, in line with the 1-3 measured on baseline residuals). Tree models return exactly zero: they cannot extrapolate beyond the training period.
- **Choice**: gradient boosting moves to tuning. Its weakness is the trend: at ~2.3 passengers per year, it could lose roughly 1 passenger per flight on the test period (4-6 months after training), about its whole margin over the baseline.
- **Ablation**: removing flight nature and service type from gradient boosting made MAE 0.03 and RMSE 0.18 worse; both are kept.

### Tuning and model selection

**Is a difference real?** `regression_passenger/modeling/significance.py` reloads two saved models, scores both on validation and bootstraps whole days (92 days, 2,000 resamples) of the per-flight difference in absolute error. Days are resampled instead of flights because errors on the same day are correlated (weather, disruptions, events). Comparing errors flight by flight cancels out hard days that affect both models, so small differences between similar models can be detected.

| Comparison (A − B) | MAE difference | 95% CI |
|---|---|---|
| boosting 63 leaves − random forest | −0.60 | [−0.73, −0.47] |
| boosting 63 leaves − boosting 31 leaves | −0.07 | [−0.11, −0.03] |
| boosting − boosting without flight nature and service type | −0.04 | [−0.06, −0.01] |

All Phase 7 choices hold. Between variants of the same model, intervals are about ±0.03 wide; this sets the **stopping rule** for tuning: a trial counts as progress only if it beats the best by at least 0.03, and the final winner must beat the previous model with an interval entirely below zero.

**Detrending (not adopted).** `DetrendedRegressor` removes a linear time trend from the target before fitting and adds it back to predictions, so a tree model can follow growth beyond the training range. The slope is estimated within route + aircraft type + calendar month, which keeps fleet-mix changes and seasonality out of it: +2.42 passengers per flight per year, close to Ridge's +2.27. It was nonetheless worse on validation (17.47 vs 17.36; +0.11, CI [+0.07, +0.16]), and slightly worse on training too: growth was likely not linear over the training period, so a straight line overshoots July-September 2025. The trend risk is left to periodic retraining and will be measured on the test period.

**Hyperparameter search.** `regression_passenger/modeling/tune.py` runs Optuna's TPE sampler (fixed seed) over five gradient boosting hyperparameters on log scales. A grid with three values each would take 243 fits; a Bayesian search uses earlier trials to choose the next ones. One fit takes about 30 seconds on a laptop (6 to 50 seconds depending on the configuration), so the whole search took about 10 minutes. The previous model is the first trial, every trial is a nested MLflow run, and the search stops after 15 trials without a 0.03 gain, 50 trials or 45 minutes.

| | Previous (Phase 7) | Tuned |
|---|---|---|
| max_leaf_nodes | 63 | 138 |
| learning_rate | 0.1 | 0.0343 |
| max_iter | 300 | 600 |
| min_samples_leaf | 20 | 150 |
| l2_regularization | 0 | 0.000171 |
| **Valid MAE** | 17.36 | **17.30** |
| Valid RMSE | 24.26 | 24.16 |
| Train − valid MAE | +0.10 | −0.19 |

The search stopped after 20 trials (no further gain above the noise level). The tuned model beats the previous one by 0.058 (CI [−0.082, −0.034]) and is **0.96 passengers per flight better than the baseline**.

Two caveats, both checked on the test period later: the best of 20 trials selected on validation is optimistic, and the tuned model fits the training data more closely (train − valid moved from +0.10 to −0.19).

### Experiment tracking

Runs are tracked with [MLflow](https://mlflow.org) in a local SQLite file (`mlflow.db`, not committed). Every run is tagged with the git commit, whether the working tree was dirty, and the version of the data splits (from `dvc.lock`), and stores its fitted pipeline (skops format).

```bash
uv run python -m regression_passenger.modeling.tracking        # log the baselines (idempotent)
uv run python -m regression_passenger.modeling.train --model gradient_boosting --param max_leaf_nodes=63
uv run python -m regression_passenger.modeling.train --model ridge --grid "alpha=[1,10,100]"
uv run python -m regression_passenger.modeling.tune            # Optuna search with the stopping rule
uv run python -m regression_passenger.modeling.significance --run-a <run name> --run-b <run name>
uv run python -m regression_passenger.modeling.compare         # rebuild reports/model_comparison.csv
uv run python -m regression_passenger.modeling.explain         # global SHAP (several minutes)
uv run python -m regression_passenger.modeling.explain_local   # local SHAP for three flights
uv run python -m regression_passenger.modeling.sensitivity     # one-feature-at-a-time sensitivity
uv run python -m regression_passenger.modeling.backtest        # rolling-origin backtest (add --exclude <column>)
uv run python -m regression_passenger.modeling.evaluate_test   # single test evaluation (refuses to run twice)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

## Explainability and sensitivity

All three analyses explain the tuned gradient boosting model on validation flights; the test period is not used. They were run before the backtest removed `days_since_start` from the final model; the findings on routes, aircraft and calendar still apply, and the one on time (predictions freeze at the end of training) is the reason it was removed.

### Global explanation (SHAP)

SHAP splits each prediction into contributions per feature, which add up exactly to the difference between that prediction and an average training flight (142.5 passengers). `TreeExplainer`, the usual choice for tree models, was not used: it does not handle the native categorical splits of `HistGradientBoostingRegressor`, and its contributions did not add up to the predictions. The permutation explainer only calls `predict`, so it is exact about what the model does; additivity is checked on every run. 1,000 validation flights are explained against 100 training flights.

![SHAP summary](reports/figures/shap_beeswarm.png)

| Feature (as the trees see it) | Mean absolute contribution (passengers) |
|---|---|
| route + aircraft type mean (target encoded) | 26.6 |
| departure hour | 3.8 |
| days since start | 3.5 |
| origin airport | 3.1 |
| aircraft type | 2.2 |
| day of week | 2.0 |
| month | 1.2 |
| others | < 1 |

- The route + aircraft type mean is essentially the baseline, and its effect is monotonic. Aircraft type ranks low on its own because its information is already in that mean: correlated features share credit.
- Late-night departures are predicted lower for the same route and aircraft.
- No sign of leakage: train and validation MAE are close (17.11 vs 17.30), and the target encoder is cross-fitted.

### Local explanations

Three validation flights picked by rule (`reports/shap_local.csv`, `reports/figures/shap_waterfall_*.png`):

| Case | Flight | Flown | Predicted | Reading |
|---|---|---|---|---|
| typical error | AZU, A20N, SBGR 15h | 140 | 152 | No dominant contribution |
| largest over-prediction | AAL, B789, SBGR 22h | 4 | 282 | The route + aircraft mean is 265: almost certainly a reporting error in the source |
| largest under-prediction | THY, A359, SBGR 19h | 245 | 54 | Different legs share one route (origin + airline, no destination): in training, this slot has a median of 51 passengers, the 23h slot 300 |

### Sensitivity

Three reference flights (a typical flight of each of the three most frequent route + aircraft groups) re-predicted while changing one feature at a time (`reports/sensitivity*.csv`).

![Sensitivity](reports/figures/sensitivity_numeric.png)

- Day of week and month react in a business-coherent way at Congonhas (Monday and Friday high, Tuesday low; July-September high), with ranges up to 24 passengers, much larger than their average SHAP: calendar effects come from interactions with airport and route.
- Predictions stay flat after the end of training: every future prediction inherits the level of the last training weeks, so the model needs regular retraining (a fit takes 30 seconds).
- Swapping the aircraft of a route to a pair never seen in training barely moves the prediction (A320 to E195 at Congonhas: +3, above the E195's capacity). Unknown route + aircraft pairs fall back to the global mean, and aircraft type carries little weight on its own.

### What the explanations found

| Finding | Impact | Candidate fix |
|---|---|---|
| Routes have no destination | Different legs from the same airport and airline are mixed (Turkish at Guarulhos) | Destination or flight number as a feature (future work) |
| Unseen route + aircraft pairs ignore aircraft size | Unreliable predictions after fleet changes or on new routes | Seat capacity as a numeric feature (tried, not adopted, see below), or a hierarchical fallback in the encoding (future work) |
| Near-empty regular flights | Reporting errors are not caught by the capacity rule, which only caps the top | Data quality alert |
| No extrapolation in time | Predictions freeze at the end of training | Regular retraining |

### Improvement cycle before the test

Before opening the test period, the explanations' findings were tried as fixes, each with a decision rule written before the result: the new model must not be worse on validation with an interval entirely above zero.

**Seat capacity (not adopted).** Training the tuned model with and without `seats` on the same data: 17.42 vs 17.30 MAE, +0.12 with a 95% interval of [+0.10, +0.14], so it is worse. Seating is an exact function of aircraft type: for every type seen in training it adds no information (Ridge is unchanged with it, 18.73), and its value would be limited to unseen route + aircraft pairs, which are rare in validation. With hyperparameters tuned without it, it changes the trees' splits and worsens the average.

**Why the cycle stopped there.** Two well-motivated fixes (detrending and seat capacity) were tested and rejected. The remaining weaknesses (no destination, unseen pairs) concern segments the validation period barely contains, so it cannot tell whether a fix helps, and each extra attempt raises the risk of fitting the validation period itself. They are documented as future work, and the tuned gradient boosting goes to the test period unchanged.

## Robust validation and test

### Rolling-origin backtest

The validation split is a single quarter. Before opening the test, the tuned model and the baseline were refitted on four expanding windows of the development period (train + valid), each predicting the next quarter (`regression_passenger/modeling/backtest.py`, `reports/backtest*.csv`). Never a random k-fold: shuffling flights would let the model learn from the future.

| Quarter predicted | Trained on | With `days_since_start` | Without | Baseline |
|---|---|---|---|---|
| Oct-Dec 2024 | Jan-Sep 2024 | 19.22 | 19.45 | 20.88 |
| Jan-Mar 2025 | Jan-Dec 2024 | **23.14** | 19.68 | 20.80 |
| Apr-Jun 2025 | Jan 2024-Mar 2025 | 19.61 | 19.26 | 20.37 |
| Jul-Sep 2025 (validation) | Jan 2024-Jun 2025 | 17.30 | **16.98** | 18.26 |
| **Mean** | | 19.82 | **18.84** | 20.08 |

With the trend feature, the model **lost to the baseline** in Q1 2025: trees freeze the level at the end of training, and a December cut-off projected the high season onto the next quarter. Without it, the model beats the baseline in every quarter, by 1.1 to 1.4 passengers, with intervals entirely below zero. Following a rule written before running (lower mean MAE over the four quarters), the final model drops `days_since_start`. Growth after training is left to regular retraining (the median bias is slightly negative).

### Test evaluation (October-December 2025)

Evaluated **once** (`regression_passenger/modeling/evaluate_test.py`). Expectations and reading rules were committed before the test target was read (`reports/test_preregistration.md`); the command refuses to run if they are not committed, if the working tree is dirty, or if the test was already evaluated. The final model is refitted on train + valid, as in the backtest, and logged to MLflow.

| | Model | Baseline | Gain (95% CI) |
|---|---|---|---|
| **Test MAE** | **17.05** | 18.95 | **−1.89** [−2.10, −1.69] |
| Test RMSE | 24.66 | | |

Against the pre-registration:

- **The model beats the baseline on the test period**, with about 10% lower error.
- MAE within the expected range (17 to 20). The gain is larger than expected (−1.1 to −1.5), most likely because the final model is the first one trained with a full October-December quarter. It was reported, not corrected.
- By segment (`reports/test_by_segment.csv`): the model wins on domestic (16.47 vs 18.30) and international (22.71 vs 25.24) flights. On the 291 flights whose route + aircraft pair never appeared in development, it is **much worse than the baseline (79.1 vs 41.1)**: the weak spot found by the sensitivity analysis. A fallback to the baseline for unseen pairs is proposed for deployment, to be validated on data after December 2025, not on this test.
- The test split includes 5 flights scheduled for 2026-01-01 00:00-00:10 (reported in the December file). They were kept, as the split was defined before the evaluation.

## Final model and registry

### One configuration, one training stage

The final model's settings live in `params.yaml`: the tuned hyperparameters and the input columns it does not use, each with the reason for the decision. `regression_passenger/modeling/final_config.py` reads and validates them with Pydantic (unknown keys, wrong types, out-of-range values and unknown columns fail when the file is read), and every script that trains the final model reads them from there.

The DVC stage `train_final` fits that configuration on every labelled flight: train + valid + test (January 2024 to December 2025) and, since the champion vs. challenger comparison adopted retraining, the months in `data/monitoring/raw` (January to May 2026, 1,886,788 flights in total). The test period has served its purpose, and for deployment its flights are training data like any other. Next to the model, it saves the baseline table of the same flights (`models/baseline.json`), the fallback for unseen pairs. `params.yaml` is declared as a stage parameter, so a change in a hyperparameter, the code or the data retrains the model on `dvc repro`. The skops archive is not byte-identical between runs (it stores write times), so `reports/final_model.json` records the training MAE and a checksum of the predictions, which a forced rebuild reproduces.

### Model registry and promotion rule

`regression_passenger/modeling/register.py` logs the trained model as a new version of the registered MLflow model `passenger-forecast`. The alias `champion` points to the version in use; serving loads `models:/passenger-forecast@champion`, so promoting is moving the alias and rolling back is moving it back. A version is promoted only if:

1. it was trained from committed code (the version's `git_commit` tag reproduces it), and
2. its configuration is the one evaluated once on the test period. A different configuration is a different model: it needs its own backtest and significance test first.

Retraining the same configuration on newer data passes this rule, but only after the retraining procedure itself has beaten the champion on recent months ([Champion vs. challenger](#champion-vs-challenger-and-version-3)). Versions so far: **1** (model trained up to December 2025), **2** (the same model plus its baseline table for the fallback; identical predictions, checked by the checksum), **3** (retrained up to May 2026, current `@champion`).

```bash
make data                                                   # dvc repro, including train_final
uv run python -m regression_passenger.modeling.register     # new registered version; promoted if it qualifies
```

## Deployment and monitoring

### Prediction API

`regression_passenger/api.py` is a [FastAPI](https://fastapi.tiangolo.com) service. On startup it loads the model at `MODEL_URI` (default `models:/passenger-forecast@champion`, or a local exported folder in the Docker image), its version and its baseline table.

- `GET /health`: status and the model version being served.
- `POST /predict`: 1 to 1,000 flights per request. Each flight is validated by a Pydantic model (`serving.py`): ICAO airport code, airline, aircraft type, scheduled departure (local time), nature (`D`/`I`) and service type (`J`/`G`/`B`/`C`); unknown fields and invalid values are rejected with a 422 that names the field. The response gives the predicted passengers, the source of each prediction (`model` or `baseline`) and the model version.

The request goes through the same feature functions as the training data (`features.py`: aircraft code normalization, calendar features), so serving cannot compute a feature differently from training. Logs use [loguru](https://loguru.readthedocs.io): readable lines locally, one JSON object per line when `LOG_JSON=true` (the default in the image), with the number of flights, fallbacks, latency and model version as separate fields. No secrets are needed; configuration that changes between environments comes from environment variables.

```bash
make api   # http://127.0.0.1:8000/docs for the interactive documentation
curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"flights": [{"origin_airport": "SBGR", "airline": "TAM", "aircraft_type": "A320", "scheduled_departure": "2026-01-15T07:30:00", "flight_nature": "D", "service_type": "J"}]}'
```

### Fallback for unseen route + aircraft pairs

The test showed the model much worse than the baseline on route + aircraft pairs absent from its training data (the target encoding falls back to the global mean and ignores the aircraft). A fallback to the baseline for those pairs could not be evaluated on the test (it was already used), so it was pre-registered and evaluated on January-May 2026: on the 450 affected flights, the baseline erred less (49.3 vs 56.6), and the overall difference was −0.010, 95% CI [−0.015, −0.005]. Adopted. The rule lives in one function (`fallback.predict_with_fallback`), used by the API and by every evaluation of a served model.

### Docker image

The `Dockerfile` has two stages:

| Stage | Content | Built by |
|---|---|---|
| `app` | Python 3.11 slim, dependencies from `uv.lock` without dev tools, the code, the capacity table; non-root user, JSON logs, health check | CI, on every push, with an import test inside the image |
| `serving` | `app` + one exported model version | Locally: `make docker-build` |

The image does not depend on the local MLflow database: `modeling/export_model.py` copies the `@champion` version (model, baseline table and version number) to `build/serving/`, which the `serving` stage copies in. In a real deployment, a release pipeline with access to the registry would build that stage; here the registry is local, so CI builds only `app`. `.dockerignore` allows only the files the image needs (no data, no `.env`). Image size: 3.5 GB on disk (763 MB compressed); it includes analysis libraries the API does not use, because the project has a single group of core dependencies (a serving-only dependency group would make it smaller).

```bash
make docker-build   # export the champion and build the serving image
make docker-run     # http://127.0.0.1:8000/health
```

### Monitoring: January-May 2026

`modeling/monitor.py` (DVC stage `monitor`) scored the deployed model (version 2, trained up to December 2025) on the five months after its training data, with expectations committed before the first run (`reports/monitoring_preregistration.md`). Each month goes through the training pipeline's functions in the same order (`modeling/recent.py`; a parity test checks it against the pipeline's output).

| Month | Flights | Model MAE | Baseline MAE | Gain (95% CI) | Median bias | Passengers per flight vs. same month of 2025 |
|---|---|---|---|---|---|---|
| 2026-01 | 71,695 | 16.62 | 17.78 | −1.16 [−1.31, −1.01] | −2.22 | +6.3% |
| 2026-02 | 62,183 | 18.94 | 19.27 | −0.33 [−0.74, +0.06] | −4.74 | +7.6% |
| 2026-03 | 68,830 | 17.99 | 19.86 | −1.87 [−2.14, −1.63] | −0.05 | +2.3% |
| 2026-04 | 64,122 | 20.19 | 21.63 | −1.43 [−1.83, −1.04] | −1.53 | +1.9% |
| 2026-05 | 65,686 | 18.80 | 20.50 | −1.70 [−1.99, −1.42] | −0.42 | +3.3% |

- The model beat the baseline in 4 of 5 months; February, the month of fastest growth, is not significant. The expectation "every month" was not met.
- The median bias is negative in every month (the model predicts a little below demand) and worst when growth is fastest, but it did not get worse over time, as expected.
- Feature drift (population stability index against the training data): below 0.1 everywhere except `aircraft_type`, rising from 0.074 to 0.137 (moderate shift: fleet changes).
- Data quality: zero-passenger, incomplete and above-capacity shares below the training period's; no data alert.

### Champion vs. challenger and version 3

Is retraining worth it? `modeling/challenger.py` (DVC stage `challenger`) compared the deployed model with the same configuration retrained with January-February 2026, both scored on March-May 2026 as the API serves them (fallback included). The decision rule was committed before the first run (`reports/challenger_preregistration.md`, commit 9e1f462 on the PR branch, 2026-11-22 01:17 UTC): adopt retraining if the pooled 95% interval of MAE(challenger) − MAE(champion) is entirely below zero and no month is clearly worse.

| Months | Champion MAE | Challenger MAE | Difference (95% CI) |
|---|---|---|---|
| March | 17.99 | 17.70 | −0.29 [−0.33, −0.26] |
| April | 20.16 | 20.06 | −0.10 [−0.13, −0.07] |
| May | 18.78 | 18.69 | −0.09 [−0.11, −0.07] |
| **March-May** | **18.95** | **18.79** | **−0.16 [−0.19, −0.14]** |

Retraining was adopted. Against the pre-registration: the difference fell inside the expected range, but the expected verdict (keep the champion) and the expected mechanism were wrong. The median bias barely moved, so the gain is not a level correction, and unseen pairs (300 → 106 flights) explain only a small part; the likely source is the updated pattern of known route + aircraft pairs, consistent with the aircraft type drift (not measured directly). The gain is largest right after training and shrinks within two months, which argues for periodic retraining, each time through this comparison.

Following the rule, the production model was retrained on every month up to May 2026 (`train_final`), registered as **version 3** and promoted to `@champion`; the Docker image serves it. The recent months enter training through the same preparation the challenger used (`modeling/recent.py`), checked by their own contract (`RECENT_FEATURES_SCHEMA`: the features contract with year 2026) and for flights reported in two monthly files (none). The training-period contracts, the splits and the test evaluation are unchanged.

### Known limitations of the deployment

- Version 3 has no out-of-sample monitoring yet: that needs months after May 2026, not yet published by ANAC. The monitor and challenger stages are frozen as the record of version 2; the next cycle needs a new folder of months, the monitoring reference extended to the recent months, and a new challenger cutoff.
- The registry and the MLflow tracking store are local (SQLite): no shared server, no access control.
- The API has no authentication, rate limiting or request persistence; it is a service to run behind a gateway, not a public endpoint.
- Retraining is triggered by hand. The evidence here (aircraft type drift, a gain that fades within two months) suggests a monthly or bimonthly schedule, gated by the champion vs. challenger rule.

## How to run

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd regression-passenger
make setup   # environment (uv sync), git hooks (pre-commit) and the notebook filter
make         # lists every shortcut
```

Every `make` target is a shortcut for the `uv run ...` commands shown below; they can be run directly as well.

### Getting the data and reproducing the results

The data is not stored in this repository, and the DVC remote is private. Everything used is public, from [ANAC's open data portal](https://www.gov.br/anac/pt-br/acesso-a-informacao/dados-abertos/areas-de-atuacao/operador-aeroportuario/dados-de-movimentacao-aeroportuaria):

1. Download the monthly files `Movimentacoes_Aeroportuarias_AAAAMM.csv`:
   - January 2024 to December 2025 (24 files) into `data/raw/`;
   - January to May 2026 (5 files) into `data/monitoring/raw/`.
2. Rebuild the pipeline:

```bash
uv run dvc repro         # every stage whose inputs changed
uv run dvc metrics show
```

`dvc.lock` records the hash of every file used here. ANAC may revise published files: `uv run dvc status` shows which downloaded files differ from the ones in `dvc.lock`, and the results can differ slightly if any do. The stages `monitor` and `challenger` are frozen (their reports describe model version 2) and are not rerun. The MLflow tracking store and model registry are local and not shared; the registry steps (`register.py`, `export_model.py`, the Docker serving image) need a model trained and registered on your machine first.

### Serving

```bash
make api            # local API with the @champion version from the MLflow registry
make export-model   # copy the @champion version to build/serving/
make docker-build   # export + build the serving image (Docker Desktop running)
make docker-run     # run the image on port 8000
```

### Notebook setup (once per clone)

Notebooks are committed without volatile editor metadata (kernel, Python version, execution counts), but with their outputs. This is done by an [nbstripout](https://github.com/kynan/nbstripout) git filter. The filter's definition is not versioned (git never runs commands from a cloned repository), so it is enabled once after cloning; `make setup` runs these commands:

```bash
uv run nbstripout --install --attributes .gitattributes
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info metadata.vscode"
git config filter.nbstripout.clean "$(git config --get filter.nbstripout.clean) --keep-output"
git config diff.ipynb.textconv "$(git config --get diff.ipynb.textconv) --keep-output"
```

### Tests and lint

```bash
make test       # uv run pytest (run in CI on every push)
make coverage   # uv run pytest --cov=regression_passenger --cov-report=term-missing
make lint       # uv run ruff check . && uv run ruff format --check . (what CI runs)
```

The tests use small hand-made tables, never the real data files, and import column lists, codes and thresholds from `schemas.py` instead of copying them. What they protect:

| Area | Tests |
|---|---|
| Raw to interim (`dataset.py`) | Commercial, departure and service-type filters; target sum; schema check of the monthly files; reading ANAC's CSV format (preamble, `;`, latin-1 fallback) |
| Interim to processed (`processing.py`) | Integer target; zero-passenger flights dropped; only pre-departure columns survive (the passenger counts that sum to the target do not); a malformed time raises |
| Features (`features.py`) | Aircraft code normalization; the physical plausibility boundary; calendar features; seat capacity |
| Contracts (`schemas.py`) | Each contract accepts a valid row and rejects what it exists to catch: a leakage column coming back, general aviation, malformed passenger counts, duplicate keys, codes that should have been normalized, columns out of order |
| Split (`splits.py`) | Each flight lands in exactly one part at the date boundaries |
| Modeling | Comparison report, detrending, the tuning stopping rule, sensitivity, backtest folds and baseline, the test-evaluation guard |
| Deployment | API: health, feature computation, request validation (422s), the fallback for unseen pairs, loading an exported folder; the baseline table equals the evaluated baseline; monitoring parity with the training pipeline and the PSI; the challenger's split boundary and decision rule; the recent-data contract and cross-month duplicates |

**Regression tests** cover every bug found during the project: business-key deduplication colliding rows whose key has a missing part (pandas treats `NaN == NaN` as equal), an empty airline operator passing as commercial, a negative zero flipping in the comparison report, a dirty run winning a tie, and feature columns out of contract order. Each was checked to fail on the old code. Data-loading `main` functions are covered by `dvc repro` and the contracts rather than unit tests. Coverage: 52% of `regression_passenger/`.

## Project Organization

```
├── LICENSE                 <- MIT license
├── Makefile                <- Shortcuts: setup, lint, format, test, coverage, data, mlflow-ui, api, export-model, docker-build, docker-run
├── Dockerfile              <- API image: app stage (CI) and serving stage (with an exported model)
├── .dockerignore           <- Allow-list of what goes into the image
├── README.md               <- This file
├── pyproject.toml          <- Project metadata, dependencies (core + dev groups), tool config (ruff)
├── uv.lock                 <- Locked dependency versions (reproducible environment via uv)
├── dvc.yaml / dvc.lock     <- Data, evaluation and final-model pipeline (DVC stages) and its pinned versions
├── params.yaml             <- Final model configuration (hyperparameters, unused columns), a DVC parameter
├── mlflow.db               <- MLflow tracking store (local, not committed)
├── .gitattributes          <- nbstripout filter for notebooks
├── .pre-commit-config.yaml <- Pre-commit hooks (ruff check + format, no direct commits to main)
├── .github/
│   ├── workflows/ci.yml    <- CI: lint, format check, tests and the app image build on every push/PR
│   ├── dependabot.yml      <- Keeps GitHub Actions versions up to date
│   └── pull_request_template.md
│
├── data/                   <- Versioned with DVC, not committed (except the files below)
│   ├── raw.dvc             <- Pointer to the original ANAC CSVs
│   ├── raw                 <- Original ANAC CSVs, never modified
│   ├── interim             <- Scoped, deduplicated departures
│   ├── processed           <- Processed departures, features and train/valid/test splits
│   ├── monitoring/raw.dvc  <- Pointer to the January-May 2026 ANAC CSVs (monitoring and retraining)
│   └── external
│       └── aircraft_capacity.csv  <- Maximum seating per aircraft type (hand-curated, in Git)
│
├── docs/
│   └── project_documentation.docx  <- Full project documentation, with a model card and a data card
├── notebooks/              <- Exploration notebooks (EDA)
├── reports/
│   ├── baselines.json          <- Baseline metrics (DVC metrics)
│   ├── feature_relevance.json  <- Feature relevance metrics (DVC metrics)
│   ├── hour_composition.csv    <- Hourly composition check
│   ├── model_comparison.csv    <- Best run per model family vs the baseline (from MLflow)
│   ├── shap_importance.csv     <- Global SHAP importance
│   ├── shap_local.csv          <- Local SHAP contributions for three flights
│   ├── sensitivity.csv         <- Sensitivity predictions (and sensitivity_smoothness.csv)
│   ├── backtest*.csv           <- Rolling-origin backtest, with and without the trend feature
│   ├── test_preregistration.md <- Test expectations, committed before the evaluation
│   ├── test_results.json       <- Test results (and test_by_segment.csv, test_by_month.csv)
│   ├── final_model.json        <- Final model summary: flights, period, training MAE, prediction checksum
│   ├── monitoring_preregistration.md <- Monitoring expectations, committed before the first run
│   ├── monitoring*.csv / .json <- Monthly errors, data quality, drift and the fallback evaluation (version 2)
│   ├── challenger_preregistration.md <- Retraining decision rule, committed before the first run
│   ├── challenger.json         <- Champion vs. challenger results (DVC metrics)
│   └── figures/                <- SHAP and sensitivity plots
├── models/
│   ├── final_model.skops   <- Final model from train_final (DVC output, not in Git)
│   └── baseline.json       <- Baseline table of the same flights, the fallback (DVC output)
├── build/serving/          <- Exported champion for the Docker image (not in Git)
├── references/             <- Data dictionaries and supporting documentation
├── tests/                  <- Test suite (pytest): data preparation, contracts, split, features and modeling
│
└── regression_passenger/   <- Source code (flat package layout, cookiecutter-data-science v2)
    ├── config.py           <- Centralized paths
    ├── schemas.py          <- Scope constants and data contracts (pandera)
    ├── dataset.py          <- Raw → interim (scope, deduplication)
    ├── processing.py       <- Interim → processed (target, exclusions, types)
    ├── features.py         <- Processed → features (stateless transformations)
    ├── splits.py           <- Time-based train/valid/test split
    ├── serving.py          <- API request and response models (Pydantic) and their features
    ├── api.py              <- FastAPI service: /health and /predict
    └── modeling/
        ├── baselines.py          <- Hierarchical group-statistic baselines
        ├── feature_relevance.py  <- Out-of-sample feature relevance on baseline residuals
        ├── tracking.py           <- MLflow setup, lineage tags, baseline runs
        ├── pipelines.py          <- scikit-learn pipelines per model family
        ├── train.py              <- Train one model or a grid, logged to MLflow
        ├── tune.py               <- Optuna search with a noise-aware stopping rule
        ├── significance.py       <- Day-block bootstrap test of MAE differences
        ├── compare.py            <- Model comparison report from MLflow runs
        ├── explain.py            <- Global SHAP explanation (permutation, additivity check)
        ├── explain_local.py      <- Local SHAP explanations for rule-picked flights
        ├── sensitivity.py        <- One-feature-at-a-time sensitivity analysis
        ├── backtest.py           <- Rolling-origin backtest against the baseline
        ├── evaluate_test.py      <- Single test evaluation with honesty guards
        ├── final_config.py       <- Final model configuration from params.yaml (Pydantic)
        ├── train_final.py        <- Final model training (DVC stage train_final)
        ├── register.py           <- MLflow Model Registry versions and the champion promotion rule
        ├── fallback.py           <- Baseline table and the served prediction with fallback
        ├── export_model.py       <- Copy a registry version to a folder for the Docker image
        ├── recent.py             <- Months after the splits, prepared like the training data
        ├── monitor.py            <- Monthly monitoring: errors, bias, drift, data quality
        └── challenger.py         <- Champion vs. challenger comparison and decision rule
```

## Status

**Complete.** The full documentation, with a model card and a data card, is in [`docs/project_documentation.docx`](docs/project_documentation.docx).

What the project covers, in order: environment and CI; exploratory data analysis; data preparation with DVC and data contracts; feature engineering, a time-based split and baselines (baseline to beat: 18.26 MAE); three model families with experiment tracking; significance testing and Optuna tuning; global and local SHAP and a sensitivity analysis; a rolling-origin backtest and a single pre-registered test evaluation (**test MAE 17.05 vs 18.95 for the baseline**); unit and regression tests; the final model as a DVC stage, registered in MLflow with a promotion rule; a FastAPI service and a Docker image built in CI; pre-registered monitoring on January-May 2026, a fallback for unseen route + aircraft pairs, and a champion vs. challenger comparison that adopted retraining (**version 3 in production**).

**Possible next steps**: monitor version 3 when ANAC publishes the months after May 2026; try the destination or the flight number as a feature; measure the error by route size and airport.

---

Project template: [Cookiecutter Data Science v2](https://cookiecutter-data-science.drivendata.org/)