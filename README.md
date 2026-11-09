# Passenger Forecast — Airport Traffic

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Predicting the total number of passengers on a departing flight, using only information available before departure (route, airline, aircraft type, scheduled time), from Brazil's civil aviation regulator (ANAC) airport movement data.

## Problem

Airport operators and airlines need passenger demand forecasts per flight to size operational resources (boarding gates, check-in staff, catering, revenue management). This project frames that as a tabular regression problem: one row = one departure, target = total passengers boarded (local + domestic connection + international connection). The model predicts demand **given that the flight operates**; cancellations are out of scope.

The primary metric is **MAE** (mean absolute error, in passengers per flight): reporting errors in the source should not dominate the evaluation. RMSE is tracked as a secondary metric.

## Data pipeline

**Source**: [ANAC — Airport Movement Data (RIMA)](https://www.gov.br/anac/pt-br/acesso-a-informacao/dados-abertos/areas-de-atuacao/operador-aeroportuario/dados-de-movimentacao-aeroportuaria), January 2024 to December 2025 (24 monthly CSV files). One row of the final dataset is one departing flight.

The pipeline is declared as [DVC](https://dvc.org) stages in `dvc.yaml`, with data **and code** as dependencies: `uv run dvc repro` rebuilds only what changed, and `dvc.lock` pins, at every commit, the exact code, inputs and outputs. Each data stage validates its output against a [pandera](https://pandera.readthedocs.io) contract (`regression_passenger/schemas.py`) before writing it, so a dataset that breaks its contract is never saved.

```
data/raw.dvc → build_interim → build_processed → build_features → build_splits ─┬→ evaluate_baselines ──────┐
                                                                                └→ evaluate_feature_relevance ←┘
```

`evaluate_feature_relevance` reads both the splits and the baseline configuration selected by `evaluate_baselines` (`uv run dvc dag` draws the full graph).

| Layer | File | Built by | Rows | What happens |
|---|---|---|---|---|
| raw | `data/raw/*.csv` | `dvc add` | 4,627,520 | Original files, versioned with DVC (ANAC may revise published files) |
| interim | `data/interim/departures.parquet` | `build_interim` | 1,570,473 | Scope: commercial aviation, departures only, passenger service types J/G/B/C, deduplicated by business key |
| processed | `data/processed/departures.parquet` | `build_processed` | 1,555,532 | Target added; zero-passenger flights and rows with missing values excluded; only pre-departure columns, with explicit types |
| features | `data/processed/features.parquet` | `build_features` | 1,554,272 | Aircraft codes normalized; passenger counts above aircraft capacity excluded; calendar features added |
| splits | `data/processed/splits/{train,valid,test}.parquet` | `build_splits` | 1,146,847 / 203,176 / 204,249 | Time-based split by scheduled departure |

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
- **Calendar features** from the scheduled (not actual) departure: hour, day of week, month, and days since 2024-01-01 (a fixed origin, so values don't shift with the loaded date range).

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

## How to run

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd regression-passenger
uv sync                     # installs the locked environment, including dev tools
uv run pre-commit install   # enables lint/format checks on every local commit
```

### Reproducing the data and metrics

```bash
uv run dvc pull        # fetch data from the DVC remote (see note below)
uv run dvc repro       # rebuild only the stages whose inputs changed
uv run dvc metrics show
```

> **Note**: the DVC remote is currently local to the author's machine. To rebuild from scratch elsewhere, download the 24 monthly files (2024-2025) from ANAC into `data/raw/` and run `uv run dvc repro`.

### Notebook setup (once per clone)

Notebooks are committed without volatile editor metadata (kernel, Python version, execution counts), but with their outputs. This is done by an [nbstripout](https://github.com/kynan/nbstripout) git filter. The filter's definition is not versioned (git never runs commands from a cloned repository), so enable it once after cloning:

```bash
uv run nbstripout --install --attributes .gitattributes
git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info metadata.vscode"
git config filter.nbstripout.clean "$(git config --get filter.nbstripout.clean) --keep-output"
git config diff.ipynb.textconv "$(git config --get diff.ipynb.textconv) --keep-output"
```

### Tests and lint

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Project Organization

```
├── LICENSE                 <- MIT license
├── Makefile                <- Convenience commands (being reviewed for uv compatibility)
├── README.md               <- This file
├── pyproject.toml          <- Project metadata, dependencies (core + dev groups), tool config (ruff)
├── uv.lock                 <- Locked dependency versions (reproducible environment via uv)
├── dvc.yaml / dvc.lock     <- Data and evaluation pipeline (DVC stages) and its pinned versions
├── .gitattributes          <- nbstripout filter for notebooks
├── .pre-commit-config.yaml <- Pre-commit hooks (ruff check + format, no direct commits to main)
├── .github/
│   ├── workflows/ci.yml    <- CI: lint, format check, tests on every push/PR
│   ├── dependabot.yml      <- Keeps GitHub Actions versions up to date
│   └── pull_request_template.md
│
├── data/                   <- Versioned with DVC, not committed (except the files below)
│   ├── raw.dvc             <- Pointer to the original ANAC CSVs
│   ├── raw                 <- Original ANAC CSVs, never modified
│   ├── interim             <- Scoped, deduplicated departures
│   ├── processed           <- Processed departures, features and train/valid/test splits
│   └── external
│       └── aircraft_capacity.csv  <- Maximum seating per aircraft type (hand-curated, in Git)
│
├── notebooks/              <- Exploration notebooks (EDA)
├── reports/
│   ├── baselines.json          <- Baseline metrics (DVC metrics)
│   ├── feature_relevance.json  <- Feature relevance metrics (DVC metrics)
│   └── hour_composition.csv    <- Hourly composition check
├── models/                 <- Trained/serialized model artifacts (not committed)
├── references/             <- Data dictionaries and supporting documentation
├── tests/                  <- Test suite (pytest)
│
└── regression_passenger/   <- Source code (flat package layout, cookiecutter-data-science v2)
    ├── config.py           <- Centralized paths
    ├── schemas.py          <- Scope constants and data contracts (pandera)
    ├── dataset.py          <- Raw → interim (scope, deduplication)
    ├── processing.py       <- Interim → processed (target, exclusions, types)
    ├── features.py         <- Processed → features (stateless transformations)
    ├── splits.py           <- Time-based train/valid/test split
    └── modeling/
        ├── baselines.py          <- Hierarchical group-statistic baselines
        └── feature_relevance.py  <- Out-of-sample feature relevance on baseline residuals
```

## Status

**Done**: environment and CI; exploratory data analysis; data preparation with versioning (DVC) and data contracts; feature engineering, time-based split and baselines (**baseline to beat: 18.26 MAE**).

**Next**: modeling. At least three model families compared on the validation split against the baseline, with experiment tracking (MLflow); then tuning, explainability, robust validation and deployment.

This is a work-in-progress portfolio project. Business context, planning and architecture decisions are tracked outside this repository and will be consolidated into the final documentation.

---

Project template: [Cookiecutter Data Science v2](https://cookiecutter-data-science.drivendata.org/)