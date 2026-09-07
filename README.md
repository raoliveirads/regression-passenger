# Passenger Forecast — Airport Traffic

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Predicting the total number of passengers on a departing flight, using only information available before or at the moment of departure (route, airline, aircraft type, scheduled time), from Brazil's civil aviation regulator (ANAC) airport movement data.

## Problem

Airport operators and airlines need passenger demand forecasts per flight to size operational resources (boarding gates, check-in staff, catering, revenue management). This project frames that as a tabular regression problem: one row = one departure, target = total passengers boarded (local + domestic connection + international connection).

Full business context, stakeholders, metrics, and risk analysis are documented separately (project planning docs, not part of this repo yet — see Status below).

## Data source

[ANAC — Dados de Movimentação Aeroportuária](https://www.gov.br/anac/) (derived from RIMA, Resolução ANAC nº 464/2018). Monthly CSV files, not included in this repository due to size — see `data/README.md` (to be added) for how to obtain and place them locally.

## Project Organization

```
├── LICENSE                 <- MIT license
├── Makefile                <- Convenience commands (see note below — being reviewed for uv compatibility)
├── README.md               <- This file
├── pyproject.toml          <- Project metadata, dependencies (core + dev groups), tool config (ruff)
├── uv.lock                 <- Locked dependency versions (reproducible environment via uv)
├── .pre-commit-config.yaml <- Pre-commit hooks (ruff check + format, run via uv)
├── .github/
│   ├── workflows/ci.yml    <- CI: lint, format check, tests on every push/PR
│   └── dependabot.yml      <- Keeps GitHub Actions versions up to date
│
├── data/
│   ├── raw                 <- Original ANAC CSVs, never modified (not committed — see .gitignore)
│   ├── interim             <- Filtered/consolidated intermediate data
│   ├── processed           <- Final dataset ready for modeling
│   └── external            <- Any third-party data, if used
│
├── notebooks/              <- Numbered exploration notebooks (e.g. `01_eda.ipynb`)
├── models/                 <- Trained/serialized model artifacts (not committed)
├── reports/figures/        <- Generated analysis figures
├── references/             <- Data dictionaries and supporting documentation
├── docs/                   <- Reserved for future documentation site (not in active use yet)
├── tests/                  <- Test suite (pytest)
│
└── regression_passenger/   <- Source code (flat package layout, per cookiecutter-data-science v2 convention)
    ├── __init__.py
    ├── config.py           <- Centralized paths and constants
    ├── dataset.py          <- Data ingestion/generation scripts
    ├── features.py         <- Feature engineering
    ├── plots.py            <- Visualization helpers
    └── modeling/
        ├── __init__.py
        ├── train.py        <- Model training
        └── predict.py      <- Model inference
```

## How to run

Requirements: Python 3.11, [uv](https://docs.astral.sh/uv/).

```bash
git clone <repo-url>
cd regression-passenger
uv sync                     # installs the locked environment, including dev tools
uv run pre-commit install   # enables lint/format checks on every local commit
```

Run the test suite:

```bash
uv run pytest
```

Run lint/format checks manually:

```bash
uv run ruff check .
uv run ruff format --check .
```

## Status

**Current phase: environment and repository setup.** Project structure, dependency management (uv), linting (ruff), pre-commit hooks, and CI (GitHub Actions) are in place. No data has been ingested or modeled yet — exploratory data analysis is the next phase.

This is a work-in-progress portfolio project. Business context, planning, and architecture decisions are tracked outside this repository during the early phases and will be consolidated into project documentation as the work progresses.

---

Project template: [Cookiecutter Data Science v2](https://cookiecutter-data-science.drivendata.org/)