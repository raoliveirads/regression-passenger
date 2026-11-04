# Passenger Forecast — Airport Traffic

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Predicting the total number of passengers on a departing flight, using only information available before or at the moment of departure (route, airline, aircraft type, scheduled time), from Brazil's civil aviation regulator (ANAC) airport movement data.

## Problem

Airport operators and airlines need passenger demand forecasts per flight to size operational resources (boarding gates, check-in staff, catering, revenue management). This project frames that as a tabular regression problem: one row = one departure, target = total passengers boarded (local + domestic connection + international connection).

Full business context, stakeholders, metrics, and risk analysis are documented separately (project planning docs, not part of this repo yet — see Status below).

## Data pipeline

**Source**: [ANAC — Airport Movement Data (RIMA)](https://www.gov.br/anac/pt-br/acesso-a-informacao/dados-abertos/areas-de-atuacao/operador-aeroportuario/dados-de-movimentacao-aeroportuaria), January 2024 to December 2025 (24 monthly CSV files). One row of the final dataset is one departing flight.

The pipeline has three data layers, built by two [DVC](https://dvc.org) stages declared in `dvc.yaml`. Each stage validates its output against a [pandera](https://pandera.readthedocs.io) contract (`regression_passenger/schemas.py`) before writing it, so a dataset that breaks its contract is never saved.

| Layer | File | Built by | Rows | What happens |
|---|---|---|---|---|
| raw | `data/raw/*.csv` | `dvc add` | 4,627,520 | Original files, versioned with DVC (ANAC may revise published files) |
| interim | `data/interim/departures.parquet` | `build_interim` | 1,570,473 | Scope: commercial aviation, departures only, passenger service types J/G/B/C, deduplicated by business key |
| processed | `data/processed/departures.parquet` | `build_processed` | 1,555,532 | Target added; zero-passenger flights and rows with missing values excluded; only pre-departure columns, with explicit types |

### Key data decisions

- **Target**: total boarded passengers per departure (local + domestic connection + international connection).
- **Zero-passenger flights excluded (11,946; 0.76%)**: within passenger service types, zero passengers is a reporting failure, not demand (e.g. a 17-day window in Sep/2024 for one airline). The target is never imputed.
- **Rows with missing values excluded (2,995; 0.19%)**: almost all are a single small-aircraft operation at one airport that reports no scheduled time. Those flights fall outside the problem definition (flights with a scheduled departure). Known limitation: this segment is almost absent from training.
- **Leakage guard**: only columns known before departure are kept (10 of 27). Actual times, runway, stand, cargo and the passenger counts that sum to the target are dropped, and the processed contract (`strict=True`) rejects them if they come back.
- **Encoding of categorical features** is left to the model pipeline, fitted on training data only.

### Reproducing the data

```bash
uv sync                # create the environment from uv.lock
uv run dvc pull        # fetch data from the DVC remote (see note below)
uv run dvc repro       # rebuild only the stages whose inputs changed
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