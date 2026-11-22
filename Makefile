# Shortcuts for the commands documented in the README. Every target runs
# through uv, so it uses the locked environment (uv.lock).

.DEFAULT_GOAL := help
.PHONY: help setup lint format test coverage data mlflow-ui api export-model docker-build docker-run

help: ## List the available commands
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup: ## Install the environment, git hooks and the notebook filter (once per clone)
	uv sync
	uv run pre-commit install
	uv run nbstripout --install --attributes .gitattributes
	git config filter.nbstripout.extrakeys "metadata.kernelspec metadata.language_info metadata.vscode"
	git config filter.nbstripout.clean "$$(git config --get filter.nbstripout.clean) --keep-output"
	git config diff.ipynb.textconv "$$(git config --get diff.ipynb.textconv) --keep-output"

lint: ## Check lint and formatting (what CI runs)
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix lint issues that are safe to fix, then format
	uv run ruff check --fix .
	uv run ruff format .

test: ## Run the unit tests
	uv run pytest -q

coverage: ## Run the unit tests with a coverage report
	uv run pytest -q --cov=regression_passenger --cov-report=term-missing

data: ## Rebuild the data pipeline stages whose inputs changed
	uv run dvc repro

mlflow-ui: ## Open the MLflow UI on port 5001 (5000 is taken by AirPlay on macOS)
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

api: ## Run the prediction API locally on port 8000 (serves @champion)
	uv run uvicorn regression_passenger.api:app --port 8000

export-model: ## Copy the @champion model and its baseline table to build/serving
	uv run python -m regression_passenger.modeling.export_model

docker-build: export-model ## Build the API image with the exported champion
	docker build --target serving -t passenger-forecast-api .

docker-run: ## Run the API image on port 8000
	docker run --rm -p 8000:8000 --name passenger-forecast-api passenger-forecast-api