# Monitoring January-May 2026: pre-registration

Written and committed **before** the monitoring runs; the order is in the git history.

## What is monitored

- **Model**: the champion (registered version 1), trained by `train_final` on every labelled flight up to December 2025. It is not retrained here.
- **Data**: ANAC RIMA files for January to May 2026 (published 2026-11-17), kept apart from the training data in `data/monitoring/raw/`, prepared with the same functions as the training pipeline.
- **Baseline**: route + aircraft type median, falling back to aircraft type, then the global median, fitted on the same data as the model.

## Expectations

| Quantity | Expected | Basis |
|---|---|---|
| Gain over the baseline | negative every month (interval below zero), around -1 to -2 passengers | backtest: -1.11 to -1.43; test: -1.89 |
| Model MAE | 17 to 21 | backtest quarters 16.98 to 19.68; test 17.05; January is high season |
| Median bias (predicted - actual) | negative, becoming more negative from January to May | no time feature; passenger numbers kept growing in 2026 |
| Passengers per flight vs the same month of 2025 | higher | same reason |
| Feature drift (PSI) | below 0.1 for most features; airline and aircraft type may shift moderately (fleet changes) | |
| Data quality | zero-passenger share near the training period's 0.76%, missing values near 0.19%, implausible counts near 0.08%; more than twice those shares is a data quality alert, read separately from model performance | Phase 5 and 6 |

## Fallback to the baseline (decision rule)

Route + aircraft pairs never seen in the model's training data get the baseline's prediction instead of the model's **only if**, pooled over the five months, the 95% day-block bootstrap interval of (MAE with fallback - MAE of the model) lies **entirely below zero**. Otherwise the API keeps using the model for every flight, and the result is reported as it is.

## What these months do not change

The model is not changed based on these results. Retraining goes through its own procedure (champion/challenger), and the promotion rule of the registry.