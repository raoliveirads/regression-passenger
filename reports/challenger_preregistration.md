# Champion vs. challenger: pre-registration

Written and committed before the first run of the challenger stage.

## Design

- Champion: the production model (registry version 2, `models/final_model.skops`
  and `models/baseline.json`), trained on flights up to December 2025.
- Challenger: the same configuration (`params.yaml`, `final_model`), retrained on
  the same flights plus January and February 2026 (monitoring data, prepared by
  `monitor.prepare_month`).
- Evaluation: March, April and May 2026, seen by neither model. Both predict as
  the API serves (`fallback.predict_with_fallback`).
- Metric: MAE(challenger) - MAE(champion), 95% day-block bootstrap interval
  (2,000 resamples), pooled over the three months and per month.

## Decision rule

Adopt retraining if the pooled interval is entirely below zero and no month has
its interval entirely above zero. Otherwise keep the champion. Implemented in
`challenger.decide`; the verdict is written to `reports/challenger.json`.

If adopted, the production model is retrained on every month up to May 2026
(the procedure is what is evaluated here, not the challenger file).

## Expectations

- Pooled difference between -0.5 and +0.2 passengers. A clear gain is not
  expected: the champion's median bias in March-May is already small (-0.05,
  -1.53, -0.42), and the challenger learns from January and February, the two
  months with the highest year-over-year growth (+6.3% and +7.6%), so it may
  overshoot the slower growth that followed.
- In favour of the challenger: fewer flights with a route + aircraft pair it
  never saw (the aircraft type drift of 2026).
- Most likely verdict: no clear difference, champion kept.