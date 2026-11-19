# Test evaluation: pre-registration

Written and committed **before** the test target is read; the order is in the git history. Nothing below changes after the evaluation.

## What is evaluated

- **Model**: histogram gradient boosting with the hyperparameters tuned in Phase 8 (max_leaf_nodes 138, learning_rate 0.0343, max_iter 600, min_samples_leaf 150, l2_regularization 0.000171, absolute-error loss), without `seats` (improvement cycle) and without `days_since_start` (rolling-origin backtest), refitted on the whole development period (train + valid, January 2024 to September 2025).
- **Baseline**: median passengers by route + aircraft type, falling back to aircraft type, then to the global median, refitted on the same data.
- **Test period**: 2025-10-01 to 2025-12-31 (204,249 flights), read once.

## Expectations (from the four backtest folds)

| Quantity | Expected | Backtest basis |
|---|---|---|
| Model MAE | 17 to 20 passengers per flight | folds: 19.45, 19.68, 19.26, 16.98; closest analog (October-December 2024): 19.45 |
| Gain over the baseline | -1.1 to -1.5 | folds: -1.43, -1.12, -1.11, -1.28 |
| Median bias (predicted - actual) | slightly negative, -1 to -3 | no time feature: growth after training is not followed |

## Reading rules

1. **Primary result**: the gain's 95% day-block bootstrap interval. Entirely below zero: the model beats the baseline on the test period. Otherwise, it does not, and that is the result.
2. Values outside the expected ranges, in either direction, are reported and explained, not corrected.
3. Segments are read as description, not as a second chance: domestic vs international, and route + aircraft pairs seen vs never seen in development (expected weak spot, Phase 9).
4. Nothing is changed in the model, features or data after reading the test. Any later change is evaluated on data after December 2025, not on this test.