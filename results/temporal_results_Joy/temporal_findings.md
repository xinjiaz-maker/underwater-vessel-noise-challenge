# Temporal Feature Engineering: XGBoost Results

## 1. Objective

This experiment evaluates whether engineered temporal acoustic features improve XGBoost's ability to predict the proportion of underwater acoustic energy attributable to synthetically added vessel noise.

## 2. Feature Engineering

The original dataset contains 87,113 synthetic observations, each with 375 acoustic measurements representing 15 minutes across 25 frequency bands.

Three temporal features were engineered for each frequency band:

- **Temporal slope:** Measures the overall increase or decrease in acoustic level over the 15-minute observation window.
- **Mean absolute change:** Measures the average absolute change in acoustic level between consecutive minutes.
- **Maximum absolute change:** Measures the largest absolute change in acoustic level between consecutive minutes.

This generated 75 additional temporal features, increasing the total number of predictors from 375 to 450.

## 3. Methodology

XGBoost regression models were trained using the original acoustic measurements and different combinations of engineered temporal features.

All models used the same hyperparameters and site-based data split:

- **Training:** Six monitoring sites (61,646 observations).
- **Validation:** Saldhana Bay (8,850 observations).
- **Reserved test:** St Croix Island (16,617 observations).

XGBoost hyperparameters:

- `n_estimators=300`
- `max_depth=6`
- `learning_rate=0.05`
- `subsample=0.8`
- `colsample_bytree=0.8`
- `random_state=42`

Performance was evaluated using Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE).

## 4. Validation Results

| Model | Features | RMSE | MAE | RMSE Improvement |
|---|---:|---:|---:|---:|
| Baseline | 375 | 0.164482 | 0.129821 | — |
| Slopes Only | 400 | 0.158705 | 0.120275 | 3.51% |
| Mean Changes Only | 400 | 0.174110 | 0.123248 | -5.85% |
| Max Changes Only | 400 | 0.136060 | 0.096366 | 17.28% |
| **All Temporal** | **450** | **0.126262** | **0.089502** | **23.24%** |

The combined temporal feature model achieved the lowest validation RMSE, improving performance by 23.24% compared with the baseline. MAE also decreased from 0.129821 to 0.089502, representing approximately a 31.06% reduction.

## 5. Feature Importance

XGBoost feature-importance analysis identified maximum absolute acoustic changes as particularly influential.

The four highest-ranked features were:

| Feature | Importance |
|---|---:|
| `max_change_3162.3` | 0.114981 |
| `max_change_1258.9` | 0.061598 |
| `max_change_2511.9` | 0.034975 |
| `max_change_794.3` | 0.031122 |

Fourteen of the 20 highest-ranked features were engineered maximum-change features.

These results suggest that abrupt changes in acoustic levels provide useful predictive information within the synthetic dataset.

## 6. Interpretation

The ablation study demonstrated that maximum-change features produced the largest improvement among the individual temporal feature groups, reducing RMSE by 17.28%.

Temporal slopes produced a smaller improvement of 3.51%, while mean-change features alone increased RMSE by 5.85%.

However, combining all three feature groups produced the best overall performance, suggesting that different representations of temporal behavior may provide complementary predictive information.

## 7. Limitations and Next Steps

**Status: Preliminary validation results.**

The experiments were conducted using synthetic vessel-noise observations. Maximum-change features may capture abrupt changes associated with artificial vessel-noise injection rather than acoustic characteristics that generalize to naturally occurring vessel sounds.

Additionally, the site-based validation strategy does not necessarily prevent the reuse of vessel recordings across training and validation observations.

Future work includes:

- Developing spectral acoustic features.
- Comparing temporal, spectral, and combined feature sets.
- Investigating whether maximum-change features capture synthetic injection boundaries.
- Evaluating the finalized model on the reserved St Croix Island test site.

The independent test set has not yet been evaluated as part of this feature-engineering experiment.