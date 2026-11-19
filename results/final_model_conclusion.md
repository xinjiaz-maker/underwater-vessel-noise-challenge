
## 14. What We Found

- **Models compared:** We trained Mean Baseline, Ridge Regression, Random Forest, and XGBoost to predict synthetic vessel-energy fractions.
- **Best model:** XGBoost achieved the lowest validation RMSE of 0.1645, compared with 0.2807 for the Mean Baseline.
- **Held-out test site:** On 5 St Croix Island, the selected model achieved MAE = 0.1269, RMSE = 0.1620, and R² = 0.6645.
- **Feature importance:** We examined the acoustic frequency bands most important to Random Forest predictions.
- **Hyperparameter tuning:** We tested different XGBoost configurations using validation RMSE.
- **Error analysis:** We examined prediction errors to investigate model accuracy and bias.
- **Generalization:** In an additional experiment, Ridge Regression achieved RMSE = 0.3046 on the held-out site 1 Richards Bay.

## A Few Limitations

- Our dataset contains synthetic vessel-noise mixtures rather than verified real-world vessel-energy measurements.
- Some background recordings may already contain vessel noise.
- Model performance may vary across monitoring sites and different vessel recordings.
- Random Forest was trained on up to 30,000 samples to reduce training time.
- The test site was examined during development, so its results should not be treated as a completely untouched final evaluation.
- Our experiments do not establish performance on the competition's hidden test dataset.

## Conclusion

We developed and compared regression models to estimate the contribution of synthetic vessel noise from underwater acoustic measurements.

We evaluated baseline models, trained and tuned XGBoost, investigated acoustic feature importance, and analyzed prediction errors.

Our best validation model was **XGBoost**, with RMSE = **0.1645**. Its held-out test RMSE was **0.1620**.

These experiments provide a reproducible machine-learning comparison using the group's synthetic acoustic dataset. Further testing with unseen vessel recordings and independent real-world labels is needed to establish broader generalization.
