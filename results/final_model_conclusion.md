
# Final Model Findings and Conclusion

## What We Found

### Data Exploration and Synthetic Data Generation

For our data exploration and synthetic data generation, Sandra started with approximately 1.7 million unlabeled acoustic records from ten monitoring sites along South Africa's coastline. We then prepared 15-minute windows, each containing 25 frequency bands, which gave us 375 original acoustic measurements per window.

One of our biggest challenges was that we didn't know how much of the recorded sound actually came from vessels. Basically, we had a lot of acoustic data but no verified labels that we could use to directly train a supervised learning model.

To address this, Chloe explored synthetic data generation using vessel recordings from HearMyShip. Our initial experiments showed promising results, but we noticed that the models struggled when introduced to unfamiliar vessel recordings.

Sandra then expanded our approach using VTUAD, which allowed us to incorporate a much larger variety of vessel recordings and generate 87,113 synthetic samples with known added vessel-energy contributions.

### Model Development

Once we had our synthetic dataset, Samira began experimenting with different machine learning models:

- Mean Baseline
- Ridge Regression
- Random Forest
- XGBoost

Using the original 375 acoustic measurements, XGBoost performed the best in our initial validation experiments, achieving an RMSE of 0.1645 compared with 0.2807 for the Mean Baseline.

We then experimented with different XGBoost hyperparameter configurations using validation RMSE. We also looked at which acoustic frequency bands were most important to our Random Forest predictions and explored prediction errors to better understand the accuracy of our models and also figure out whether there were any patterns of bias.

From there, we were curious whether we could improve our results by giving the models more information about the acoustic patterns within each window.

### Feature Engineering

Rather than relying only on the original measurements, we wanted to see if we could capture more meaningful characteristics of the acoustic data.

Joy developed 75 temporal features and three additional spectral features, while Chloe developed 130 features capturing acoustic energy, variability, peak sound levels, frequency relationships, and data quality.

We then wanted to see how well these different features worked individually and whether combining them would improve our results even further.

To keep the comparison consistent, we used the same XGBoost settings and validation site (Saldanha Bay) across six feature combinations.

| Feature combination | Features | Validation RMSE | Validation MAE |
|---|---:|---:|---:|
| Raw measurements | 375 | 0.1645 | 0.1298 |
| Raw + Joy's temporal features | 450 | 0.1263 | 0.0895 |
| Raw + Chloe's features | 505 | 0.0981 | 0.0632 |
| Raw + Joy's temporal + Chloe's features | 580 | 0.0854 | 0.0550 |
| Raw + Joy's full feature set | 453 | 0.0994 | 0.0658 |
| All features combined | 583 | **0.0848** | **0.0542** |

All values in this table come from our combined feature engineering notebook. Joy's original experiment reported a slightly different validation RMSE of 0.0998 for the 453-feature combination.

What was really interesting was that combining both feature engineering approaches gave us better results than using either approach individually.

Our combined 583-feature model achieved a validation RMSE of 0.0848, which was approximately a 48.4% reduction compared with using the original measurements alone!

This ultimately suggests that the different features were capturing complementary information about the acoustic data.

### Generalization to Unfamiliar Sites

While improving our validation results was exciting, we also wanted to see how well our models would perform in a different acoustic environment.

In our initial modeling experiment, XGBoost achieved an RMSE of 0.1620, an MAE of 0.1269, and an R^2 of 0.6645 on the held-out St Croix Island site.

We then wanted to see whether our engineered features could improve performance on this same site. Joy evaluated the 453-feature model, which allowed us to compare its performance with our original model.

| Model | Test RMSE | Test MAE |
|---|---:|---:|
| Raw XGBoost | 0.1620 | 0.1269 |
| XGBoost with 453 features | 0.0955 | 0.0618 |

We saw approximately a 41% reduction in test RMSE after incorporating the engineered features.

We also explored site generalization in an earlier Ridge Regression experiment using Richards Bay as a held-out site. This resulted in an RMSE of 0.3046.

Through these experiments, it helped us better understand the importance of evaluating our models across different monitoring locations rather than only looking at performance within familiar environments.

### Generalization to Unfamiliar Vessels

Another question we had was whether our models were learning more general acoustic patterns or simply becoming familiar with the vessels they encountered during training.

To explore this, we randomly selected 20% of vessel identities and compared models trained with and without those vessels. We then evaluated both models on the same validation observations.

The results below represent RMSE on windows containing added vessel noise.

| Feature combination | Without vessel holdout | With vessel holdout |
|---|---:|---:|
| Raw measurements | 0.1748 | 0.1749 |
| Raw + Joy's temporal features | 0.1410 | 0.1438 |
| Raw + Chloe's features | 0.1118 | 0.1189 |
| Combined 580 features | **0.0991** | **0.1025** |

We noticed that the combination using Chloe's engineered features without Joy's temporal features experienced the largest increase in error when vessels were held out. However, it still performed better than the combination using only the raw and temporal features.

What was encouraging was that by combining the two approaches, it resulted in the lowest error among the four combinations evaluated; even when the selected vessels were excluded from training.

This was particularly interesting given the difficulties we encountered with unfamiliar vessels during our initial HearMyShip experiments.

## A Few Limitations

Although we were happy with our results, there are still several limitations to our approach.

- Our labels are based on synthetic mixtures rather than verified real-world vessel-energy measurements.
- Our background recordings may already contain vessel noise, meaning that a sample with no added vessel noise is not necessarily vessel-free.
- Our models may be picking up on characteristics of the synthetic mixing process rather than learning patterns that generalize to real underwater conditions.
- Acoustic environments can vary quite a bit between monitoring sites, and model performance may also vary across different vessel recordings.
- Random Forest was trained on up to 30,000 samples to reduce training time.
- Our held-out test site was examined during development, so its results should not be treated as a completely untouched final evaluation.
- Holding out vessel identities also reduced the amount of available training data.
- We only explored one random vessel holdout split.
- Our 583-feature model has not yet been evaluated on the held-out test site or in the unfamiliar-vessel experiment.

Important to note: our results are based on our local synthetic dataset and are not official Zindi leaderboard scores. We do not yet know how our models would perform on the competition's hidden test dataset.

## Future Directions

If we were to continue working on this project, we would be interested in:

- Evaluating our 583-feature model on additional monitoring sites and unfamiliar vessels.
- Repeating our vessel holdout experiment with different random splits.
- Exploring why certain frequency bands and acoustic characteristics were particularly informative.
- Improving our synthetic mixing approach to better represent real underwater conditions.
- Exploring additional time-series and deep learning approaches.
- Validating our models using independently labeled real-world acoustic data.

## Conclusion

Overall, this project gave us the opportunity to explore how machine learning could be applied to an environmental problem where labeled data is limited.

We started by trying to better understand the acoustic data, then explored how we could generate synthetic labels, train and tune different models, investigate feature importance, and improve our predictions through feature engineering.

One of our biggest takeaways was how much of a difference feature engineering made. Our initial XGBoost model achieved a validation RMSE of 0.1645, and by combining our different feature engineering approaches, we were able to reduce this to 0.0848.

We also learned that achieving a low prediction error doesn't necessarily mean that a model will perform well in a new environment. This is why we wanted to explore generalization across both monitoring sites and vessel identities.

While there is still a lot more we would like to investigate, our results were encouraging! They showed the potential of combining synthetic data generation, acoustic feature engineering, and machine learning. Our notebooks and saved results also provide a reproducible comparison of the different approaches we explored using our synthetic dataset.

With further research and real-world validation, we would love to see how approaches like ours could contribute to underwater acoustic monitoring! 
