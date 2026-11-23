# Temporal and Spectral Feature Engineering: XGBoost Results

**Project:** Predicting Underwater Vessel Noise Using Machine Learning  
**Course:** DSCI 550  
**Status:** Completed feature engineering and held-out site evaluation

## 1. Objective

This analysis evaluates whether temporal and spectral feature engineering improves XGBoost's ability to predict the proportion of underwater acoustic energy attributable to synthetically added vessel noise.

The original XGBoost model used 375 acoustic measurements. This experiment developed 78 additional features to capture temporal changes and spectral energy distributions, increasing the total number of predictors to 453.

## 2. Dataset

The synthetic dataset contains 87,113 observations collected from background acoustic measurements across eight monitoring sites.

Each observation consists of 15 minutes of acoustic measurements across 25 frequency bands, producing 375 original predictors.

The target variable, `share_added_vessel`, represents the proportion of acoustic energy attributable to the artificially added vessel-noise component.

## 3. Feature Engineering

### 3.1 Temporal Features

Three temporal features were generated for each of the 25 frequency bands, producing 75 additional predictors:

- **Temporal slope:** Measures the overall increase or decrease in acoustic levels across the 15-minute observation window.
- **Mean absolute change:** Calculates the average absolute difference between consecutive minute-level measurements.
- **Maximum absolute change:** Identifies the largest absolute change between consecutive minutes.

These features capture temporal acoustic behavior that may be difficult for XGBoost to identify directly from individual measurements.

### 3.2 Spectral Features

Three additional features were developed to characterize the distribution of acoustic energy across frequency bands:

- **Spectral centroid:** Measures the energy-weighted center of the frequency distribution.
- **Spectral spread:** Measures the dispersion of acoustic energy around the spectral centroid.
- **Spectral entropy:** Measures how evenly acoustic energy is distributed across the 25 frequency bands.

Acoustic