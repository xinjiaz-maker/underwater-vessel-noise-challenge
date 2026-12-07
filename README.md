# Underwater Vessel Noise Prediction Using Machine Learning

**DSCI 550 — Project 2**  
**Competition:** [French Embassy Underwater Vessel Noise Challenge (Zindi)](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)

**Team:** Xinjia Zheng, Joy Ndamukunda, Chloe Crounse, and Samira Kazimi

## Project overview

Underwater acoustic recordings contain noise from vessels as well as waves, weather, and other sources. Our project explores machine-learning models that estimate the fraction of acoustic energy contributed by a **controlled, artificially added vessel component** in a 15-minute window. The estimates are based on synthetic mixtures; they are **not verified real-world vessel-noise labels**.

## Data and workflow

1. **Explore real acoustic records:** approximately 1.7 million unlabeled records from ten South African monitoring sites, with frequency-band measurements and quality caveats.
2. **Prepare background windows:** construct and screen 15-minute windows (25 bands × 15 minutes = 375 measurements per window).
3. **Explore and engineer acoustic features:** investigate frequency-band statistics and temporal patterns.
4. **Generate synthetic examples:** combine prepared background windows with vessel recordings and record controlled-addition targets, provenance, and quality flags.
5. **Train regression models:** compare a mean-prediction baseline, Ridge Regression, Random Forest, and XGBoost; investigate tuning and feature importance.
6. **Evaluate:** compare MAE, RMSE, R², a synthetic competition-style score (`1 - RMSE`), and ROC AUC for detecting a *controlled synthetic addition*. Use held-out site experiments to explore generalization.

## Repository layout

| Path | Contents |
| --- | --- |
| `notebooks/` | Acoustic exploration, preprocessing, feature exploration, synthetic data generation, and vessel-audio exploration notebooks |
| `modeling/` | Modeling notebook and generated figures |
| `results/` | Small evaluation tables, summaries, and production reports |
| `docs/` | Data dictionary, station and recorder metadata, synthetic-data handoff notes |
| `data/raw/` | Original acoustic and vessel audio data (**local only**) |
| `data/processed/` | Prepared windows and intermediate caches (**local only**) |
| `data/synthetic/` | Final synthetic training dataset and associated files (**local only**) |
| `report/` | Final report/presentation when prepared |

## Local setup

Use Python with the packages listed in `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The macOS XGBoost installation may require OpenMP (`brew install libomp`). In VS Code, select the `.venv` kernel for notebooks.

**Data access:** Large datasets are not included in Git. Obtain the files through authorized team/project access. The South African acoustic source package does not itself grant redistribution permission; verify the data-use terms before sharing. See `docs/DATA_DICTIONARY.md` and the original data documentation.

To run the modeling notebook, place these three files in `data/synthetic/`:

- `vtuad_synthetic_final.parquet`
- `vtuad_synthetic_final_manifest.csv`
- `vtuad_synthetic_final_qc.csv`

Then open `modeling/DSCI550_Vessel_Noise_Modeling_Starter.ipynb` in VS Code. If the notebook is executed with `modeling/` as its working directory, its data root should be `Path('../data/synthetic')`; if executed from the repository root, use `Path('data/synthetic')`. Check `Path.cwd()` if a file is not found.

**Reproducibility note:** Some data-generation notebooks were developed in different local directory layouts. Verify and update their file paths before claiming an end-to-end `Run All` works from a fresh clone. Do not regenerate synthetic data unless input access, permissions, and path dependencies are established.

### Combined Feature Engineering

The notebook `notebooks/07_spectral_features_vtuad.ipynb`
independently generates temporal, spectral, and statistical
features from the VTUAD synthetic dataset.

To run the notebook:

1. Download the VTUAD synthetic dataset and manifest.
2. Update `vtuad_folder` to match your local dataset path.
3. Restart the kernel and run all cells.

The notebook does not require running the individual temporal
or spectral feature engineering scripts beforehand.

Comparison tables and evaluation figures are saved in
`results/spectral_results_Chloe/`.

## Models and evaluation

The modeling notebook investigates:

- Mean Baseline and Ridge Regression
- Random Forest Regression
- XGBoost and additional hyperparameter configurations
- Feature importance and prediction-error plots
- Validation and held-out monitoring-site evaluation
- A synthetic competition-style metric (`1 - RMSE`)
- ROC AUC for discriminating samples with versus without a *controlled vessel addition*

Metrics from local synthetic experiments are **not official Zindi leaderboard scores**. We select models using validation data and distinguish these findings from evaluation on unseen vessels or the competition's hidden test set. Refer to notebook outputs and `results/` for numerical findings; some experiments may be revised before final submission.

## Data Download & Setup

The datasets required to run this project are stored separately from GitHub due to their size.

**Google Drive:**  
https://drive.google.com/drive/folders/1rton9Lrv2pnh2oiLZq2ThJiWkXDsFrrC

### 1. Download the synthetic training data

Navigate to `VTUAD/batch_output_final/` in Google Drive and download:

- `vtuad_synthetic_final.parquet`
- `vtuad_synthetic_final_manifest.csv`
- `vtuad_synthetic_final_qc.csv`

### 2. Organize the files

Place these files in the following directory within the downloaded GitHub repository:

```
data/synthetic/
├── vtuad_synthetic_final.parquet
├── vtuad_synthetic_final_manifest.csv
└── vtuad_synthetic_final_qc.csv
```

### 3. Install dependencies

From the repository root, run:

```bash
python3 -m pip install -r requirements.txt
```

### 4. Run feature engineering

```bash
python notebooks/06_temporal_feature_engineering.py
python notebooks/08_spectral_feature_engineering.py
```

The synthetic dataset is used for feature engineering and model training. Reproducing the earlier raw-data preparation and full VTUAD synthesis stages requires additional source data and setup.

### Combined Feature Engineering Results

We compared six feature combinations using consistent
XGBoost settings and the same validation site.

| Feature combination | Features | Validation RMSE |
|---|---:|---:|
| Raw measurements | 375 | 0.1645 |
| Raw + temporal | 450 | 0.1263 |
| Raw + Chloe's features | 505 | 0.0981 |
| Raw + temporal + Chloe's features | 580 | 0.0854 |
| Raw + Joy's full feature set | 453 | 0.0994 |
| All features combined | 583 | 0.0848 |

The combined 583-feature model achieved a 48.4% reduction
in validation RMSE compared with the raw measurements.

![Feature comparison](results/spectral_results_Chloe/feature_set_comparison.png)
- [Combined Feature Engineering Notebook](notebooks/07_spectral_features_vtuad.ipynb)
- [Combined Feature Engineering Results](results/spectral_results_Chloe/)

### Generalization to Unfamiliar Vessels

An additional experiment held out 20% of vessel identities
to investigate generalization to unfamiliar vessels.

The combined 580-feature model achieved the lowest RMSE
of 0.1025 on unfamiliar vessel windows among the four
feature combinations evaluated.

![Vessel generalization](results/spectral_results_Chloe/seen_vs_unseen_vessels.png)

The 583-feature model requires further evaluation on
held-out sites and unfamiliar vessels.

These results are based on synthetic acoustic mixtures
and are not official competition leaderboard scores.

## Limitations

- Targets reflect synthetic mixing assumptions rather than verified physical-acoustic ground truth.
- Background windows may already contain vessel noise.
- Performance may shift across sites and previously unseen vessels.
- Site-based holdouts alone do not establish generalization to unseen vessel identities.
- Original acoustic data have access and redistribution restrictions.
