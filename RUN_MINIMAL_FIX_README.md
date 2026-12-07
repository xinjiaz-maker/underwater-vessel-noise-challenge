# Minimal Run Fix

This update preserves the original feature-engineering formulas, modeling approach, hyperparameters, and previously saved historical evaluation results. The changes focus on making dataset paths more portable and documenting the required environment. **Previously saved metrics have not been independently recomputed or verified by this update.**

## Required data

Download the team's approved data files from Google Drive and place them in the repository as follows:

```text
data/synthetic/vtuad_synthetic_final.parquet
data/synthetic/vtuad_synthetic_final_manifest.csv
data/synthetic/vtuad_synthetic_final_qc.csv
```

These large datasets, as well as the raw South African/VTUAD audio, are **not included** in the GitHub repository ZIP.

## Environment setup

From the **repository root directory**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\activate` instead. On macOS, if XGBoost reports a missing OpenMP runtime, install it using `brew install libomp`.

## Run the 06 → 08 feature-engineering pipeline

Run these commands from the **repository root directory**, in this order:

```bash
python notebooks/06_temporal_feature_engineering.py
python notebooks/08_spectral_feature_engineering.py
```

- **06** reads `data/synthetic/vtuad_synthetic_final.parquet` and saves `data/processed/temporal_features.parquet`. It also saves `results/temporal_ablation_results.csv` when run from the repository root.
- **08** reads the original synthetic dataset, its manifest, and the temporal feature file produced by 06. It prints evaluation results and saves `feature_engineering_results.csv` in the **current working directory** (the repository root when run as shown above).
- The pipeline is designed to align temporal features with the original parquet data by row order. Do not independently reorder or replace the underlying data between steps.

## Running the updated notebooks

Two notebooks have had their data-path configuration updated; their intended modeling or feature-engineering logic has not been redesigned:

**`modeling/DSCI550_Vessel_Noise_Modeling_Starter.ipynb`**

- Locates `vtuad_synthetic_final.parquet` by checking `data/synthetic/` and `../data/synthetic/`.
- Open and run it with the working directory set to either the repository root or `modeling/`.
- Ensure the required data is present before attempting **Run All**.

**`notebooks/07_spectral_features_vtuad.ipynb`**

- Its active dataset folder is now `../data/synthetic` rather than a teammate's absolute local path.
- Run it with the working directory set to `notebooks/`; this relative path is dependent on the working directory.
- It reads the synthetic parquet and manifest and writes `vtuad_spectral_features.parquet` into `data/synthetic/`.
- Earlier computer-specific paths remain as **commented-out examples**; they are not the active path.

These path adjustments do not establish that every notebook in the repository is runnable without further raw input files or environment-specific setup.

## What remains unchanged, and results caveat

The core feature calculations, original model choices, hyperparameters, split definitions, and previously stored evaluation figures have not been intentionally changed as part of these path fixes. Notebooks other than the two named above have not been covered by this change summary.

**Important:** The existing scripts 06/08 include hard-coded *historical summary scores* in their output tables. Those numbers are not proof of a fresh evaluation. For newly computed metrics, use the predictions and evaluation values printed by the actual executed training code, and clearly distinguish those from historical figures.

## Reproducibility status

The repository structure and paths have been inspected, but a full clean-environment **Run All** / end-to-end training test has **not** been verified here because the required large data files were not part of the ZIP. Complete that test with the approved datasets before claiming full reproducibility.
