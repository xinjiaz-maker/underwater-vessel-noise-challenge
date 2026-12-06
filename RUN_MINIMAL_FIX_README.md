# Minimal Run Fix — English / 中文说明

This package preserves the original model logic, feature engineering formulas, hyperparameters, and source formatting. Only file paths, one intermediate file save, and two required packages have been changed. The existing historical evaluation numbers are **unchanged** and must not be presented as newly recomputed results.

此版本不改变你们的模型、算法、特征公式和代码风格。只修复读取文件路径、保存 06→08 所需的中间文件，并补充两个依赖。

## Required data / 需要先准备的数据

Download the team's approved data files from Google Drive and put them here (not included in GitHub because they are large):

```
data/synthetic/vtuad_synthetic_final.parquet
data/synthetic/vtuad_synthetic_final_manifest.csv
data/synthetic/vtuad_synthetic_final_qc.csv
```

**The ZIP alone does not contain these datasets or the raw South African/VTUAD audio.**

## Run 06 → 08 / 运行顺序

Run from the repository's root directory, in a terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python notebooks/06_temporal_feature_engineering.py
python notebooks/08_spectral_feature_engineering.py
```

Windows activation: `.venv\Scripts\activate`

06 saves `data/processed/temporal_features.parquet`. 08 reads it and the original dataset. They share exactly the same sample order because features were computed on the same parquet file. On Mac, if XGBoost reports missing OpenMP, run `brew install libomp`.

## What's unchanged / 未修改部分

All `.ipynb` notebooks, XGBoost model parameters, train/validation/test split rules, feature creation formulas, and previously saved results remain unchanged. Earlier raw-data notebooks may still require additional raw files and manual local path configuration; they **are not made one-click runnable** by these fixes.

The pre-existing code in 06/08 contains hard-coded historical summary scores. This minimal fix intentionally leaves them unchanged; always use the model predictions printed by the actual training commands to report newly computed metrics.
