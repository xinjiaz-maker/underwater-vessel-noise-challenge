from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error

project_dir = Path(__file__).resolve().parent.parent
data = pd.read_parquet(project_dir / "data" / "synthetic" / "vtuad_synthetic_final.parquet")
print(data.shape)

def build_temporal_features(data):
    temporal = pd.DataFrame(index=data.index)
    bands = [col.replace("m01_TOL_", "") for col in data.columns if col.startswith("m01_TOL_")]
    minutes = np.arange(1, 16, dtype=float)

    for band in bands:
        cols = [f"m{m:02d}_TOL_{band}" for m in range(1, 16)]
        values = data[cols].to_numpy(dtype=float)
        valid = np.isfinite(values)
        count = valid.sum(axis=1)
        x_mean = np.divide((valid * minutes).sum(axis=1), count, out=np.full(len(data), np.nan), where=count > 0)
        y_mean = np.divide(np.where(valid, values, 0).sum(axis=1), count, out=np.full(len(data), np.nan), where=count > 0)
        dx = minutes - x_mean[:, None]
        dy = np.where(valid, values - y_mean[:, None], 0)
        numerator = (np.where(valid, dx, 0) * dy).sum(axis=1)
        denominator = (np.where(valid, dx, 0) ** 2).sum(axis=1)
        temporal[f"slope_{band}"] = np.divide(numerator, denominator, out=np.full(len(data), np.nan), where=denominator > 0)
        differences = np.abs(np.diff(values, axis=1))
        valid_pairs = np.isfinite(differences)
        pair_count = valid_pairs.sum(axis=1)
        temporal[f"mean_change_{band}"] = np.divide(np.where(valid_pairs, differences, 0).sum(axis=1), pair_count, out=np.full(len(data), np.nan), where=pair_count > 0)
        temporal[f"max_change_{band}"] = np.where(pair_count > 0, np.where(valid_pairs, differences, -np.inf).max(axis=1), np.nan)
    return temporal

temporal_features = build_temporal_features(data)
temporal_path = project_dir / "data" / "processed" / "temporal_features.parquet"
temporal_path.parent.mkdir(parents=True, exist_ok=True)
temporal_features.to_parquet(temporal_path, index=False)
print("Feature table shape:", temporal_features.shape)
print(temporal_features.head())
print(temporal_features.isna().sum().sort_values(ascending=False).head())
print("Total missing values:", temporal_features.isna().sum().sum())
print("Infinite values:", np.isinf(temporal_features.to_numpy()).sum())
print("Duplicate feature names:", temporal_features.columns.duplicated().sum())
acoustic_cols = [col for col in data.columns if col.startswith("m") and "_TOL_" in col]
print("Number of acoustic columns:", len(acoustic_cols))
print("Other columns:", data.columns.difference(acoustic_cols).tolist())

X_baseline = data[acoustic_cols].copy()
X_temporal = pd.concat([X_baseline, temporal_features], axis=1)
y = data["share_added_vessel"]
print("Baseline features:", X_baseline.shape)
print("Temporal features:", X_temporal.shape)
print("Target:", y.shape)

manifest = pd.read_csv(project_dir / "data" / "synthetic" / "vtuad_synthetic_final_manifest.csv")
print("Manifest shape:", manifest.shape)
print("\nManifest columns:")
print(manifest.columns.tolist())
print("\nFirst five rows:")
print(manifest.head())
print("Acoustic dataset rows:", len(data))
print("Manifest rows:", len(manifest))
print("\nSample ID in acoustic dataset:", "sample_id" in data.columns)
print("Sample ID in manifest:", "sample_id" in manifest.columns)

ids_match = (data["sample_id"].astype(str).reset_index(drop=True).equals(manifest["sample_id"].astype(str).reset_index(drop=True)))
print("Sample IDs match in order:", ids_match)
print("Duplicate data IDs:", data["sample_id"].duplicated().sum())
print("Duplicate manifest IDs:", manifest["sample_id"].duplicated().sum())
print("Number of monitoring sites:", manifest["site"].nunique())
print("\nObservations per site:")
print(manifest["site"].value_counts())

VAL_SITE = "13 Saldhana Bay"
TEST_SITE = "5 St Croix Island"
site = manifest["site"]
train_mask = ~site.isin([VAL_SITE, TEST_SITE])
val_mask = site.eq(VAL_SITE)
test_mask = site.eq(TEST_SITE)
print("Training observations:", train_mask.sum())
print("Validation observations:", val_mask.sum())
print("Testing observations:", test_mask.sum())
train_sites = set(site[train_mask])
val_sites = set(site[val_mask])
test_sites = set(site[test_mask])
assert train_sites.isdisjoint(val_sites)
assert train_sites.isdisjoint(test_sites)
assert val_sites.isdisjoint(test_sites)

X_train_base = X_baseline.loc[train_mask]
X_val_base = X_baseline.loc[val_mask]
X_train_temp = X_temporal.loc[train_mask]
X_val_temp = X_temporal.loc[val_mask]
y_train = y.loc[train_mask]
y_val = y.loc[val_mask]

def train_xgboost(X_train, y_train):
    model = Pipeline([("impute", SimpleImputer(strategy="median")), ("regressor", XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=-1))])
    model.fit(X_train, y_train)
    return model
print("Training baseline XGBoost...")
baseline_model = train_xgboost(X_train_base, y_train)
print("Training temporal XGBoost...")
temporal_model = train_xgboost(X_train_temp, y_train)

results = []
for name, model, X_val in [("Baseline XGBoost", baseline_model, X_val_base), ("Temporal XGBoost", temporal_model, X_val_temp)]:
    predictions = np.clip(model.predict(X_val), 0, 1)
    results.append({"Model": name, "RMSE": np.sqrt(mean_squared_error(y_val, predictions)), "MAE": mean_absolute_error(y_val, predictions)})
results_df = pd.DataFrame(results)
print("\nXGBoost Validation Comparison:")
print(results_df.to_string(index=False))
baseline_rmse = results_df.loc[0, "RMSE"]
temporal_rmse = results_df.loc[1, "RMSE"]
improvement = ((baseline_rmse - temporal_rmse) / baseline_rmse) * 100
print(f"\nRMSE improvement: {improvement:.2f}%")
xgb = temporal_model.named_steps["regressor"]
importance = pd.DataFrame({"Feature": X_temporal.columns, "Importance": xgb.feature_importances_})
importance = importance.sort_values("Importance", ascending=False)
print("\nTop 20 Most Important Features:")
print(importance.head(20).to_string(index=False))

slope_cols = [col for col in temporal_features.columns if col.startswith("slope_")]
mean_cols = [col for col in temporal_features.columns if col.startswith("mean_change_")]
max_cols = [col for col in temporal_features.columns if col.startswith("max_change_")]
feature_sets = {"Slopes Only": slope_cols, "Mean Changes Only": mean_cols, "Max Changes Only": max_cols}
for name, cols in feature_sets.items():
    print(name, len(cols))

ablation_results = []

for name, cols in feature_sets.items():
    X_experiment = pd.concat([X_baseline, temporal_features[cols]], axis=1)
    X_train = X_experiment.loc[train_mask]
    X_val = X_experiment.loc[val_mask]
    print(f"\nTraining {name}...")
    model = train_xgboost(X_train, y_train)
    predictions = np.clip(model.predict(X_val), 0, 1)
    rmse = np.sqrt(mean_squared_error(y_val, predictions))
    mae = mean_absolute_error(y_val, predictions)
    ablation_results.append({"Model": name, "Features": X_experiment.shape[1], "RMSE": rmse, "MAE": mae})
ablation_df = pd.concat([pd.DataFrame([{"Model": "Baseline", "Features": 375, "RMSE": 0.164482, "MAE": 0.129821}, {"Model": "All Temporal", "Features": 450, "RMSE": 0.126262, "MAE": 0.089502}]), pd.DataFrame(ablation_results)], ignore_index=True)
print("\nTemporal Feature Ablation Results:")
print(ablation_df.sort_values("RMSE").to_string(index=False))

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)
baseline_rmse = ablation_df.loc[ablation_df["Model"] == "Baseline", "RMSE"].iloc[0]
ablation_df["RMSE_Improvement_Pct"] = ((baseline_rmse - ablation_df["RMSE"]) / baseline_rmse) * 100
ablation_df.to_csv(results_dir / "temporal_ablation_results.csv",index=False)
print("Temporal ablation results saved successfully!")