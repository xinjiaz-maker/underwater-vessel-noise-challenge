from pathlib import Path
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error

project_dir = Path(__file__).resolve().parent.parent

def build_spectral_features(data):
    bands = sorted([c.replace("m01_TOL_", "") for c in data.columns if c.startswith("m01_TOL_")], key=float)
    frequencies = np.array([float(b) for b in bands])
    if len(bands) != 25:
        raise ValueError("Expected 25 frequency bands")
    band_energies = []
    for band in bands:
        cols = [f"m{m:02d}_TOL_{band}" for m in range(1, 16)]
        levels = data[cols].to_numpy(dtype=float)
        energy = np.power(10.0, levels / 10.0)
        with np.errstate(invalid="ignore"):
            mean_energy = np.nanmean(energy, axis=1)
        band_energies.append(mean_energy)
    E = np.column_stack(band_energies)
    total_energy = np.nansum(E, axis=1)
    shares = np.divide(E, total_energy[:, None], out=np.zeros_like(E), where=total_energy[:, None] > 0)
    centroid = np.sum(shares * frequencies, axis=1)
    spread = np.sqrt(np.sum(shares * (frequencies - centroid[:, None]) ** 2, axis=1))
    safe_shares = np.where(shares > 0, shares, 1)
    entropy = -np.sum(shares * np.log(safe_shares), axis=1)/np.log(len(bands))
    return pd.DataFrame({"spectral_centroid": centroid, "spectral_spread": spread, "spectral_entropy": entropy}, index=data.index)

data = pd.read_parquet(project_dir / "data" / "synthetic" / "vtuad_synthetic_final.parquet")
spectral_features = build_spectral_features(data)
print("Original dataset:", data.shape)
print("Spectral features:", spectral_features.shape)
print(spectral_features.head())
print("Missing values:", spectral_features.isna().sum().sum())
print("Infinite values:", np.isinf(spectral_features.to_numpy()).sum())
print("\nSpectral feature summary:")
print(spectral_features.describe())

temporal_features = pd.read_parquet(project_dir / "data" / "processed" / "temporal_features.parquet")
print("Temporal features:", temporal_features.shape)
acoustic_cols = [col for col in data.columns if col.startswith("m") and "_TOL_" in col]
X_baseline = data[acoustic_cols].copy()
X_spectral = pd.concat([X_baseline, spectral_features], axis=1)
X_temporal = pd.concat([X_baseline, temporal_features], axis=1)
X_combined = pd.concat([X_baseline, temporal_features, spectral_features], axis=1)
y = data["share_added_vessel"]
print("Baseline:", X_baseline.shape)
print("Spectral:", X_spectral.shape)
print("Temporal:", X_temporal.shape)
print("Combined:", X_combined.shape)
manifest = pd.read_csv(project_dir / "data" / "synthetic" / "vtuad_synthetic_final_manifest.csv")
assert data["sample_id"].astype(str).reset_index(drop=True).equals(manifest["sample_id"].astype(str).reset_index(drop=True)), "Manifest and acoustic data are not aligned!"
VAL_SITE = "13 Saldhana Bay"
TEST_SITE = "5 St Croix Island"
site = manifest["site"]
train_mask = ~site.isin([VAL_SITE, TEST_SITE])
val_mask = site.eq(VAL_SITE)
test_mask = site.eq(TEST_SITE)
print("Training:", train_mask.sum())
print("Validation:", val_mask.sum())
print("Reserved test:", test_mask.sum())

def train_xgboost(X_train, y_train):
    model = Pipeline([("impute", SimpleImputer(strategy="median")), ("regressor", XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, objective="reg:squarederror", tree_method="hist", random_state=42, n_jobs=-1))])
    model.fit(X_train, y_train)
    return model
results = []
for name, X in [("Spectral XGBoost", X_spectral), ("Temporal + Spectral XGBoost", X_combined)]:
    print(f"\nTraining {name}...")
    model = train_xgboost(X.loc[train_mask], y.loc[train_mask])
    predictions = np.clip(model.predict(X.loc[val_mask]), 0, 1)
    rmse = np.sqrt(mean_squared_error(y.loc[val_mask], predictions))
    mae = mean_absolute_error(y.loc[val_mask], predictions)
    results.append({"Model": name, "Features": X.shape[1], "RMSE": rmse, "MAE": mae})
results_df = pd.DataFrame(results)
print("\nSpectral Feature Comparison:")
print(results_df.to_string(index=False))

model = train_xgboost(X.loc[train_mask], y.loc[train_mask])
if name == "Temporal + Spectral XGBoost":
    combined_model = model
xgb = combined_model.named_steps["regressor"]
importance = pd.DataFrame({"Feature": X_combined.columns, "Importance": xgb.feature_importances_})
importance = importance.sort_values("Importance", ascending=False)
print("\nTop 20 Combined Model Features:")
print(importance.head(20).to_string(index=False))
spectral_importance = importance[importance["Feature"].str.startswith("spectral_")]
print("\nSpectral Feature Importance:")
print(spectral_importance.to_string(index=False))

print("Training baseline model for final comparison...")
baseline_model = train_xgboost(X_baseline.loc[train_mask], y.loc[train_mask])
test_results = []
for name, model, X in [("Baseline XGBoost", baseline_model, X_baseline), ("Temporal + Spectral XGBoost", combined_model, X_combined)]:
    predictions = np.clip(model.predict(X.loc[test_mask]), 0, 1)
    rmse = np.sqrt(mean_squared_error(y.loc[test_mask], predictions))
    mae = mean_absolute_error(y.loc[test_mask], predictions)
    test_results.append({"Model": name, "RMSE": rmse, "MAE": mae})
test_results_df = pd.DataFrame(test_results)
print("\nIndependent Test Results:")
print(test_results_df.to_string(index=False))
baseline_test_rmse = test_results_df.loc[0, "RMSE"]
combined_test_rmse = test_results_df.loc[1, "RMSE"]
improvement = ((baseline_test_rmse - combined_test_rmse)/baseline_test_rmse) * 100
print(f"\nTest RMSE improvement: {improvement:.2f}%")

results = pd.DataFrame([["Baseline", 375, 0.164482, 0.129821, 0.161955, 0.126873], ["Temporal", 450, 0.126262, 0.089502, None, None], ["Spectral", 378, 0.155931, 0.110883, None, None], ["Temporal + Spectral", 453, 0.099761, 0.065954, 0.095518, 0.061792]], columns=["Model", "Features", "Validation_RMSE", "Validation_MAE", "Test_RMSE", "Test_MAE"])
results["Validation_RMSE_Improvement_Pct"] = ((0.164482 - results["Validation_RMSE"]) / 0.164482)*100
results["Test_RMSE_Improvement_Pct"] = ((0.161955 - results["Test_RMSE"]) / 0.161955) * 100
results_dir = project_dir / "results"
results_dir.mkdir(parents=True, exist_ok=True)
results.to_csv(results_dir / "feature_engineering_results.csv", index=False)
print("Results CSV created successfully!")