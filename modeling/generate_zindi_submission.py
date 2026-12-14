"""Generate a Zindi submission using the DSCI 550 team's baseline XGBoost pipeline.

The competition is closed as of 2026-12-13; this script is for reproducibility
and for upload only if Zindi explicitly permits post-deadline evaluation.

Uses the original raw 375-acoustic-feature XGBoost settings from the team's
DSCI550_Vessel_Noise_Modeling_Starter.ipynb. Fits on all available synthetic
samples for final inference; this is not the identical site-held-out evaluation
experiment reported in the paper.

score_added_vessel is set to the fitted regressor's output as an unsupervised
continuous detection proxy. It is NOT an independently trained/calibrated
vessel-presence classifier. Improve that output if the competition requires it.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True, type=Path,
                        help='vtuad_synthetic_final.parquet')
    parser.add_argument('--test', required=True, type=Path, help='Zindi Test.csv')
    parser.add_argument('--sample', required=True, type=Path, help='sample_submission.csv')
    parser.add_argument('--output', type=Path, default=Path('submission.csv'))
    args = parser.parse_args()

    train = pd.read_parquet(args.train)
    test = pd.read_csv(args.test)
    sample = pd.read_csv(args.sample)
    features = [c for c in test.columns if c.startswith('m') and '_TOL_' in c]
    if len(features) != 375:
        raise ValueError(f'Expected 375 test acoustic columns, got {len(features)}')
    missing = [c for c in features if c not in train.columns]
    if missing:
        raise ValueError(f'Training data missing {len(missing)} test features: {missing[:5]}')
    if 'share_added_vessel' not in train.columns:
        raise ValueError('Missing training target share_added_vessel')
    if len(test) != len(sample) or not test['ID'].equals(sample['ID']):
        raise ValueError('Test and sample submission IDs must match in order')
    if test['ID'].isna().any() or not test['ID'].is_unique:
        raise ValueError('Test contains missing or duplicate IDs')

    X = train.loc[:, features].astype('float32')
    y = pd.to_numeric(train['share_added_vessel'], errors='coerce')
    valid = y.notna() & np.isfinite(y) & y.between(0, 1)
    if not valid.all():
        print('Skipping', (~valid).sum(), 'rows with invalid target values')
    X = X.loc[valid].replace([np.inf, -np.inf], np.nan)
    y = y.loc[valid]
    X_test = test.loc[:, features].astype('float32').replace([np.inf, -np.inf], np.nan)
    print(f'Training on {len(X):,} samples; predicting {len(X_test):,} official test rows')

    model = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('regressor', XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            objective='reg:squarederror', tree_method='hist',
            random_state=42, n_jobs=-1)),
    ])
    model.fit(X, y)
    share = np.clip(model.predict(X_test), 0, 1)
    # A continuous proxy for the presence of an added vessel. This is not
    # independently trained/calibrated; the regression target is nonnegative.
    score = share.copy()
    submission = sample[['ID']].copy()
    submission['share_added_vessel'] = share
    submission['score_added_vessel'] = score
    if submission.isna().any().any() or not np.isfinite(submission.iloc[:, 1:].to_numpy()).all():
        raise ValueError('Invalid predictions')
    if not submission.iloc[:, 1:].ge(0).all().all() or not submission.iloc[:, 1:].le(1).all().all():
        raise ValueError('Predictions out of range')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print('Saved:', args.output.resolve())
    print(submission.head().to_string(index=False))


if __name__ == '__main__':
    main()
