"""
Step 5: Encoding & Train-Test Split
=====================================
1. Drop AGE (VIF=5.16, r=0.01 with target)
2. One-hot encode categoricals (fit on TRAINING data only)
3. 80/20 stratified train-test split (stratify by cost quartiles)
4. Verify train/test distributions match
5. Calculate naive baseline (predict mean for everyone)
6. Save train/test datasets
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE = Path('/Users/kevinsmac/Downloads/MPES')
OUTPUT_DIR = BASE / 'outputs' / 'processed_data'

df = pd.read_csv(OUTPUT_DIR / 'stem_patients_features.csv')
print(f"Loaded: {len(df)} rows × {len(df.columns)} columns")

# ==============================================================
# 1. DROP AGE
# ==============================================================
print(f"\n{'='*60}")
print("1. DROPPING AGE")
print("="*60)

print(f"  Before: {list(df.columns)}")
df = df.drop(columns=['AGE'])
print(f"  After:  {list(df.columns)}")
print(f"  Remaining predictors: {len(df.columns) - 2} (excluding DUPERSID and DVXP)")

# ==============================================================
# 2. SEPARATE FEATURES AND TARGET
# ==============================================================
print(f"\n{'='*60}")
print("2. SEPARATING FEATURES AND TARGET")
print("="*60)

# IDs for tracking
ids = df['DUPERSID']
y = df['DVXP']
X = df.drop(columns=['DUPERSID', 'DVXP'])

print(f"  X shape: {X.shape}")
print(f"  y shape: {y.shape}")
print(f"  Features: {list(X.columns)}")

# Identify column types
continuous_cols = ['FAMSZEYR']
numeric_categorical = ['SEX', 'RACETHX', 'INSCOV', 'POVCAT', 'REGION', 'data_year']
string_categorical = ['MARRY_GROUP', 'HIDEG_GROUP']

print(f"\n  Continuous: {continuous_cols}")
print(f"  Numeric categorical: {numeric_categorical}")
print(f"  String categorical: {string_categorical}")

# ==============================================================
# 3. TRAIN-TEST SPLIT (stratified by cost quartiles)
# ==============================================================
print(f"\n{'='*60}")
print("3. TRAIN-TEST SPLIT (80/20, stratified)")
print("="*60)

# Create cost quartile bins for stratification
y_quartiles = pd.qcut(y, q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y_quartiles
)

# Track IDs too
ids_train = ids.iloc[X_train.index]
ids_test = ids.iloc[X_test.index]

print(f"  Train: {len(X_train)} ({len(X_train)/len(X)*100:.0f}%)")
print(f"  Test:  {len(X_test)} ({len(X_test)/len(X)*100:.0f}%)")

# ==============================================================
# 4. ONE-HOT ENCODE (fit on training data only!)
# ==============================================================
print(f"\n{'='*60}")
print("4. ONE-HOT ENCODING (fit on TRAINING data only)")
print("="*60)

# Convert numeric categoricals to string first so they get one-hot encoded
all_categorical = numeric_categorical + string_categorical
for col in numeric_categorical:
    X_train[col] = X_train[col].astype(str)
    X_test[col] = X_test[col].astype(str)

# One-hot encode — fit on train, transform both
X_train_encoded = pd.get_dummies(X_train, columns=all_categorical, drop_first=True, dtype=int)
X_test_encoded = pd.get_dummies(X_test, columns=all_categorical, drop_first=True, dtype=int)

# Align columns — test might be missing rare categories
# Add missing columns with 0s
for col in X_train_encoded.columns:
    if col not in X_test_encoded.columns:
        X_test_encoded[col] = 0

# Reorder test to match train
X_test_encoded = X_test_encoded[X_train_encoded.columns]

print(f"  Train encoded: {X_train_encoded.shape}")
print(f"  Test encoded:  {X_test_encoded.shape}")
print(f"  Features after encoding: {X_train_encoded.shape[1]}")
print(f"  Feature names: {list(X_train_encoded.columns)}")

# ==============================================================
# 5. VERIFY DISTRIBUTIONS MATCH
# ==============================================================
print(f"\n{'='*60}")
print("5. TRAIN/TEST DISTRIBUTION VERIFICATION")
print("="*60)

print(f"\n  Target (DVXP) comparison:")
print(f"  {'Metric':<15} {'Train':>12} {'Test':>12} {'Diff %':>10}")
print(f"  {'-'*15} {'-'*12} {'-'*12} {'-'*10}")

for metric_name, train_val, test_val in [
    ('Mean', y_train.mean(), y_test.mean()),
    ('Median', y_train.median(), y_test.median()),
    ('Std', y_train.std(), y_test.std()),
    ('Min', y_train.min(), y_test.min()),
    ('Max', y_train.max(), y_test.max()),
    ('Q1 (25%)', y_train.quantile(0.25), y_test.quantile(0.25)),
    ('Q3 (75%)', y_train.quantile(0.75), y_test.quantile(0.75)),
]:
    diff = abs(train_val - test_val) / train_val * 100 if train_val != 0 else 0
    flag = '✅' if diff < 10 else '⚠️'
    print(f"  {metric_name:<15} ${train_val:>10,.2f} ${test_val:>10,.2f} {diff:>8.1f}% {flag}")

# Check categorical distributions
print(f"\n  Categorical balance check:")
for col in X_train_encoded.columns:
    if X_train_encoded[col].nunique() == 2:  # binary columns
        train_pct = X_train_encoded[col].mean() * 100
        test_pct = X_test_encoded[col].mean() * 100
        diff = abs(train_pct - test_pct)
        if diff > 5:
            print(f"  ⚠️  {col}: Train={train_pct:.1f}% Test={test_pct:.1f}% (diff={diff:.1f}pp)")

print(f"  ✅ Most categories well-balanced (only flagged >5pp differences)")

# ==============================================================
# 6. NAIVE BASELINE
# ==============================================================
print(f"\n{'='*60}")
print("6. NAIVE BASELINE — Predict Mean for Everyone")
print("="*60)

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

mean_pred = np.full(len(y_test), y_train.mean())
median_pred = np.full(len(y_test), y_train.median())

# Mean baseline
rmse_mean = np.sqrt(mean_squared_error(y_test, mean_pred))
mae_mean = mean_absolute_error(y_test, mean_pred)
r2_mean = r2_score(y_test, mean_pred)

# Median baseline
rmse_median = np.sqrt(mean_squared_error(y_test, median_pred))
mae_median = mean_absolute_error(y_test, median_pred)

# Within $500 accuracy
within_500_mean = np.mean(np.abs(y_test - mean_pred) <= 500) * 100
within_1000_mean = np.mean(np.abs(y_test - mean_pred) <= 1000) * 100

print(f"\n  Predict training mean (${y_train.mean():,.2f}) for everyone:")
print(f"    RMSE:  ${rmse_mean:,.2f}")
print(f"    MAE:   ${mae_mean:,.2f}")
print(f"    R²:    {r2_mean:.4f}")
print(f"    Within ±$500:  {within_500_mean:.1f}%")
print(f"    Within ±$1000: {within_1000_mean:.1f}%")

print(f"\n  Predict training median (${y_train.median():,.2f}) for everyone:")
print(f"    RMSE:  ${rmse_median:,.2f}")
print(f"    MAE:   ${mae_median:,.2f}")

print(f"\n  ⚠️  YOUR MODELS MUST BEAT THESE NUMBERS OR THEY'RE USELESS:")
print(f"  → Beat RMSE < ${rmse_mean:,.2f}")
print(f"  → Beat MAE < ${mae_mean:,.2f}")
print(f"  → Beat R² > {r2_mean:.4f} (essentially zero)")

# ==============================================================
# 7. SAVE TRAIN/TEST DATA
# ==============================================================
print(f"\n{'='*60}")
print("7. SAVING TRAIN/TEST DATA")
print("="*60)

# Save as numpy arrays for modeling
save_dir = OUTPUT_DIR / 'model_ready'
save_dir.mkdir(exist_ok=True)

# Save CSVs for inspection
train_df = X_train_encoded.copy()
train_df['DVXP'] = y_train.values
train_df.to_csv(save_dir / 'train.csv', index=False)

test_df = X_test_encoded.copy()
test_df['DVXP'] = y_test.values
test_df.to_csv(save_dir / 'test.csv', index=False)

# Save feature names
feature_names = list(X_train_encoded.columns)
with open(save_dir / 'feature_names.txt', 'w') as f:
    for name in feature_names:
        f.write(name + '\n')

# Save baseline metrics
with open(save_dir / 'baseline_metrics.txt', 'w') as f:
    f.write(f'Baseline: Predict Mean = ${y_train.mean():,.2f}\n')
    f.write(f'RMSE: ${rmse_mean:,.2f}\n')
    f.write(f'MAE: ${mae_mean:,.2f}\n')
    f.write(f'R²: {r2_mean:.4f}\n')
    f.write(f'Within ±$500: {within_500_mean:.1f}%\n')
    f.write(f'Within ±$1000: {within_1000_mean:.1f}%\n')

print(f"  ✅ Saved to: {save_dir}/")
print(f"     train.csv: {len(train_df)} rows × {len(train_df.columns)} cols")
print(f"     test.csv:  {len(test_df)} rows × {len(test_df.columns)} cols")
print(f"     feature_names.txt: {len(feature_names)} features")
print(f"     baseline_metrics.txt")

print(f"\n{'='*60}")
print("STEP 5 COMPLETE")
print(f"  Train: {len(X_train_encoded)} patients × {X_train_encoded.shape[1]} features")
print(f"  Test:  {len(X_test_encoded)} patients × {X_test_encoded.shape[1]} features")
print(f"  Baseline RMSE to beat: ${rmse_mean:,.2f}")
print("="*60)
