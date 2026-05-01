"""
Step 4: Multicollinearity & Correlation Check
===============================================
1. Correlation matrix (numeric + encoded categoricals)
2. VIF (Variance Inflation Factor) — flag anything > 5
3. Feature-target correlations — flag anything < 0.05
4. Generate heatmap visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE = Path('/Users/kevinsmac/Downloads/MPES')
FIG_DIR = BASE / 'outputs' / 'figures' / 'step4'
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE / 'outputs/processed_data/stem_patients_features.csv')
print(f"Loaded: {len(df)} rows × {len(df.columns)} columns")
print(f"Columns: {list(df.columns)}")

# ==============================================================
# PREPARE FEATURES (encode categoricals for correlation/VIF)
# ==============================================================
print(f"\n{'='*60}")
print("ENCODING FEATURES FOR ANALYSIS")
print("="*60)

# Separate predictors
target = df['DVXP']
predictors = df.drop(columns=['DUPERSID', 'DVXP'])

# Identify types
continuous = ['AGE', 'FAMSZEYR']
categorical_numeric = ['SEX', 'RACETHX', 'INSCOV', 'POVCAT', 'REGION', 'data_year']
categorical_string = ['MARRY_GROUP', 'HIDEG_GROUP']

# One-hot encode for VIF analysis
df_encoded = pd.get_dummies(predictors, columns=categorical_string, drop_first=True, dtype=int)
# Also encode numeric categoricals
for col in categorical_numeric:
    df_encoded[col] = df_encoded[col].astype(float)

print(f"  Encoded features: {df_encoded.shape[1]} columns")
print(f"  {list(df_encoded.columns)}")

# ==============================================================
# 1. FEATURE-TARGET CORRELATIONS
# ==============================================================
print(f"\n{'='*60}")
print("1. FEATURE-TARGET CORRELATIONS")
print("="*60)

# For continuous vars: Pearson correlation
# For categorical vars: correlation with encoded dummies
feature_target_corr = {}

for col in df_encoded.columns:
    corr = df_encoded[col].corr(target)
    feature_target_corr[col] = corr

# Sort by absolute correlation
sorted_corr = sorted(feature_target_corr.items(), key=lambda x: abs(x[1]), reverse=True)

print(f"\n  {'Feature':<35} {'Correlation':>12} {'|r|':>8}  {'Verdict'}")
print(f"  {'-'*35} {'-'*12} {'-'*8}  {'-'*20}")
for feat, corr in sorted_corr:
    abs_corr = abs(corr)
    if abs_corr >= 0.1:
        verdict = "✅ Keep"
    elif abs_corr >= 0.05:
        verdict = "🟡 Marginal"
    else:
        verdict = "⚠️  Very weak"
    print(f"  {feat:<35} {corr:>12.4f} {abs_corr:>8.4f}  {verdict}")

# ==============================================================
# 2. CORRELATION MATRIX (feature-feature)
# ==============================================================
print(f"\n{'='*60}")
print("2. FEATURE-FEATURE CORRELATIONS (|r| > 0.3 flagged)")
print("="*60)

corr_matrix = df_encoded.corr()

# Find high correlations
high_corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.3:
            high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], r))

high_corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

if high_corr_pairs:
    print(f"\n  Pairs with |r| > 0.3:")
    for f1, f2, r in high_corr_pairs:
        flag = "🔴 HIGH" if abs(r) > 0.7 else "🟡 MODERATE" if abs(r) > 0.5 else "🟢 ACCEPTABLE"
        print(f"  {f1:<30} ↔ {f2:<30} r = {r:>7.4f}  {flag}")
else:
    print("  ✅ No pairs with |r| > 0.3")

# ==============================================================
# 3. VIF (Variance Inflation Factor)
# ==============================================================
print(f"\n{'='*60}")
print("3. VARIANCE INFLATION FACTOR (VIF)")
print("="*60)

from numpy.linalg import LinAlgError

def calculate_vif(X):
    """Calculate VIF for each feature"""
    vif_data = {}
    X_arr = X.values.astype(float)
    
    for i, col in enumerate(X.columns):
        # Regress feature i on all others
        y = X_arr[:, i]
        X_others = np.delete(X_arr, i, axis=1)
        X_others = np.column_stack([np.ones(len(X_others)), X_others])
        
        try:
            # OLS: R² = 1 - SSres/SStot
            beta = np.linalg.lstsq(X_others, y, rcond=None)[0]
            y_pred = X_others @ beta
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            r_squared = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            vif = 1 / (1 - r_squared) if r_squared < 1 else float('inf')
        except LinAlgError:
            vif = float('inf')
        
        vif_data[col] = vif
    
    return vif_data

# Calculate VIF on the original (non-encoded) numeric features
# For a fair VIF, use the encoded dummies
vif_results = calculate_vif(df_encoded)

# Sort by VIF
sorted_vif = sorted(vif_results.items(), key=lambda x: x[1], reverse=True)

print(f"\n  {'Feature':<35} {'VIF':>8}  {'Verdict'}")
print(f"  {'-'*35} {'-'*8}  {'-'*20}")
for feat, vif in sorted_vif:
    if vif > 10:
        verdict = "🔴 SEVERE — drop or combine"
    elif vif > 5:
        verdict = "🟡 CONCERNING — monitor"
    elif vif > 2:
        verdict = "🟢 ACCEPTABLE"
    else:
        verdict = "✅ Low"
    print(f"  {feat:<35} {vif:>8.2f}  {verdict}")

max_vif = max(vif_results.values())
print(f"\n  Max VIF: {max_vif:.2f}", end="")
if max_vif < 5:
    print(" — ✅ No multicollinearity problems!")
elif max_vif < 10:
    print(" — 🟡 Some features are moderately correlated")
else:
    print(" — 🔴 Severe multicollinearity detected!")

# ==============================================================
# 4. VISUALIZATION — Correlation Heatmap
# ==============================================================
print(f"\n{'='*60}")
print("4. GENERATING CORRELATION HEATMAP")
print("="*60)

# Use original (non-one-hot) variables for a readable heatmap
# Encode categoricals as numbers for correlation
df_for_heatmap = predictors.copy()
for col in categorical_string:
    df_for_heatmap[col] = df_for_heatmap[col].astype('category').cat.codes

# Add target
df_for_heatmap['DVXP'] = target

corr_heatmap = df_for_heatmap.corr()

fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(corr_heatmap.values, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')

# Labels
labels = corr_heatmap.columns
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(labels, fontsize=9)

# Add correlation values
for i in range(len(labels)):
    for j in range(len(labels)):
        val = corr_heatmap.iloc[i, j]
        color = 'white' if abs(val) > 0.5 else 'black'
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=7, color=color)

plt.colorbar(im, ax=ax, shrink=0.8, label='Pearson Correlation')
ax.set_title('Feature Correlation Matrix — 10 Predictors + Target (DVXP)',
             fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig5_correlation_heatmap.png', bbox_inches='tight')
plt.close()
print("  ✅ fig5_correlation_heatmap.png saved")

# ==============================================================
# 5. SUMMARY & RECOMMENDATION
# ==============================================================
print(f"\n{'='*60}")
print("5. SUMMARY & RECOMMENDATIONS")
print("="*60)

# Features to keep/drop
weak_features = [f for f, c in feature_target_corr.items() if abs(c) < 0.05]
high_vif = [f for f, v in vif_results.items() if v > 5]

print(f"\n  Weak predictors (|r| with DVXP < 0.05): {weak_features if weak_features else 'None'}")
print(f"  High VIF features (VIF > 5): {high_vif if high_vif else 'None'}")

if not high_vif:
    print(f"\n  ✅ NO MULTICOLLINEARITY ISSUES — all features can stay!")
    print(f"  Proceed with all 10 predictors to Step 5.")

print(f"\n{'='*60}")
print("STEP 4 COMPLETE — READY FOR REVIEW")
print("="*60)
