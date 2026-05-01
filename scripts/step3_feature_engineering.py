"""
Step 3: Feature Engineering
============================
1. Fix MEPS special codes (-1, -8) in EDUCYR/HIDEG
2. Recode MARRY → 3 groups (Married / Previously Married / Not Married)
3. Recode HIDEG → 3 groups (No College / High School / College+)
4. CPI inflation adjustment (2021/2022 costs → 2023 dollars)
5. Drop redundant columns (EDUCYR, POVLEV, DVSF, DVPV, PERWT)
6. Outlier analysis (IQR method)
7. Save modeling-ready dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

BASE = Path('/Users/kevinsmac/Downloads/MPES')
FIG_DIR = BASE / 'outputs' / 'figures' / 'step3'
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(BASE / 'outputs/processed_data/stem_patients_multiyear.csv')
print(f"Loaded: {len(df)} rows × {len(df.columns)} columns")
print(f"Starting columns: {list(df.columns)}")

# ==============================================================
# 1. FIX MEPS SPECIAL CODES
# ==============================================================
print(f"\n{'='*60}")
print("1. FIXING MEPS SPECIAL CODES")
print("="*60)

meps_codes = [-1, -7, -8, -9, -15]
for col in ['EDUCYR', 'HIDEG']:
    n_special = df[col].isin(meps_codes).sum()
    if n_special > 0:
        which = df[col][df[col].isin(meps_codes)].value_counts().to_dict()
        print(f"  {col}: Replacing {n_special} special codes {which} → NaN")
        df.loc[df[col].isin(meps_codes), col] = np.nan

# Also handle the 1 patient with $0 stem cost
n_zero = (df['DVXP'] == 0).sum()
if n_zero > 0:
    print(f"  DVXP: Dropping {n_zero} patient(s) with $0 stem cost (data error)")
    df = df[df['DVXP'] > 0].copy()

print(f"  Remaining: {len(df)} patients")

# ==============================================================
# 2. RECODE MARRY → 3 GROUPS
# ==============================================================
print(f"\n{'='*60}")
print("2. RECODING MARRY → 3 GROUPS")
print("="*60)

# Original: 1=Married, 2=Widowed, 3=Divorced, 4=Separated, 5=Never Married, 6=Under 16
marry_recode = {
    1: 'Married',
    2: 'Previously_Married',  # Widowed
    3: 'Previously_Married',  # Divorced
    4: 'Previously_Married',  # Separated
    5: 'Not_Married',         # Never Married
    6: 'Not_Married',         # Under 16
}

df['MARRY_GROUP'] = df['MARRY'].map(marry_recode)
print("  Recoded MARRY → MARRY_GROUP:")
for group, count in df['MARRY_GROUP'].value_counts().items():
    pct = count / len(df) * 100
    print(f"    {group}: {count} ({pct:.1f}%)")

# ==============================================================
# 3. RECODE HIDEG → 3 GROUPS
# ==============================================================
print(f"\n{'='*60}")
print("3. RECODING HIDEG → 3 GROUPS")
print("="*60)

# Original: 1=No degree, 2=GED, 3=HS Diploma, 4=Bachelor's, 5=Master's,
#           6=Doctorate, 7=Other, 8=Under 16/N/A
hideg_recode = {
    1: 'No_College',      # No degree
    2: 'No_College',      # GED
    3: 'High_School',     # HS Diploma
    4: 'College_Plus',    # Bachelor's
    5: 'College_Plus',    # Master's
    6: 'College_Plus',    # Doctorate
    7: 'High_School',     # Other degree (associate's, trade certs)
    8: 'No_College',      # Under 16 / N/A (children — no degree yet)
}

df['HIDEG_GROUP'] = df['HIDEG'].map(hideg_recode)
# Handle NaN from step 1
df['HIDEG_GROUP'] = df['HIDEG_GROUP'].fillna('No_College')

print("  Recoded HIDEG → HIDEG_GROUP:")
for group, count in df['HIDEG_GROUP'].value_counts().items():
    pct = count / len(df) * 100
    print(f"    {group}: {count} ({pct:.1f}%)")

# ==============================================================
# 4. CPI INFLATION ADJUSTMENT
# ==============================================================
print(f"\n{'='*60}")
print("4. CPI INFLATION ADJUSTMENT → 2023 DOLLARS")
print("="*60)

# CPI-U Medical Care index (annual averages from BLS)
# Source: https://data.bls.gov/timeseries/CUUR0000SAM
CPI_MEDICAL = {
    2021: 536.286,  # Annual average CPI Medical Care 2021
    2022: 562.413,  # Annual average CPI Medical Care 2022
    2023: 575.529,  # Annual average CPI Medical Care 2023
}

# Adjustment factors to convert to 2023 dollars
for year in [2021, 2022, 2023]:
    factor = CPI_MEDICAL[2023] / CPI_MEDICAL[year]
    n_year = (df['data_year'] == year).sum()
    
    if year == 2023:
        print(f"  {year}: Factor = {factor:.4f} (no change, reference year)")
    else:
        print(f"  {year}: Factor = {factor:.4f} (multiply by {factor:.4f})")
    
    # Adjust cost columns
    for col in ['DVXP', 'DVSF', 'DVPV']:
        if col in df.columns:
            df.loc[df['data_year'] == year, col] = df.loc[df['data_year'] == year, col] * factor

print(f"\n  After CPI adjustment:")
print(f"    Mean:   ${df['DVXP'].mean():,.2f}")
print(f"    Median: ${df['DVXP'].median():,.2f}")

# Show adjusted by year
print(f"\n  Per-year stats (now in 2023 dollars):")
for year in [2021, 2022, 2023]:
    subset = df[df['data_year'] == year]['DVXP']
    print(f"    {year}: Mean=${subset.mean():,.2f}, Median=${subset.median():,.2f}, n={len(subset)}")

# ==============================================================
# 5. DROP REDUNDANT COLUMNS
# ==============================================================
print(f"\n{'='*60}")
print("5. DROPPING REDUNDANT COLUMNS")
print("="*60)

drop_cols = []
# EDUCYR — replaced by HIDEG_GROUP
if 'EDUCYR' in df.columns:
    drop_cols.append('EDUCYR')
# POVLEV — redundant with POVCAT
if 'POVLEV' in df.columns:
    drop_cols.append('POVLEV')
# HIDEG (raw) — replaced by HIDEG_GROUP
if 'HIDEG' in df.columns:
    drop_cols.append('HIDEG')
# MARRY (raw) — replaced by MARRY_GROUP
if 'MARRY' in df.columns:
    drop_cols.append('MARRY')
# DVSF, DVPV — payment components, target leakage
for col in ['DVSF', 'DVPV']:
    if col in df.columns:
        drop_cols.append(col)
# PERWT — survey weight, not for predictive modeling
if 'PERWT' in df.columns:
    drop_cols.append('PERWT')

print(f"  Dropping: {drop_cols}")
df = df.drop(columns=drop_cols)
print(f"  Remaining: {len(df.columns)} columns → {list(df.columns)}")

# ==============================================================
# 6. OUTLIER ANALYSIS
# ==============================================================
print(f"\n{'='*60}")
print("6. OUTLIER ANALYSIS (IQR Method)")
print("="*60)

cost = df['DVXP']
Q1 = cost.quantile(0.25)
Q3 = cost.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = df[(cost < lower_bound) | (cost > upper_bound)]
non_outliers = df[(cost >= lower_bound) & (cost <= upper_bound)]

print(f"  Q1 = ${Q1:,.2f}")
print(f"  Q3 = ${Q3:,.2f}")
print(f"  IQR = ${IQR:,.2f}")
print(f"  Lower bound = ${lower_bound:,.2f}")
print(f"  Upper bound = ${upper_bound:,.2f}")
print(f"\n  Outliers: {len(outliers)} ({len(outliers)/len(df)*100:.1f}%)")
print(f"  Non-outliers: {len(non_outliers)} ({len(non_outliers)/len(df)*100:.1f}%)")

if len(outliers) > 0:
    print(f"\n  Outlier details:")
    print(f"    Min outlier: ${outliers['DVXP'].min():,.2f}")
    print(f"    Max outlier: ${outliers['DVXP'].max():,.2f}")
    print(f"    Mean outlier: ${outliers['DVXP'].mean():,.2f}")
    
    # Percentile analysis
    print(f"\n  Percentile analysis:")
    for p in [90, 95, 99]:
        print(f"    {p}th percentile: ${cost.quantile(p/100):,.2f}")
    
    # Check if outliers differ demographically
    print(f"\n  Outlier demographics vs non-outliers:")
    print(f"    Mean age — Outliers: {outliers['AGE'].mean():.1f} | Others: {non_outliers['AGE'].mean():.1f}")
    print(f"    % Private ins — Outliers: {(outliers['INSCOV']==1).mean()*100:.1f}% | Others: {(non_outliers['INSCOV']==1).mean()*100:.1f}%")
    print(f"    % High income — Outliers: {(outliers['POVCAT']==5).mean()*100:.1f}% | Others: {(non_outliers['POVCAT']==5).mean()*100:.1f}%")

# --- Outlier Visualization ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

COLORS = {'primary': '#2563EB', 'accent': '#10B981', 'danger': '#EF4444', 'warn': '#F59E0B'}

# Left: Box plot
bp = axes[0].boxplot(cost, vert=True, patch_artist=True,
                     boxprops=dict(facecolor=COLORS['primary'], alpha=0.7),
                     medianprops=dict(color=COLORS['accent'], linewidth=2),
                     flierprops=dict(marker='o', markerfacecolor=COLORS['danger'], alpha=0.5))
axes[0].axhline(upper_bound, color=COLORS['warn'], linestyle='--', label=f'Upper bound: ${upper_bound:,.0f}')
axes[0].set_ylabel('Orthodontic Cost ($)')
axes[0].set_title('Cost Distribution with Outliers', fontweight='bold')
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
axes[0].legend(fontsize=9)
axes[0].set_xticklabels(['All Stem Patients\n(CPI-Adjusted, 2023$)'])

# Right: Histogram with outlier region shaded
axes[1].hist(cost, bins=30, color=COLORS['primary'], edgecolor='white', alpha=0.85)
axes[1].axvline(upper_bound, color=COLORS['danger'], linestyle='--', linewidth=2,
                label=f'Outlier threshold: ${upper_bound:,.0f}')
axes[1].axvspan(upper_bound, cost.max() + 500, alpha=0.15, color=COLORS['danger'], label=f'Outliers: {len(outliers)}')
axes[1].set_xlabel('Orthodontic Cost (2023 $)')
axes[1].set_ylabel('Number of Patients')
axes[1].set_title('Cost Histogram with Outlier Zone', fontweight='bold')
axes[1].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
axes[1].legend(fontsize=9)

plt.suptitle(f'Outlier Analysis — {len(outliers)} Outliers Identified ({len(outliers)/len(df)*100:.1f}%)',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig4_outlier_analysis.png', bbox_inches='tight')
plt.close()
print(f"\n  ✅ fig4_outlier_analysis.png saved")

# ==============================================================
# 7. SAVE & SUMMARY
# ==============================================================
print(f"\n{'='*60}")
print("7. FINAL DATASET SUMMARY")
print("="*60)

# Keep or winsorize outliers?
print(f"\n  RECOMMENDATION: KEEP outliers (don't remove)")
print(f"  Reason: Costs up to ${cost.max():,.0f} are clinically plausible")
print(f"  (complex cases, multiple appliances, premium providers)")
print(f"  Will document as limitation + test model with/without")

# Save
output = BASE / 'outputs' / 'processed_data' / 'stem_patients_features.csv'
df.to_csv(output, index=False)
print(f"\n  ✅ Saved: {output}")
print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Columns: {list(df.columns)}")

print(f"\n  Final predictor variables (10):")
predictors = ['AGE', 'SEX', 'RACETHX', 'INSCOV', 'POVCAT', 'REGION',
              'MARRY_GROUP', 'HIDEG_GROUP', 'FAMSZEYR', 'data_year']
for i, p in enumerate(predictors, 1):
    if p in df.columns:
        nunique = df[p].nunique()
        dtype = 'continuous' if p in ['AGE', 'FAMSZEYR'] else f'categorical ({nunique} levels)'
        print(f"    {i}. {p} — {dtype}")

print(f"\n  Target: DVXP (CPI-adjusted to 2023$)")
print(f"    Mean: ${df['DVXP'].mean():,.2f}")
print(f"    Median: ${df['DVXP'].median():,.2f}")

print(f"\n{'='*60}")
print("STEP 3 COMPLETE — READY FOR REVIEW")
print("="*60)
