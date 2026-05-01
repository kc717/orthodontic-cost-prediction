"""
Quick analysis of orthodontic data quality for cost prediction feasibility
"""
import pandas as pd
import numpy as np

print("="*80)
print("ORTHODONTIC COST PREDICTION - DATA QUALITY ASSESSMENT")
print("="*80)

# Load the merged data
df = pd.read_csv('EDA_Output/orthodontic_merged_data.csv')

print(f"\n1. DATASET SIZE")
print(f"   Total visits: {len(df):,}")
print(f"   Unique persons: {df['DUPERSID'].nunique():,}")
print(f"   Visits per person (avg): {len(df)/df['DUPERSID'].nunique():.1f}")

print(f"\n2. EXPENDITURE DISTRIBUTION")
print(f"   Mean expenditure: ${df['DVXP23X'].mean():.2f}")
print(f"   Median expenditure: ${df['DVXP23X'].median():.2f}")
print(f"   Std deviation: ${df['DVXP23X'].std():.2f}")
print(f"   Min: ${df['DVXP23X'].min():.2f}")
print(f"   Max: ${df['DVXP23X'].max():.2f}")

zero_exp = (df['DVXP23X'] == 0).sum()
positive_exp = (df['DVXP23X'] > 0).sum()
print(f"\n   Zero expenditure visits: {zero_exp:,} ({zero_exp/len(df)*100:.1f}%)")
print(f"   Positive expenditure visits: {positive_exp:,} ({positive_exp/len(df)*100:.1f}%)")

# Analyze flat fee structure
print(f"\n3. FLAT FEE STRUCTURE (Root Cause of Zeros)")
if 'FFDVTYPE' in df.columns:
    print(f"   Flat fee distribution:")
    ff_counts = df['FFDVTYPE'].value_counts().sort_index()
    for val, count in ff_counts.items():
        if val == -1:
            label = "Simple visit (no flat fee)"
        elif val == 1:
            label = "Flat fee STEM (payment recorded)"
        elif val == 2:
            label = "Flat fee LEAF (zero payment)"
        else:
            label = f"Unknown ({val})"
        print(f"      {label}: {count:,} visits")

# Check expenditure on stem vs leaf
if 'FFDVTYPE' in df.columns:
    print(f"\n4. EXPENDITURE BY VISIT TYPE")
    for val in [-1, 1, 2]:
        subset = df[df['FFDVTYPE'] == val]
        if len(subset) > 0:
            if val == -1:
                label = "Simple visits"
            elif val == 1:
                label = "Flat fee STEM"
            elif val == 2:
                label = "Flat fee LEAF"
            
            mean_exp = subset['DVXP23X'].mean()
            zero_pct = (subset['DVXP23X'] == 0).sum() / len(subset) * 100
            print(f"   {label}:")
            print(f"      N = {len(subset):,} | Mean = ${mean_exp:.2f} | Zero% = {zero_pct:.1f}%")

# Analyze person-level data (aggregate to person)
print(f"\n5. PERSON-LEVEL AGGREGATION (Better for Prediction)")
person_totals = df.groupby('DUPERSID').agg({
    'DVXP23X': 'sum',
    'DVSF23X': 'sum',
    'DVPV23X': 'sum'
}).reset_index()

print(f"   Total persons: {len(person_totals):,}")
print(f"   Persons with zero total expenditure: {(person_totals['DVXP23X'] == 0).sum():,}")
print(f"   Persons with positive expenditure: {(person_totals['DVXP23X'] > 0).sum():,}")
print(f"\n   Person-level expenditure:")
print(f"      Mean: ${person_totals['DVXP23X'].mean():.2f}")
print(f"      Median: ${person_totals['DVXP23X'].median():.2f}")
print(f"      Std: ${person_totals['DVXP23X'].std():.2f}")
print(f"      Min: ${person_totals['DVXP23X'].min():.2f}")
print(f"      Max: ${person_totals['DVXP23X'].max():.2f}")

# Check predictor variables
print(f"\n6. PREDICTOR VARIABLES AVAILABLE")
key_predictors = ['AGE23X', 'SEX', 'RACETHX', 'INSCOV23', 'POVCAT23', 
                  'REGION23', 'FAMINC23', 'RTHLTH31', 'RTHLTH42']
available = [v for v in key_predictors if v in df.columns]
missing = [v for v in key_predictors if v not in df.columns]

print(f"   Available ({len(available)}): {', '.join(available)}")
if missing:
    print(f"   MISSING ({len(missing)}): {', '.join(missing)}")

# Check missing data in available predictors
if available:
    print(f"\n7. MISSING DATA IN PREDICTORS")
    for var in available[:10]:  # Check first 10
        missing_pct = df[var].isna().sum() / len(df) * 100
        if missing_pct > 0:
            print(f"   {var}: {missing_pct:.1f}% missing")

# Sample size for modeling
print(f"\n8. SAMPLE SIZE FOR MODELING")
df_positive = df[df['DVXP23X'] > 0].copy()
print(f"   Visit-level (positive expenditure only): {len(df_positive):,} records")
print(f"   Person-level (all): {len(person_totals):,} persons")
print(f"   Person-level (positive exp): {(person_totals['DVXP23X'] > 0).sum():,} persons")

print("\n" + "="*80)
print("ASSESSMENT COMPLETE - See analysis above")
print("="*80)
