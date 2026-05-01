"""
Quick script to verify your EDA output files exist and show contents
"""
import pandas as pd
import os

print("="*80)
print("VERIFYING YOUR EDA OUTPUT FILES")
print("="*80)

# Check if files exist
files = {
    'Summary Statistics': 'EDA_Output/summary_statistics.csv',
    'Data Dictionary': 'EDA_Output/data_dictionary.csv',
    'Merged Data': 'EDA_Output/orthodontic_merged_data.csv'
}

print("\n1. CHECKING FILE EXISTENCE:")
all_exist = True
for name, path in files.items():
    if os.path.exists(path):
        size = os.path.getsize(path) / 1024  # KB
        print(f"   [OK] {name}: {path}")
        print(f"        Size: {size:,.1f} KB")
    else:
        print(f"   [X] {name}: NOT FOUND at {path}")
        all_exist = False

if not all_exist:
    print("\n   WARNING: Some files missing! Run the EDA script again.")
    exit(1)

print("\n2. LOADING SUMMARY STATISTICS:")
df_summary = pd.read_csv('EDA_Output/summary_statistics.csv')
print(df_summary.to_string(index=False))

print("\n3. LOADING DATA DICTIONARY:")
df_dict = pd.read_csv('EDA_Output/data_dictionary.csv')
print(df_dict.to_string(index=False))

print("\n4. LOADING MERGED DATA (first 5 rows):")
df_merged = pd.read_csv('EDA_Output/orthodontic_merged_data.csv', nrows=5)
print(f"   Shape: {df_merged.shape}")
print(f"   Columns: {list(df_merged.columns[:15])}...")
print("\nFirst few records:")
print(df_merged[['DUPERSID', 'DVXP23X', 'DVSF23X', 'AGE23X', 'SEX']].head())

print("\n5. FULL DATASET INFO:")
df_full = pd.read_csv('EDA_Output/orthodontic_merged_data.csv')
print(f"   Total records: {len(df_full):,}")
print(f"   Total columns: {df_full.shape[1]}")
print(f"   Unique persons: {df_full['DUPERSID'].nunique():,}")
print(f"   Records with positive expenditure: {(df_full['DVXP23X'] > 0).sum():,}")

print("\n" + "="*80)
print("[OK] ALL FILES VERIFIED AND LOADED SUCCESSFULLY!")
print("="*80)
print("\nYour data is ready in: EDA_Output/orthodontic_merged_data.csv")
print("Next step: Aggregate to person-level for modeling")
print("="*80)
