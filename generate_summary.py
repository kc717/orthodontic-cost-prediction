"""
Quick script to generate summary statistics and save merged data
"""
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("GENERATING SUMMARY STATISTICS AND MERGED DATASET")
print("="*80)

# Create output directory
output_dir = Path('outputs/processed_data')
output_dir.mkdir(parents=True, exist_ok=True)

results_dir = Path('outputs/results')
results_dir.mkdir(parents=True, exist_ok=True)

print("\nStep 1: Loading data files...")
print("  Loading dental visits...")
df_dental = pd.read_excel('data/Dental/h248b.xlsx')
print(f"    Loaded {len(df_dental):,} dental visits")

print("  Loading person data (this takes 1-2 minutes)...")
# Load only essential columns to speed up
essential_cols = ['DUPERSID', 'AGE23X', 'SEX', 'RACETHX', 'INSCOV23', 
                  'POVCAT23', 'REGION23', 'FAMINC23', 'RTHLTH31', 'RTHLTH42',
                  'PERWT23F', 'VARSTR', 'VARPSU']
try:
    df_person = pd.read_excel('data/Demographic/h251.xlsx', usecols=essential_cols)
except:
    # If specific columns fail, load all (slower)
    df_person = pd.read_excel('data/Demographic/h251.xlsx')
    df_person = df_person[essential_cols]

print(f"    Loaded {len(df_person):,} persons")

print("\nStep 2: Filter for orthodontic visits...")
df_ortho = df_dental[df_dental['ORTHDONX'] == 1].copy()
print(f"  Orthodontic visits: {len(df_ortho):,}")

print("\nStep 3: Merge datasets...")
df_merged = df_ortho.merge(df_person, on='DUPERSID', how='inner', suffixes=('_dental', '_person'))
print(f"  Merged records: {len(df_merged):,}")
print(f"  Unique persons: {df_merged['DUPERSID'].nunique():,}")

print("\nStep 4: Calculate summary statistics...")

# Create summary statistics
summary_stats = {
    'Metric': [
        'Total Orthodontic Visits',
        'Unique Persons',
        'Mean Expenditure per Visit',
        'Median Expenditure per Visit',
        'Total Expenditures',
        'Mean Out-of-Pocket',
        'Mean Private Insurance',
        'Mean Medicaid',
        'Visits with Zero Expenditure',
        'Visits with Positive Expenditure',
        'Mean Age',
        'Age Range (Min - Max)',
        'Percent Female',
        'Mean Family Income'
    ],
    'Value': [
        f"{len(df_merged):,}",
        f"{df_merged['DUPERSID'].nunique():,}",
        f"${df_merged['DVXP23X'].mean():,.2f}",
        f"${df_merged['DVXP23X'].median():,.2f}",
        f"${df_merged['DVXP23X'].sum():,.2f}",
        f"${df_merged['DVSF23X'].mean():,.2f}",
        f"${df_merged['DVPV23X'].mean():,.2f}",
        f"${df_merged['DVMD23X'].mean():,.2f}",
        f"{(df_merged['DVXP23X'] == 0).sum():,} ({(df_merged['DVXP23X'] == 0).sum()/len(df_merged)*100:.1f}%)",
        f"{(df_merged['DVXP23X'] > 0).sum():,} ({(df_merged['DVXP23X'] > 0).sum()/len(df_merged)*100:.1f}%)",
        f"{df_merged['AGE23X'].mean():.1f} years",
        f"{df_merged['AGE23X'].min():.0f} - {df_merged['AGE23X'].max():.0f} years",
        f"{(df_merged['SEX'] == 2).sum() / len(df_merged) * 100:.1f}%" if 'SEX' in df_merged.columns else "N/A",
        f"${df_merged['FAMINC23'].mean():,.2f}" if 'FAMINC23' in df_merged.columns and df_merged['FAMINC23'].notna().any() else "N/A"
    ]
}

summary_df = pd.DataFrame(summary_stats)
print("\nSummary Statistics:")
print(summary_df.to_string(index=False))

# Save summary statistics
summary_file = results_dir / 'summary_statistics.csv'
summary_df.to_csv(summary_file, index=False)
print(f"\n✓ Saved: {summary_file}")

print("\nStep 5: Create data dictionary...")
# Key variables data dictionary
key_vars = ['DUPERSID', 'DVXP23X', 'DVSF23X', 'DVPV23X', 'DVMD23X', 'DVMR23X', 
            'ORTHDONX', 'FFDVTYPE', 'AGE23X', 'SEX', 'RACETHX', 'INSCOV23', 
            'POVCAT23', 'REGION23', 'FAMINC23']
available_vars = [v for v in key_vars if v in df_merged.columns]

data_dict = {
    'Variable': available_vars,
    'Non_Null_Count': [df_merged[v].notna().sum() for v in available_vars],
    'Missing_Count': [df_merged[v].isna().sum() for v in available_vars],
    'Data_Type': [str(df_merged[v].dtype) for v in available_vars],
    'Unique_Values': [df_merged[v].nunique() for v in available_vars],
    'Mean': [df_merged[v].mean() if pd.api.types.is_numeric_dtype(df_merged[v]) else 'N/A' for v in available_vars]
}
dict_df = pd.DataFrame(data_dict)

dict_file = results_dir / 'data_dictionary.csv'
dict_df.to_csv(dict_file, index=False)
print(f"✓ Saved: {dict_file}")

print("\nStep 6: Save merged dataset...")
# Save full merged dataset
merged_file = output_dir / 'orthodontic_merged_data.csv'
df_merged.to_csv(merged_file, index=False)
print(f"✓ Saved: {merged_file}")
print(f"  Records: {len(df_merged):,}")
print(f"  Variables: {df_merged.shape[1]}")

# Create person-level aggregated data
print("\nStep 7: Create person-level aggregated dataset...")
person_agg = df_merged.groupby('DUPERSID').agg({
    'DVXP23X': 'sum',
    'DVSF23X': 'sum',
    'DVPV23X': 'sum',
    'DVMD23X': 'sum',
    'DVMR23X': 'sum',
    'AGE23X': 'first',
    'SEX': 'first',
    'RACETHX': 'first',
    'INSCOV23': 'first' if 'INSCOV23' in df_merged.columns else lambda x: x.iloc[0] if len(x) > 0 else None,
    'POVCAT23': 'first' if 'POVCAT23' in df_merged.columns else lambda x: x.iloc[0] if len(x) > 0 else None,
    'REGION23': 'first' if 'REGION23' in df_merged.columns else lambda x: x.iloc[0] if len(x) > 0 else None,
    'FAMINC23': 'first' if 'FAMINC23' in df_merged.columns else lambda x: x.iloc[0] if len(x) > 0 else None
}).reset_index()

# Rename to make clear these are totals
person_agg = person_agg.rename(columns={
    'DVXP23X': 'TOTAL_EXPENDITURE',
    'DVSF23X': 'TOTAL_OUT_OF_POCKET',
    'DVPV23X': 'TOTAL_PRIVATE_INS',
    'DVMD23X': 'TOTAL_MEDICAID',
    'DVMR23X': 'TOTAL_MEDICARE'
})

person_file = output_dir / 'orthodontic_person_level.csv'
person_agg.to_csv(person_file, index=False)
print(f"✓ Saved: {person_file}")
print(f"  Unique persons: {len(person_agg):,}")
print(f"  With positive expenditure: {(person_agg['TOTAL_EXPENDITURE'] > 0).sum():,}")

# Person-level summary
print("\nPerson-Level Statistics:")
print(f"  Mean total cost per person: ${person_agg['TOTAL_EXPENDITURE'].mean():,.2f}")
print(f"  Median total cost per person: ${person_agg['TOTAL_EXPENDITURE'].median():,.2f}")
print(f"  Persons with zero expenditure: {(person_agg['TOTAL_EXPENDITURE'] == 0).sum():,}")
print(f"  Persons with positive expenditure: {(person_agg['TOTAL_EXPENDITURE'] > 0).sum():,}")

# Save person-level summary
person_summary = {
    'Metric': [
        'Total Unique Persons',
        'Persons with Positive Expenditure',
        'Persons with Zero Expenditure',
        'Mean Total Expenditure per Person',
        'Median Total Expenditure per Person',
        'Min Total Expenditure',
        'Max Total Expenditure',
        'Std Dev Total Expenditure',
        'Mean Out-of-Pocket per Person',
        'Mean Private Insurance per Person'
    ],
    'Value': [
        f"{len(person_agg):,}",
        f"{(person_agg['TOTAL_EXPENDITURE'] > 0).sum():,}",
        f"{(person_agg['TOTAL_EXPENDITURE'] == 0).sum():,}",
        f"${person_agg['TOTAL_EXPENDITURE'].mean():,.2f}",
        f"${person_agg['TOTAL_EXPENDITURE'].median():,.2f}",
        f"${person_agg['TOTAL_EXPENDITURE'].min():,.2f}",
        f"${person_agg['TOTAL_EXPENDITURE'].max():,.2f}",
        f"${person_agg['TOTAL_EXPENDITURE'].std():,.2f}",
        f"${person_agg['TOTAL_OUT_OF_POCKET'].mean():,.2f}",
        f"${person_agg['TOTAL_PRIVATE_INS'].mean():,.2f}"
    ]
}
person_summary_df = pd.DataFrame(person_summary)
person_summary_file = results_dir / 'person_level_summary.csv'
person_summary_df.to_csv(person_summary_file, index=False)
print(f"\n✓ Saved: {person_summary_file}")

print("\n" + "="*80)
print("COMPLETED SUCCESSFULLY!")
print("="*80)
print("\nGenerated files:")
print(f"  1. {summary_file}")
print(f"  2. {dict_file}")
print(f"  3. {merged_file}")
print(f"  4. {person_file}")
print(f"  5. {person_summary_file}")
print("\nYou can now:")
print("  - View summary statistics in outputs/results/")
print("  - Use merged data for analysis from outputs/processed_data/")
print("  - Start modeling with person-level data")
print("="*80)
