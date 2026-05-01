"""
Step 1: Multi-Year Data Loading & Merge
========================================
Loads 2021-2023 MEPS dental + demographic data,
filters for flat-fee stem orthodontic patients,
harmonizes variable names, and merges into one dataset.

Kevin Chen - MS Health Informatics Capstone
"""

import pandas as pd
import numpy as np
import zipfile
import re
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ==============================================================
# FILE MAPPINGS
# ==============================================================
BASE_DIR = Path('/Users/kevinsmac/Downloads/MPES')

DENTAL_FILES = {
    2021: BASE_DIR / 'data/Dental/h229b.xlsx',
    2022: BASE_DIR / 'data/Dental/h239b.xlsx',
    2023: BASE_DIR / 'data/Dental/h248b.xlsx',
}

DEMO_FILES = {
    2021: BASE_DIR / 'data/Demographic/h233.xlsx',
    2022: BASE_DIR / 'data/Demographic/h243.xlsx',
    2023: BASE_DIR / 'data/Demographic/h251.xlsx',
}

# Year-specific variable name mappings → standardized names
# Pattern: variable name includes the 2-digit year suffix
YEAR_SUFFIXES = {2021: '21', 2022: '22', 2023: '23'}

# Variables that change name by year (dental file)
DENTAL_VAR_MAP = {
    'DVXP': 'DVXP',    # Total expenditure
    'DVSF': 'DVSF',    # Self/family payment
    'DVPV': 'DVPV',    # Private insurance
    'DVMD': 'DVMD',    # Medicaid
    'DVMR': 'DVMR',    # Medicare
    'DVSL': 'DVSL',    # State/local
}

# Variables that change name by year (demographic file)
DEMO_VAR_MAP = {
    'AGE': 'AGE',
    'INSCOV': 'INSCOV',
    'POVCAT': 'POVCAT',
    'POVLEV': 'POVLEV',
    'REGION': 'REGION',
    'PERWT': 'PERWT',
    'MARRY': 'MARRY',
}

# Variables that DON'T change name across years
CONSISTENT_VARS = ['DUPERSID', 'SEX', 'RACETHX', 'ORTHDONX', 'FFDVTYPE']

# Demographic columns we need (will be renamed)
DEMO_COLS_NEEDED = ['DUPERSID', 'SEX', 'RACETHX']  # consistent names
# Year-specific ones will be detected dynamically


def fix_corrupt_xlsx(filepath):
    """Fix corrupted xlsx metadata (h233.xlsx has bad date format)"""
    fixed_path = Path('/tmp') / f'{filepath.stem}_fixed.xlsx'
    
    with zipfile.ZipFile(filepath, 'r') as zin:
        with zipfile.ZipFile(fixed_path, 'w') as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == 'docProps/core.xml':
                    text = data.decode('utf-8')
                    text = re.sub(r'2023-\s*7-', '2023-07-', text)
                    data = text.encode('utf-8')
                zout.writestr(item, data)
    
    return fixed_path


def load_demographic_file(filepath, year):
    """Load demographic file, handling corrupt metadata"""
    yr = YEAR_SUFFIXES[year]
    
    # Build list of columns we want
    cols_wanted = list(DEMO_COLS_NEEDED)
    
    # Add year-specific columns
    year_specific = {
        f'AGE{yr}X': 'AGE',
        f'INSCOV{yr}': 'INSCOV',
        f'POVCAT{yr}': 'POVCAT',
        f'POVLEV{yr}': 'POVLEV',
        f'REGION{yr}': 'REGION',
        f'PERWT{yr}F': 'PERWT',
        f'MARRY{yr}X': 'MARRY',
    }
    cols_wanted.extend(year_specific.keys())
    
    # Also look for education and MSA
    # EDUCYR and MSA naming varies — we'll detect them
    
    try:
        df = pd.read_excel(filepath, engine='openpyxl')
    except ValueError:
        print(f"  ⚠️  Fixing corrupt metadata in {filepath.name}...")
        fixed_path = fix_corrupt_xlsx(filepath)
        df = pd.read_excel(fixed_path, engine='openpyxl')
    
    # Find education variable
    edu_cols = [c for c in df.columns if 'EDUCYR' in c or 'EDUYRDG' in c or 'HIDEG' in c]
    # Find MSA variable
    msa_cols = [c for c in df.columns if c.startswith('MSA') and c[-2:] == yr]
    
    # Select only columns that exist
    available = [c for c in cols_wanted if c in df.columns]
    if edu_cols:
        available.extend([c for c in edu_cols if c in df.columns])
    if msa_cols:
        available.extend(msa_cols)
    
    df = df[available].copy()
    
    # Rename year-specific columns to standard names
    rename_map = {k: v for k, v in year_specific.items() if k in df.columns}
    if msa_cols:
        rename_map[msa_cols[0]] = 'MSA'
    df = df.rename(columns=rename_map)
    
    return df, edu_cols, msa_cols


def load_and_merge_year(year):
    """Load, filter, and merge dental + demographic data for one year"""
    yr = YEAR_SUFFIXES[year]
    
    print(f"\n{'='*60}")
    print(f"  LOADING {year} DATA")
    print(f"{'='*60}")
    
    # --- Load dental data ---
    dental_path = DENTAL_FILES[year]
    print(f"\n  Dental: {dental_path.name}")
    df_dental = pd.read_excel(dental_path, engine='openpyxl')
    print(f"    Total dental visits: {len(df_dental):,}")
    
    # Filter for orthodontic visits
    df_ortho = df_dental[df_dental['ORTHDONX'] == 1].copy()
    print(f"    Orthodontic visits: {len(df_ortho):,}")
    
    # Filter for STEM visits only
    df_stem = df_ortho[df_ortho['FFDVTYPE'] == 1].copy()
    print(f"    Stem visits only: {len(df_stem):,}")
    print(f"    Unique stem patients: {df_stem['DUPERSID'].nunique()}")
    
    # Rename dental expenditure variables
    dental_rename = {}
    for prefix in DENTAL_VAR_MAP:
        old_name = f'{prefix}{yr}X'
        if old_name in df_stem.columns:
            dental_rename[old_name] = DENTAL_VAR_MAP[prefix]
    df_stem = df_stem.rename(columns=dental_rename)
    
    # Keep only needed dental columns
    dental_keep = ['DUPERSID', 'DVXP', 'DVSF', 'DVPV', 'DVMD', 'DVMR', 'FFDVTYPE', 'ORTHDONX']
    dental_keep = [c for c in dental_keep if c in df_stem.columns]
    df_stem = df_stem[dental_keep]
    
    # --- Load demographic data ---
    demo_path = DEMO_FILES[year]
    print(f"\n  Demographic: {demo_path.name}")
    df_demo, edu_cols, msa_cols = load_demographic_file(demo_path, year)
    print(f"    Person records: {len(df_demo):,}")
    print(f"    Columns loaded: {list(df_demo.columns)}")
    if edu_cols:
        print(f"    Education var found: {edu_cols}")
    if msa_cols:
        print(f"    MSA var found: {msa_cols}")
    
    # --- Merge ---
    df_merged = df_stem.merge(df_demo, on='DUPERSID', how='inner')
    print(f"\n  Merged: {len(df_merged)} records")
    print(f"  Match rate: {len(df_merged)/len(df_stem)*100:.1f}%")
    
    # Add year column
    df_merged['data_year'] = year
    
    return df_merged


# ==============================================================
# MAIN PIPELINE
# ==============================================================
print("="*60)
print("STEP 1: MULTI-YEAR DATA LOADING & MERGE")
print("Filtering for FLAT-FEE STEM patients only")
print("="*60)

all_years = []
for year in [2021, 2022, 2023]:
    df_year = load_and_merge_year(year)
    all_years.append(df_year)

# Combine all years
df_combined = pd.concat(all_years, ignore_index=True)

# --- Person-level aggregation ---
# Some patients might have >1 stem visit in a year (rare)
# Aggregate expenditure, keep first instance of demographics
agg_dict = {
    'DVXP': 'sum',       # Sum total expenditure across stem visits
    'DVSF': 'sum',       # Sum out-of-pocket
    'DVPV': 'sum',       # Sum private insurance
    'AGE': 'first',      # Demographics are person-level (same for all visits)
    'SEX': 'first',
    'RACETHX': 'first',
    'INSCOV': 'first',
    'POVCAT': 'first',
    'REGION': 'first',
    'MARRY': 'first',
    'data_year': 'first',
}

# Add POVLEV, PERWT, MSA if they exist
for col in ['POVLEV', 'PERWT', 'MSA']:
    if col in df_combined.columns:
        agg_dict[col] = 'first'

# Add education columns if they exist
for col in df_combined.columns:
    if 'EDUCYR' in col or 'EDUYRDG' in col or 'HIDEG' in col:
        agg_dict[col] = 'first'

# Only aggregate columns that exist
agg_dict = {k: v for k, v in agg_dict.items() if k in df_combined.columns}

df_person = df_combined.groupby('DUPERSID').agg(agg_dict).reset_index()

print(f"\n{'='*60}")
print(f"  FINAL COMBINED DATASET")
print(f"{'='*60}")
print(f"\n  Total person-level records: {len(df_person)}")
print(f"  Years covered: {sorted(df_person['data_year'].unique())}")
print(f"  Patients per year:")
for yr in sorted(df_person['data_year'].unique()):
    n = len(df_person[df_person['data_year'] == yr])
    print(f"    {yr}: {n} patients")

print(f"\n  Expenditure (DVXP) - Total cost per person:")
print(f"    Mean:   ${df_person['DVXP'].mean():,.2f}")
print(f"    Median: ${df_person['DVXP'].median():,.2f}")
print(f"    Min:    ${df_person['DVXP'].min():,.2f}")
print(f"    Max:    ${df_person['DVXP'].max():,.2f}")
print(f"    Std:    ${df_person['DVXP'].std():,.2f}")
print(f"    Zero expenditure: {(df_person['DVXP'] == 0).sum()}")
print(f"    Positive expenditure: {(df_person['DVXP'] > 0).sum()}")

print(f"\n  Columns: {list(df_person.columns)}")
print(f"\n  First 5 rows:")
print(df_person.head().to_string())

# Save
output_path = BASE_DIR / 'outputs' / 'processed_data' / 'stem_patients_multiyear.csv'
output_path.parent.mkdir(parents=True, exist_ok=True)
df_person.to_csv(output_path, index=False)
print(f"\n  ✅ Saved to: {output_path}")
print(f"  File size: {output_path.stat().st_size / 1024:.1f} KB")

print(f"\n{'='*60}")
print(f"  STEP 1 COMPLETE — READY FOR REVIEW")
print(f"{'='*60}")
