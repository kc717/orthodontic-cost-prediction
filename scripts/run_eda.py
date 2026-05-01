"""
Orthodontic Treatment Cost Prediction - Exploratory Data Analysis
Kevin Chen - MS Health Informatics Capstone Project
Date: January 28, 2026

This script performs comprehensive EDA on MEPS 2023 data:
- h248b: Dental Visits file (orthodontic visits)
- h251: Full Year Consolidated file (person-level predictors)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style for professional visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 10

# Create output directory for figures
output_dir = Path('EDA_Output')
output_dir.mkdir(exist_ok=True)

print("="*80)
print("MEPS 2023 ORTHODONTIC TREATMENT COST - EXPLORATORY DATA ANALYSIS")
print("="*80)
print()

# =============================================================================
# 1. LOAD DATA FILES
# =============================================================================
print("STEP 1: Loading Data Files")
print("-"*80)

# Load Dental Visits file (h248b)
dental_path = Path('Data/Dental/h248b.xlsx')
print(f"Loading dental visits data from: {dental_path}")
df_dental = pd.read_excel(dental_path)
print(f"[OK] Dental visits data loaded: {df_dental.shape[0]:,} records, {df_dental.shape[1]} variables")

# Load Full Year Consolidated file (h251)
demographic_path = Path('Data/Demographic/h251.xlsx')
print(f"Loading consolidated person-level data from: {demographic_path}")
df_person = pd.read_excel(demographic_path)
print(f"[OK] Person-level data loaded: {df_person.shape[0]:,} records, {df_person.shape[1]} variables")
print()

# =============================================================================
# 2. FILTER FOR ORTHODONTIC VISITS
# =============================================================================
print("STEP 2: Filtering for Orthodontic Visits")
print("-"*80)

print(f"Total dental visits in dataset: {len(df_dental):,}")
print("\nBreakdown by ORTHDONX variable:")
print(df_dental['ORTHDONX'].value_counts().sort_index())

# Filter for orthodontic visits (ORTHDONX = 1)
df_ortho = df_dental[df_dental['ORTHDONX'] == 1].copy()
print(f"\n[OK] Orthodontic visits (ORTHDONX=1): {len(df_ortho):,} visits")
print(f"  Percentage of total dental visits: {len(df_ortho)/len(df_dental)*100:.1f}%")

# Get unique persons with orthodontic visits
unique_persons_ortho = df_ortho['DUPERSID'].nunique()
print(f"  Unique persons with orthodontic visits: {unique_persons_ortho:,}")
print()

# =============================================================================
# 3. MERGE DATASETS
# =============================================================================
print("STEP 3: Merging Dental and Person-Level Data")
print("-"*80)

# Merge on DUPERSID
df_merged = df_ortho.merge(df_person, on='DUPERSID', how='inner', suffixes=('_dental', '_person'))
print(f"[OK] Merged dataset created: {len(df_merged):,} records")
print(f"  Variables after merge: {df_merged.shape[1]}")
print(f"  Successfully matched orthodontic visits to person records: {len(df_merged)/len(df_ortho)*100:.1f}%")
print()

# =============================================================================
# 4. KEY VARIABLES OVERVIEW
# =============================================================================
print("STEP 4: Key Variables Overview")
print("-"*80)

# Outcome variable: Total expenditure
print("\n4A. OUTCOME VARIABLE: Total Orthodontic Expenditure (DVXP23X)")
print("-"*60)
outcome_stats = df_merged['DVXP23X'].describe()
print(outcome_stats)
print(f"\nTotal orthodontic expenditures in dataset: ${df_merged['DVXP23X'].sum():,.2f}")
print(f"Records with zero expenditure: {(df_merged['DVXP23X'] == 0).sum()} ({(df_merged['DVXP23X'] == 0).sum()/len(df_merged)*100:.1f}%)")
print(f"Records with positive expenditure: {(df_merged['DVXP23X'] > 0).sum()} ({(df_merged['DVXP23X'] > 0).sum()/len(df_merged)*100:.1f}%)")

# Payment sources breakdown
print("\n4B. PAYMENT SOURCES BREAKDOWN")
print("-"*60)
payment_sources = {
    'Self/Family (Out-of-Pocket)': 'DVSF23X',
    'Private Insurance': 'DVPV23X',
    'Medicaid': 'DVMD23X',
    'Medicare': 'DVMR23X',
    'TRICARE': 'DVTR23X',
    'VA/CHAMPVA': 'DVVA23X',
    'Other Federal': 'DVOF23X',
    'State/Local Gov': 'DVSL23X',
    'Workers Comp': 'DVWC23X',
    'Other Insurance': 'DVOT23X'
}

payment_summary = []
for source, var in payment_sources.items():
    total = df_merged[var].sum()
    mean = df_merged[var].mean()
    pct_with_payment = (df_merged[var] > 0).sum() / len(df_merged) * 100
    payment_summary.append({
        'Source': source,
        'Total Amount': total,
        'Mean Payment': mean,
        '% with Payment': pct_with_payment
    })

payment_df = pd.DataFrame(payment_summary)
payment_df = payment_df.sort_values('Total Amount', ascending=False)
print(payment_df.to_string(index=False))

# Key demographic variables
print("\n4C. KEY DEMOGRAPHIC VARIABLES (from h251)")
print("-"*60)

# Age distribution
if 'AGE23X' in df_merged.columns:
    print(f"\nAge Distribution:")
    print(df_merged['AGE23X'].describe())
    
    # Create age groups
    df_merged['age_group'] = pd.cut(df_merged['AGE23X'], 
                                     bins=[0, 12, 18, 25, 35, 50, 100],
                                     labels=['0-12', '13-18', '19-25', '26-35', '36-50', '50+'])
    print(f"\nAge Groups:")
    print(df_merged['age_group'].value_counts().sort_index())

# Gender distribution
if 'SEX' in df_merged.columns:
    print(f"\n\nGender Distribution:")
    print(df_merged['SEX'].value_counts())

# Race/Ethnicity
if 'RACETHX' in df_merged.columns:
    print(f"\n\nRace/Ethnicity Distribution:")
    print(df_merged['RACETHX'].value_counts())

# Insurance status
if 'INSCOV23' in df_merged.columns:
    print(f"\n\nInsurance Coverage Status:")
    print(df_merged['INSCOV23'].value_counts())

print()

# =============================================================================
# 5. MISSING DATA ANALYSIS
# =============================================================================
print("STEP 5: Missing Data Analysis")
print("-"*80)

# Calculate missing percentages
missing_data = pd.DataFrame({
    'Variable': df_merged.columns,
    'Missing_Count': df_merged.isnull().sum(),
    'Missing_Percentage': (df_merged.isnull().sum() / len(df_merged) * 100)
})
missing_data = missing_data[missing_data['Missing_Count'] > 0].sort_values('Missing_Percentage', ascending=False)

if len(missing_data) > 0:
    print(f"Variables with missing data: {len(missing_data)}")
    print("\nTop 20 variables with highest missing percentages:")
    print(missing_data.head(20).to_string(index=False))
else:
    print("[OK] No missing data detected in the merged dataset!")

print()

# =============================================================================
# 6. VISUALIZATIONS
# =============================================================================
print("STEP 6: Creating Visualizations")
print("-"*80)

# 6A. Distribution of Total Expenditures
print("Creating Figure 1: Distribution of Orthodontic Expenditures...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram with all data
axes[0].hist(df_merged['DVXP23X'], bins=50, edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Total Expenditure ($)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of Total Orthodontic Expenditures (All Visits)')
axes[0].axvline(df_merged['DVXP23X'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: ${df_merged["DVXP23X"].mean():.2f}')
axes[0].axvline(df_merged['DVXP23X'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: ${df_merged["DVXP23X"].median():.2f}')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Histogram excluding zeros
df_positive = df_merged[df_merged['DVXP23X'] > 0]
axes[1].hist(df_positive['DVXP23X'], bins=50, edgecolor='black', alpha=0.7, color='orange')
axes[1].set_xlabel('Total Expenditure ($)')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Distribution of Orthodontic Expenditures (Positive Values Only)')
axes[1].axvline(df_positive['DVXP23X'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: ${df_positive["DVXP23X"].mean():.2f}')
axes[1].axvline(df_positive['DVXP23X'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: ${df_positive["DVXP23X"].median():.2f}')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / '01_expenditure_distribution.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {output_dir}/01_expenditure_distribution.png")
plt.close()

# 6B. Payment Source Breakdown
print("Creating Figure 2: Payment Sources Breakdown...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Pie chart of total amounts
payment_totals = payment_df[payment_df['Total Amount'] > 0]
axes[0].pie(payment_totals['Total Amount'], labels=payment_totals['Source'], autopct='%1.1f%%', startangle=90)
axes[0].set_title('Distribution of Total Payments by Source')

# Bar chart of average payments
axes[1].barh(payment_df['Source'], payment_df['Mean Payment'], color='steelblue')
axes[1].set_xlabel('Mean Payment ($)')
axes[1].set_title('Average Payment by Source')
axes[1].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(output_dir / '02_payment_sources.png', dpi=300, bbox_inches='tight')
print(f"  [OK] Saved: {output_dir}/02_payment_sources.png")
plt.close()

# 6C. Expenditures by Age Group
if 'age_group' in df_merged.columns:
    print("Creating Figure 3: Expenditures by Age Group...")
    fig, ax = plt.subplots(figsize=(12, 6))
    
    df_merged.boxplot(column='DVXP23X', by='age_group', ax=ax, patch_artist=True)
    ax.set_xlabel('Age Group')
    ax.set_ylabel('Total Expenditure ($)')
    ax.set_title('Orthodontic Expenditures by Age Group')
    plt.suptitle('')  # Remove default title
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / '03_expenditure_by_age.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: {output_dir}/03_expenditure_by_age.png")
    plt.close()

# 6D. Expenditures by Gender
if 'SEX' in df_merged.columns:
    print("Creating Figure 4: Expenditures by Gender...")
    fig, ax = plt.subplots(figsize=(10, 6))
    
    df_merged.boxplot(column='DVXP23X', by='SEX', ax=ax, patch_artist=True)
    ax.set_xlabel('Gender')
    ax.set_ylabel('Total Expenditure ($)')
    ax.set_title('Orthodontic Expenditures by Gender')
    plt.suptitle('')  # Remove default title
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / '04_expenditure_by_gender.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: {output_dir}/04_expenditure_by_gender.png")
    plt.close()

# 6E. Flat Fee Analysis
if 'FFDVTYPE' in df_merged.columns:
    print("Creating Figure 5: Flat Fee vs. Simple Visit Analysis...")
    
    # Create flat fee categories
    df_merged['visit_type'] = df_merged['FFDVTYPE'].map({
        -1: 'Simple Visit',
        1: 'Flat Fee - Stem',
        2: 'Flat Fee - Leaf'
    })
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Count by visit type
    visit_counts = df_merged['visit_type'].value_counts()
    axes[0].bar(visit_counts.index, visit_counts.values, color=['steelblue', 'orange', 'green'])
    axes[0].set_ylabel('Number of Visits')
    axes[0].set_title('Distribution of Visit Types')
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].tick_params(axis='x', rotation=15)
    
    # Expenditure by visit type
    df_merged.boxplot(column='DVXP23X', by='visit_type', ax=axes[1], patch_artist=True)
    axes[1].set_xlabel('Visit Type')
    axes[1].set_ylabel('Total Expenditure ($)')
    axes[1].set_title('Expenditures by Visit Type')
    plt.suptitle('')
    axes[1].grid(True, alpha=0.3)
    axes[1].tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    plt.savefig(output_dir / '05_flat_fee_analysis.png', dpi=300, bbox_inches='tight')
    print(f"  [OK] Saved: {output_dir}/05_flat_fee_analysis.png")
    plt.close()

print()

# =============================================================================
# 7. SUMMARY STATISTICS TABLE
# =============================================================================
print("STEP 7: Creating Summary Statistics Table")
print("-"*80)

summary_stats = {
    'Metric': [
        'Total Orthodontic Visits',
        'Unique Persons',
        'Mean Expenditure per Visit',
        'Median Expenditure per Visit',
        'Total Expenditures',
        'Mean Out-of-Pocket',
        'Mean Private Insurance',
        'Visits with Zero Expenditure',
        'Mean Age',
        'Age Range'
    ],
    'Value': [
        f"{len(df_merged):,}",
        f"{df_merged['DUPERSID'].nunique():,}",
        f"${df_merged['DVXP23X'].mean():,.2f}",
        f"${df_merged['DVXP23X'].median():,.2f}",
        f"${df_merged['DVXP23X'].sum():,.2f}",
        f"${df_merged['DVSF23X'].mean():,.2f}",
        f"${df_merged['DVPV23X'].mean():,.2f}",
        f"{(df_merged['DVXP23X'] == 0).sum():,} ({(df_merged['DVXP23X'] == 0).sum()/len(df_merged)*100:.1f}%)",
        f"{df_merged['AGE23X'].mean():.1f} years" if 'AGE23X' in df_merged.columns else 'N/A',
        f"{df_merged['AGE23X'].min():.0f} - {df_merged['AGE23X'].max():.0f} years" if 'AGE23X' in df_merged.columns else 'N/A'
    ]
}

summary_df = pd.DataFrame(summary_stats)
print(summary_df.to_string(index=False))

# Save summary to CSV
summary_df.to_csv(output_dir / 'summary_statistics.csv', index=False)
print(f"\n[OK] Summary statistics saved to: {output_dir}/summary_statistics.csv")

# =============================================================================
# 8. SAVE PROCESSED DATA
# =============================================================================
print("\n" + "="*80)
print("STEP 8: Saving Processed Data")
print("-"*80)

# Save merged orthodontic dataset
output_file = output_dir / 'orthodontic_merged_data.csv'
df_merged.to_csv(output_file, index=False)
print(f"[OK] Merged dataset saved: {output_file}")
print(f"  Records: {len(df_merged):,}")
print(f"  Variables: {df_merged.shape[1]}")

# Create data dictionary for key variables
print("\nCreating data dictionary for key variables...")
key_vars = ['DUPERSID', 'DVXP23X', 'DVSF23X', 'DVPV23X', 'DVMD23X', 'DVMR23X', 
            'ORTHDONX', 'FFDVTYPE', 'AGE23X', 'SEX', 'RACETHX']
available_vars = [v for v in key_vars if v in df_merged.columns]

data_dict = {
    'Variable': available_vars,
    'Non_Null_Count': [df_merged[v].notna().sum() for v in available_vars],
    'Data_Type': [df_merged[v].dtype for v in available_vars],
    'Unique_Values': [df_merged[v].nunique() for v in available_vars]
}
dict_df = pd.DataFrame(data_dict)
dict_df.to_csv(output_dir / 'data_dictionary.csv', index=False)
print(f"[OK] Data dictionary saved: {output_dir}/data_dictionary.csv")

# =============================================================================
# COMPLETION
# =============================================================================
print("\n" + "="*80)
print("EDA COMPLETED SUCCESSFULLY!")
print("="*80)
print(f"\nAll outputs saved to: {output_dir}/")
print("\nGenerated Files:")
print("  1. 01_expenditure_distribution.png - Distribution plots of orthodontic costs")
print("  2. 02_payment_sources.png - Breakdown of payment sources")
print("  3. 03_expenditure_by_age.png - Costs by age group")
print("  4. 04_expenditure_by_gender.png - Costs by gender")
print("  5. 05_flat_fee_analysis.png - Flat fee vs simple visits")
print("  6. summary_statistics.csv - Key summary metrics")
print("  7. orthodontic_merged_data.csv - Merged dataset for analysis")
print("  8. data_dictionary.csv - Variable information")
print("\nReady to present to your PIs!")
print("="*80)
