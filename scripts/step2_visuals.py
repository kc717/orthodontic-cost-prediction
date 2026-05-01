"""
Step 2b: Add FAMSZEYR + Generate Visualizations
=================================================
1. Adds family size variable to the stem dataset
2. Creates publication-quality visualizations:
   - Cost distribution histogram (stem-only)
   - Cost by year bar chart (inflation trend)
   - Sample composition charts (age, insurance, region)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import zipfile, re
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set publication-quality style
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'figure.dpi': 150,
    'savefig.dpi': 150,
})

BASE = Path('/Users/kevinsmac/Downloads/MPES')
FIG_DIR = BASE / 'outputs' / 'figures' / 'step2'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================
# 1. ADD FAMSZEYR TO DATASET
# ==============================================================
print("="*60)
print("ADDING FAMSZEYR TO DATASET")
print("="*60)

stem = pd.read_csv(BASE / 'outputs/processed_data/stem_patients_multiyear.csv')

def load_demo(path, cols):
    try:
        return pd.read_excel(path, usecols=lambda c: c in cols, engine='openpyxl')
    except:
        fixed = Path('/tmp') / f'{Path(path).stem}_fixed.xlsx'
        if not fixed.exists():
            with zipfile.ZipFile(path, 'r') as zin:
                with zipfile.ZipFile(fixed, 'w') as zout:
                    for item in zin.infolist():
                        data = zin.read(item.filename)
                        if item.filename == 'docProps/core.xml':
                            text = data.decode('utf-8')
                            text = re.sub(r'2023-\s*7-', '2023-07-', text)
                            data = text.encode('utf-8')
                        zout.writestr(item, data)
        return pd.read_excel(fixed, usecols=lambda c: c in cols, engine='openpyxl')

files = {
    2021: (BASE / 'data/Demographic/h233.xlsx', 'FAMSZE21'),
    2022: (BASE / 'data/Demographic/h243.xlsx', 'FAMSZE22'),
    2023: (BASE / 'data/Demographic/h251.xlsx', 'FAMSZE23'),
}

all_fam = []
for year, (path, fam_col) in files.items():
    needed = ['DUPERSID', fam_col, 'FAMSZEYR']
    df = load_demo(path, needed)
    df = df.rename(columns={fam_col: 'FAMSZE'})
    df['data_year'] = year
    all_fam.append(df[['DUPERSID', 'FAMSZEYR', 'data_year']])

fam_df = pd.concat(all_fam, ignore_index=True)

# Merge with stem data
stem = stem.merge(fam_df, on=['DUPERSID', 'data_year'], how='left')
print(f"  FAMSZEYR added: {stem['FAMSZEYR'].notna().sum()}/{len(stem)} matched")
print(f"  FAMSZEYR missing: {stem['FAMSZEYR'].isna().sum()}")
print(f"  Range: {stem['FAMSZEYR'].min():.0f} to {stem['FAMSZEYR'].max():.0f}")

# Save updated dataset
stem.to_csv(BASE / 'outputs/processed_data/stem_patients_multiyear.csv', index=False)
print(f"  ✅ Updated dataset saved ({len(stem)} rows, {len(stem.columns)} columns)")
print(f"  Columns: {list(stem.columns)}")

# ==============================================================
# 2. VISUALIZATIONS
# ==============================================================
print(f"\n{'='*60}")
print("GENERATING VISUALIZATIONS")
print("="*60)

# Color palette
COLORS = {
    'primary': '#2563EB',
    'secondary': '#7C3AED',
    'accent': '#10B981',
    'warm': '#F59E0B',
    'danger': '#EF4444',
    'slate': '#64748B',
}
PIE_COLORS = ['#2563EB', '#7C3AED', '#10B981', '#F59E0B', '#EF4444', '#64748B', '#EC4899']

# --- Figure 1: Cost Distribution Histogram ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: All stem patients
pos = stem[stem['DVXP'] > 0]['DVXP']
axes[0].hist(pos, bins=30, color=COLORS['primary'], edgecolor='white', alpha=0.85)
axes[0].axvline(pos.mean(), color=COLORS['danger'], linestyle='--', linewidth=2, label=f'Mean: ${pos.mean():,.0f}')
axes[0].axvline(pos.median(), color=COLORS['accent'], linestyle='--', linewidth=2, label=f'Median: ${pos.median():,.0f}')
axes[0].set_xlabel('Total Orthodontic Expenditure ($)')
axes[0].set_ylabel('Number of Patients')
axes[0].set_title('Cost Distribution — Stem Patients Only')
axes[0].legend(fontsize=10)
axes[0].xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
skew = pos.skew()
axes[0].text(0.95, 0.95, f'n = {len(pos)}\nSkewness = {skew:.2f}',
             transform=axes[0].transAxes, ha='right', va='top',
             fontsize=10, bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))

# Right: Log-transformed
log_vals = np.log(pos)
axes[1].hist(log_vals, bins=30, color=COLORS['secondary'], edgecolor='white', alpha=0.85)
axes[1].axvline(log_vals.mean(), color=COLORS['danger'], linestyle='--', linewidth=2, label=f'Mean: {log_vals.mean():.2f}')
axes[1].axvline(log_vals.median(), color=COLORS['accent'], linestyle='--', linewidth=2, label=f'Median: {log_vals.median():.2f}')
axes[1].set_xlabel('Log(Expenditure)')
axes[1].set_ylabel('Number of Patients')
axes[1].set_title('Log-Transformed Distribution')
axes[1].legend(fontsize=10)
log_skew = log_vals.skew()
axes[1].text(0.95, 0.95, f'Skewness = {log_skew:.2f}',
             transform=axes[1].transAxes, ha='right', va='top',
             fontsize=10, bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))

plt.suptitle('Orthodontic Treatment Cost Distribution (Flat-Fee Stem Patients, 2021-2023)', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig1_cost_distribution_stem.png')
plt.close()
print("  ✅ fig1_cost_distribution_stem.png saved")

# --- Figure 2: Cost by Year Bar Chart ---
fig, ax = plt.subplots(figsize=(8, 5))

year_stats = stem[stem['DVXP'] > 0].groupby('data_year')['DVXP'].agg(['mean', 'median', 'count'])
x = range(len(year_stats))
width = 0.35

bars1 = ax.bar([i - width/2 for i in x], year_stats['mean'], width, 
               label='Mean', color=COLORS['primary'], edgecolor='white', alpha=0.9)
bars2 = ax.bar([i + width/2 for i in x], year_stats['median'], width,
               label='Median', color=COLORS['accent'], edgecolor='white', alpha=0.9)

# Add value labels
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
            f'${bar.get_height():,.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
            f'${bar.get_height():,.0f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Add n labels
for i, n in enumerate(year_stats['count']):
    ax.text(i, 100, f'n={n}', ha='center', va='bottom', fontsize=9, color='gray')

ax.set_xlabel('Year')
ax.set_ylabel('Orthodontic Treatment Cost ($)')
ax.set_title('Orthodontic Costs Trending Upward (2021-2023)', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(year_stats.index.astype(int))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'${x:,.0f}'))
ax.legend()
ax.set_ylim(0, max(year_stats['mean'].max(), year_stats['median'].max()) * 1.2)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Add % increase annotation
mean_21 = year_stats.loc[2021, 'mean']
mean_23 = year_stats.loc[2023, 'mean']
pct_change = (mean_23 - mean_21) / mean_21 * 100
ax.text(0.98, 0.95, f'+{pct_change:.1f}% increase\n2021→2023',
        transform=ax.transAxes, ha='right', va='top', fontsize=11, fontweight='bold',
        color=COLORS['danger'], bbox=dict(boxstyle='round,pad=0.4', facecolor='#FEE2E2', alpha=0.8))

plt.tight_layout()
plt.savefig(FIG_DIR / 'fig2_cost_by_year.png')
plt.close()
print("  ✅ fig2_cost_by_year.png saved")

# --- Figure 3: Sample Composition (4 panels) ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Panel A: Age Groups
age_bins = [0, 12, 18, 35, 100]
age_labels = ['Children\n(6-12)', 'Teens\n(13-18)', 'Young Adults\n(19-35)', 'Adults\n(36+)']
stem['AGE_GROUP'] = pd.cut(stem['AGE'], bins=age_bins, labels=age_labels)
age_counts = stem['AGE_GROUP'].value_counts().reindex(age_labels)
bars = axes[0,0].bar(age_labels, age_counts.values, color=[COLORS['primary'], COLORS['secondary'], 
                                                            COLORS['accent'], COLORS['warm']],
                     edgecolor='white', alpha=0.9)
for bar, val in zip(bars, age_counts.values):
    pct = val / len(stem) * 100
    axes[0,0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 3,
                   f'{val}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=9)
axes[0,0].set_title('A. Age Distribution', fontweight='bold')
axes[0,0].set_ylabel('Number of Patients')
axes[0,0].spines['top'].set_visible(False)
axes[0,0].spines['right'].set_visible(False)

# Panel B: Insurance Type
inscov_map = {1: 'Private', 2: 'Public Only', 3: 'Uninsured'}
inscov_data = stem['INSCOV'].map(inscov_map).value_counts()
wedges, texts, autotexts = axes[0,1].pie(inscov_data.values, labels=inscov_data.index,
                                          autopct='%1.1f%%', startangle=90,
                                          colors=[COLORS['primary'], COLORS['accent'], COLORS['danger']],
                                          textprops={'fontsize': 10})
for t in autotexts:
    t.set_fontweight('bold')
axes[0,1].set_title('B. Insurance Coverage', fontweight='bold')

# Panel C: Region
region_map = {1: 'Northeast', 2: 'Midwest', 3: 'South', 4: 'West'}
region_data = stem['REGION'].map(region_map).value_counts().reindex(['Northeast', 'Midwest', 'South', 'West'])
bars = axes[1,0].barh(region_data.index, region_data.values, 
                       color=[COLORS['primary'], COLORS['secondary'], COLORS['accent'], COLORS['warm']],
                       edgecolor='white', alpha=0.9)
for bar, val in zip(bars, region_data.values):
    pct = val / len(stem) * 100
    axes[1,0].text(bar.get_width() + 3, bar.get_y() + bar.get_height()/2.,
                   f'{val} ({pct:.1f}%)', ha='left', va='center', fontsize=10)
axes[1,0].set_title('C. Geographic Region', fontweight='bold')
axes[1,0].set_xlabel('Number of Patients')
axes[1,0].spines['top'].set_visible(False)
axes[1,0].spines['right'].set_visible(False)

# Panel D: Race/Ethnicity
race_map = {1: 'Hispanic', 2: 'NH White', 3: 'NH Black', 4: 'NH Asian', 5: 'NH Other'}
race_data = stem['RACETHX'].map(race_map).value_counts()
bars = axes[1,1].bar(race_data.index, race_data.values, color=PIE_COLORS[:len(race_data)],
                      edgecolor='white', alpha=0.9)
for bar, val in zip(bars, race_data.values):
    pct = val / len(stem) * 100
    axes[1,1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 3,
                   f'{val}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=9)
axes[1,1].set_title('D. Race/Ethnicity', fontweight='bold')
axes[1,1].set_ylabel('Number of Patients')
axes[1,1].tick_params(axis='x', rotation=15)
axes[1,1].spines['top'].set_visible(False)
axes[1,1].spines['right'].set_visible(False)

plt.suptitle('Sample Composition — Orthodontic Stem Patients (N=552, 2021-2023)',
             fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / 'fig3_sample_composition.png')
plt.close()
print("  ✅ fig3_sample_composition.png saved")

print(f"\n{'='*60}")
print(f"ALL DONE — 3 figures saved to: {FIG_DIR}")
print(f"{'='*60}")
