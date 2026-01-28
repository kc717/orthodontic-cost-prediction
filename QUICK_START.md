# Quick Start Guide

Get up and running with the orthodontic cost prediction project in 5 minutes!

## ⚡ Fast Setup

### Step 1: Install Dependencies (2 min)

```bash
# Navigate to project directory
cd "Capstone data"

# Install Python packages
pip install -r requirements.txt
```

### Step 2: Verify Data (30 sec)

Check that data files are in place:
- ✅ `data/Dental/h248b.xlsx`
- ✅ `data/Demographic/h251.xlsx`

### Step 3: Run EDA (2 min)

```bash
# Run exploratory data analysis
python scripts/run_eda.py
```

This will generate:
- 5 visualizations in `outputs/figures/`
- Summary statistics CSV
- Merged dataset for analysis

## 📊 View Results

After running EDA, check these files:

1. **Figures** in `outputs/figures/`:
   - `01_expenditure_distribution.png` - Cost distributions
   - `02_payment_sources.png` - Insurance vs out-of-pocket
   - `03_expenditure_by_age.png` - Costs by age group
   - `04_expenditure_by_gender.png` - Gender comparison
   - `05_flat_fee_analysis.png` - Flat fee vs simple visits

2. **Data** in `outputs/processed_data/`:
   - `orthodontic_merged_data.csv` - Ready for modeling
   - `summary_statistics.csv` - Key metrics

## 🎯 Next Steps

### For Interactive Analysis

```bash
# Start Jupyter
jupyter notebook

# Open: notebooks/01_exploratory_data_analysis.ipynb
```

### For Python Scripting

```python
# In your Python script or notebook
import sys
sys.path.append('.')

from src.data_loading import load_and_prepare_data
from src.visualization import plot_expenditure_distribution

# Load data
df = load_and_prepare_data()

# Create visualization
plot_expenditure_distribution(df)
```

## 📖 Key Files to Review

1. **README.md** - Full project documentation
2. **PROJECT_STRUCTURE.md** - Detailed file organization
3. **config.py** - All configuration settings
4. **documentation/h248bcb.pdf** - Dental data codebook
5. **documentation/h251cb.pdf** - Person data codebook

## 🔍 Understanding the Data

### Key Variables

**Outcome (what we're predicting):**
- `DVXP23X` - Total orthodontic expenditure

**Key Predictors:**
- `AGE23X` - Patient age
- `SEX` - Gender
- `RACETHX` - Race/ethnicity
- `INSCOV23` - Insurance coverage
- `POVCAT23` - Poverty category
- `REGION23` - Geographic region

**Payment Sources:**
- `DVSF23X` - Out-of-pocket payments
- `DVPV23X` - Private insurance
- `DVMD23X` - Medicaid
- `DVMR23X` - Medicare

### Data Files

1. **h248b.xlsx** (Dental Visits)
   - 19,599 dental visits
   - 1,801 orthodontic visits
   - 47 variables
   
2. **h251.xlsx** (Person Data)
   - Person-level demographics
   - Insurance coverage
   - Socioeconomic status
   - 1,374 variables

## 🛠️ Common Tasks

### Load Data

```python
from src.data_loading import load_and_prepare_data

df = load_and_prepare_data()
print(f"Loaded {len(df):,} orthodontic visits")
```

### Create Visualization

```python
from src.visualization import plot_expenditure_distribution

fig = plot_expenditure_distribution(df, save=True)
```

### Check Missing Data

```python
from src.preprocessing import get_missing_summary

missing = get_missing_summary(df)
print(missing.head(20))
```

## ⚠️ Troubleshooting

### "Module not found"
```bash
# Make sure you're in the project directory
cd "Capstone data"

# Add project to Python path
export PYTHONPATH="${PYTHONPATH}:."  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;.        # Windows cmd
$env:PYTHONPATH += ";."              # Windows PowerShell
```

### "File not found"
- Check that data files are in `data/Dental/` and `data/Demographic/`
- Paths are defined in `config.py`

### "Memory error loading data"
- The person file (h251.xlsx) is 72 MB
- Loading takes 1-2 minutes
- Use `use_sample=True` for testing with smaller dataset

## 💡 Pro Tips

1. **Start small**: Use `use_sample=True` when testing code
   ```python
   df = load_and_prepare_data(use_sample=True, sample_size=100)
   ```

2. **Check config first**: All paths and variables in `config.py`

3. **Use modules**: Import from `src/` instead of copying code

4. **Save checkpoints**: Export processed data to avoid reprocessing
   ```python
   df.to_csv('outputs/processed_data/checkpoint.csv', index=False)
   ```

5. **Read codebooks**: Essential for understanding variable meanings
   - `documentation/h248bcb.pdf`
   - `documentation/h251cb.pdf`

## 📞 Need Help?

1. Check **README.md** for full documentation
2. Review **PROJECT_STRUCTURE.md** for file organization
3. Look at `config.py` for variable definitions
4. Consult MEPS codebooks in `documentation/`

## 🎓 Learning Path

1. ✅ **Week 1**: EDA and data understanding
2. 📊 **Week 2**: Data preprocessing and feature engineering
3. 🤖 **Week 3**: Baseline models (Linear Regression)
4. 🚀 **Week 4**: Advanced models (Random Forest, XGBoost)
5. 📈 **Week 5**: Model evaluation and interpretation
6. 💻 **Week 6**: Dashboard development (Streamlit)

---

**Ready to start?** Run `python scripts/run_eda.py` and explore the outputs!
