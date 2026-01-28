# Project Organization Guide

This document explains how the orthodontic cost prediction project is organized.

## 📁 Directory Structure

```
Capstone-data/
│
├── 📄 README.md                      # Project overview and documentation
├── 📄 PROJECT_STRUCTURE.md           # This file - project organization guide  
├── 📄 requirements.txt               # Python package dependencies
├── 📄 environment.yml                # Conda environment specification
├── 📄 config.py                      # Configuration settings and constants
├── 📄 .gitignore                     # Git ignore patterns
│
├── 📂 data/                          # Raw data files (excluded from git)
│   ├── Dental/
│   │   └── h248b.xlsx               # MEPS 2023 Dental Visits data
│   └── Demographic/
│       └── h251.xlsx                # MEPS 2023 Full Year Consolidated data
│
├── 📂 documentation/                 # Data documentation from AHRQ
│   ├── Capstone Project Summary Report-1.pdf
│   ├── h248bcb.pdf                  # Dental visits codebook
│   ├── h248bdoc.pdf                 # Dental visits full documentation
│   ├── h251cb.pdf                   # Consolidated data codebook
│   └── h251doc.pdf                  # Consolidated data full documentation
│
├── 📂 notebooks/                     # Jupyter notebooks for analysis
│   ├── README.md                    # Notebook usage guide
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_baseline_models.ipynb
│   └── 05_advanced_models.ipynb
│
├── 📂 src/                          # Source code modules
│   ├── __init__.py                  # Package initialization
│   ├── data_loading.py              # Functions to load and merge MEPS data
│   ├── preprocessing.py             # Data cleaning and transformation
│   ├── feature_engineering.py       # Feature creation (to be created)
│   ├── modeling.py                  # Model training functions (to be created)
│   └── visualization.py             # Plotting and visualization utilities
│
├── 📂 scripts/                      # Standalone executable scripts
│   ├── run_eda.py                   # Execute exploratory data analysis
│   ├── train_models.py              # Train all models (to be created)
│   └── generate_report.py           # Create summary report (to be created)
│
├── 📂 outputs/                      # Generated outputs (excluded from git)
│   ├── figures/                     # Plots and visualizations
│   │   ├── 01_expenditure_distribution.png
│   │   ├── 02_payment_sources.png
│   │   ├── 03_expenditure_by_age.png
│   │   ├── 04_expenditure_by_gender.png
│   │   └── 05_flat_fee_analysis.png
│   ├── models/                      # Saved trained models
│   ├── results/                     # Analysis results and metrics
│   └── processed_data/              # Cleaned/processed datasets
│
└── 📂 tests/                        # Unit tests (to be created)
    └── test_preprocessing.py
```

## 🔑 Key Files Explained

### Configuration Files

- **config.py**: Centralized configuration with paths, variable names, model parameters
- **requirements.txt**: Python packages for pip installation
- **environment.yml**: Conda environment specification
- **.gitignore**: Prevents large data files from being tracked in git

### Source Code (`src/`)

Reusable Python modules organized by functionality:

- **data_loading.py**: 
  - Load MEPS dental and person data
  - Filter for orthodontic visits
  - Merge datasets on person ID
  
- **preprocessing.py**:
  - Handle MEPS missing value codes
  - Create missing data summaries
  - Create age groups
  - Encode categorical variables
  
- **visualization.py**:
  - Plot expenditure distributions
  - Visualize payment sources
  - Create comparison charts
  - Model performance plots

### Scripts (`scripts/`)

End-to-end executable scripts:

- **run_eda.py**: Complete exploratory data analysis pipeline
- **train_models.py**: Train all ML models (to be created)
- **generate_report.py**: Produce summary report (to be created)

### Notebooks (`notebooks/`)

Interactive analysis in Jupyter notebooks, designed to run sequentially:

1. Exploratory data analysis
2. Data preprocessing
3. Feature engineering
4. Baseline models
5. Advanced models

## 🚀 Getting Started

### 1. Environment Setup

```bash
# Option A: Using pip
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Option B: Using conda
conda env create -f environment.yml
conda activate ortho-cost-prediction
```

### 2. Data Placement

Ensure MEPS data files are in the correct locations:
- `data/Dental/h248b.xlsx`
- `data/Demographic/h251.xlsx`

### 3. Run Analysis

```bash
# Exploratory Data Analysis
python scripts/run_eda.py

# Or use notebooks
jupyter notebook
```

## 📊 Output Locations

All generated outputs go to the `outputs/` directory:

- **Figures**: `outputs/figures/` - PNG images of plots
- **Models**: `outputs/models/` - Trained model files (.pkl, .joblib)
- **Results**: `outputs/results/` - CSV/JSON with metrics and predictions
- **Processed Data**: `outputs/processed_data/` - Cleaned datasets ready for modeling

## 🔄 Typical Workflow

1. **Data Loading**: Use `src/data_loading.py` functions
2. **Exploration**: Run `scripts/run_eda.py` or first notebook
3. **Preprocessing**: Use `src/preprocessing.py` or second notebook
4. **Feature Engineering**: Create derived variables
5. **Modeling**: Train and evaluate models
6. **Visualization**: Generate plots with `src/visualization.py`
7. **Reporting**: Compile results into report

## 📝 Best Practices

1. **Never commit data files** - They're large and contain sensitive data
2. **Use config.py** - Don't hardcode paths or parameters
3. **Import from src/** - Reuse functions instead of duplicating code
4. **Document notebooks** - Add markdown cells explaining each step
5. **Save outputs properly** - Use the designated output directories
6. **Version control** - Commit code changes with meaningful messages

## 🔧 Configuration

Key settings in `config.py`:

- **DATA_DIR**: Location of raw data files
- **OUTPUT_DIR**: Where to save results
- **OUTCOME_VAR**: Target variable (DVXP23X - total expenditure)
- **PREDICTOR_VARS**: List of predictor variables
- **TRAIN_SIZE, VAL_SIZE, TEST_SIZE**: Data split ratios
- **RANDOM_STATE**: Seed for reproducibility

## 📚 References

- MEPS Documentation: https://meps.ahrq.gov/
- Codebooks: See `documentation/` folder
- Project Proposal: `documentation/Capstone Project Summary Report-1.pdf`

## 💡 Tips

- Start by exploring the codebooks in `documentation/`
- Use `config.py` constants instead of hardcoding values
- Import functions from `src/` modules in notebooks
- Save intermediate results to `outputs/processed_data/`
- Check `.gitignore` before committing to avoid uploading large files

---

**Last Updated**: January 28, 2026  
**Maintained by**: Kevin Chen
