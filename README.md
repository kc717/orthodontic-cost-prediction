# Predicting Orthodontic Treatment Costs Using MEPS Data

**Student:** Kevin Chen  
**Program:** MS Health Informatics  
**Project:** INFO-B 691 Capstone Project  
**Advisors:** Gary Schwebach, Hakan Turkkahraman, Sydney Anyouh  
**Date:** Spring 2026

## Project Overview

This project investigates the determinants of orthodontic treatment costs within the U.S. healthcare system using the Medical Expenditure Panel Survey (MEPS) 2023 data. The goal is to develop predictive models to inform healthcare payers' benefit design strategies and patients' treatment decisions.

### Research Question
What combination of demographic, socioeconomic, insurance coverage, geographic, and health status variables most accurately predicts orthodontic treatment expenditures at the patient level?

## Data Sources

- **MEPS HC 248B**: 2023 Dental Visits file (orthodontic visit indicators and expenditures)
- **MEPS HC 251**: 2023 Full Year Consolidated Data file (person-level predictors)
- **Source**: Agency for Healthcare Research and Quality (AHRQ)
- **Data Year**: 2023

## Repository Structure

```
Capstone-data/
├── data/                          # Raw data files (not tracked in git)
│   ├── Dental/
│   │   └── h248b.xlsx            # MEPS Dental Visits data
│   └── Demographic/
│       └── h251.xlsx             # MEPS Full Year Consolidated data
│
├── documentation/                 # Data documentation and codebooks
│   ├── Capstone Project Summary Report-1.pdf
│   ├── h248bcb.pdf               # Dental visits codebook
│   ├── h248bdoc.pdf              # Dental visits documentation
│   ├── h251cb.pdf                # Consolidated data codebook
│   └── h251doc.pdf               # Consolidated data documentation
│
├── notebooks/                     # Jupyter notebooks for analysis
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_baseline_models.ipynb
│   └── 05_advanced_models.ipynb
│
├── src/                          # Source code modules
│   ├── __init__.py
│   ├── data_loading.py          # Data loading utilities
│   ├── preprocessing.py         # Data cleaning and preprocessing
│   ├── feature_engineering.py   # Feature creation functions
│   ├── modeling.py              # Model training and evaluation
│   └── visualization.py         # Plotting and visualization functions
│
├── outputs/                      # Generated outputs
│   ├── figures/                 # Plots and visualizations
│   ├── models/                  # Saved model files
│   ├── results/                 # Analysis results and metrics
│   └── processed_data/          # Processed datasets
│
├── scripts/                      # Standalone scripts
│   ├── run_eda.py               # Run exploratory data analysis
│   ├── train_models.py          # Train all models
│   └── generate_report.py       # Generate summary report
│
├── tests/                        # Unit tests
│   └── test_preprocessing.py
│
├── .gitignore                    # Git ignore file
├── requirements.txt              # Python dependencies
├── environment.yml               # Conda environment file
├── config.py                     # Configuration settings
└── README.md                     # This file
```

## Setup Instructions

### 1. Create Virtual Environment

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# OR using conda
conda env create -f environment.yml
conda activate ortho-cost-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download MEPS Data

Data files should be placed in the `data/` directory:
- Download from: https://meps.ahrq.gov/mepsweb/data_stats/download_data_files.jsp
- Required files: HC-248B (Dental Visits) and HC-251 (Full Year Consolidated)

## Methodology

### Data Processing Pipeline
1. **Data Loading**: Load MEPS dental visits and consolidated person-level data
2. **Filtering**: Filter for orthodontic visits (ORTHDONX=1)
3. **Merging**: Merge dental and person-level data on DUPERSID
4. **Feature Selection**: Select ~25-35 predictors based on hypothesized relationships
5. **Preprocessing**: Handle missing data, encode categoricals, engineer features

### Modeling Approach
- **Baseline Models**: Linear Regression with OLS
- **Ensemble Methods**: Random Forest, XGBoost
- **Evaluation Metrics**: RMSE, MAE, R², business metrics (±$500, ±20% accuracy)
- **Validation**: 5-fold cross-validation, held-out test set

### Key Variables

**Outcome Variable:**
- `DVXP23X`: Total orthodontic treatment expenditure

**Predictor Categories:**
- Demographics: Age, gender, race/ethnicity
- Insurance: Private, Medicaid, Medicare, uninsured
- Socioeconomic: Income, poverty level, education
- Geographic: Region, MSA status
- Health Status: Self-rated health, chronic conditions

## Running the Analysis

### Exploratory Data Analysis
```bash
python scripts/run_eda.py
```

### Model Training
```bash
python scripts/train_models.py
```

### Generate Report
```bash
python scripts/generate_report.py
```

## Results

Results will be documented here after analysis completion:
- Model performance metrics
- Feature importance rankings
- Key cost drivers identified
- Business insights for payers

## Project Timeline

**Month 1 (January 2026)**: Data infrastructure and EDA  
**Month 2 (February 2026)**: Feature engineering and baseline models  
**Month 3 (March 2026)**: Model optimization and validation  
**Month 4 (April 2026)**: Dashboard development and reporting  

## Deliverables

1. ✅ Technical report documenting methodology and findings
2. ✅ GitHub repository with reproducible code
3. 🔄 Streamlit dashboard for real-time cost predictions
4. 🔄 Presentation slides for capstone defense

## References

- Okunseri, C., et al. (2021). Examination of orthodontic expenditures and trends in the United States from 1996 to 2016. *BMC Oral Health, 21*(1), 269.
- Grand View Research. (2024). U.S. healthcare payer analytics market size, share & trends analysis report 2024-2030.
- AHRQ MEPS Documentation: https://meps.ahrq.gov/mepsweb/

## Contact

**Kevin Chen**  
MS Health Informatics Program  
[Your email]

## License

This project is for academic purposes as part of the INFO-B 691 Capstone Project.
