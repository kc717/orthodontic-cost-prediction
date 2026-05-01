# Analysis Notebooks

This directory contains Jupyter notebooks for the orthodontic cost prediction analysis.

## Notebook Sequence

1. **01_exploratory_data_analysis.ipynb**
   - Initial data exploration
   - Summary statistics
   - Visualizations of key variables
   - Missing data analysis

2. **02_data_preprocessing.ipynb**
   - Handling missing values
   - Data cleaning
   - Variable transformations
   - Dealing with outliers

3. **03_feature_engineering.ipynb**
   - Creating derived variables
   - Age group categorization
   - Insurance hierarchy classification
   - Interaction terms

4. **04_baseline_models.ipynb**
   - Linear regression
   - Initial random forest
   - Initial XGBoost
   - Model comparison

5. **05_advanced_models.ipynb**
   - Hyperparameter tuning
   - Cross-validation
   - SHAP analysis
   - Final model selection

## Usage

To start the notebooks:

```bash
jupyter notebook
```

Or for JupyterLab:

```bash
jupyter lab
```

## Notes

- Make sure to run notebooks in order as later notebooks depend on earlier ones
- Processed data from notebooks is saved to `outputs/processed_data/`
- Figures are saved to `outputs/figures/`
- Models are saved to `outputs/models/`
