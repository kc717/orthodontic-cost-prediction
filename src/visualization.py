"""
Visualization functions for orthodontic cost analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict

from config import (
    OUTCOME_VAR, PAYMENT_SOURCES, FIGURES_DIR,
    FIGURE_DPI, SEABORN_STYLE, COLOR_PALETTE
)


# Set default style
plt.style.use(SEABORN_STYLE)
sns.set_palette(COLOR_PALETTE)


def save_figure(fig, filename: str, output_dir: Optional[Path] = None):
    """
    Save figure to outputs/figures directory
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save
    filename : str
        Filename (without path)
    output_dir : Path, optional
        Output directory. Defaults to FIGURES_DIR from config
    """
    output_dir = output_dir or FIGURES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = output_dir / filename
    fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"  [OK] Saved: {filepath}")


def plot_expenditure_distribution(df: pd.DataFrame, save: bool = True):
    """
    Plot distribution of orthodontic expenditures
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with DVXP23X column
    save : bool, default True
        Whether to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # All data
    axes[0].hist(df[OUTCOME_VAR], bins=50, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Total Expenditure ($)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Total Orthodontic Expenditures (All Visits)')
    axes[0].axvline(df[OUTCOME_VAR].mean(), color='red', linestyle='--', 
                    linewidth=2, label=f'Mean: ${df[OUTCOME_VAR].mean():.2f}')
    axes[0].axvline(df[OUTCOME_VAR].median(), color='green', linestyle='--', 
                    linewidth=2, label=f'Median: ${df[OUTCOME_VAR].median():.2f}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Positive values only
    df_positive = df[df[OUTCOME_VAR] > 0]
    axes[1].hist(df_positive[OUTCOME_VAR], bins=50, edgecolor='black', alpha=0.7, color='orange')
    axes[1].set_xlabel('Total Expenditure ($)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Orthodontic Expenditures (Positive Values Only)')
    axes[1].axvline(df_positive[OUTCOME_VAR].mean(), color='red', linestyle='--', 
                    linewidth=2, label=f'Mean: ${df_positive[OUTCOME_VAR].mean():.2f}')
    axes[1].axvline(df_positive[OUTCOME_VAR].median(), color='green', linestyle='--', 
                    linewidth=2, label=f'Median: ${df_positive[OUTCOME_VAR].median():.2f}')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        save_figure(fig, '01_expenditure_distribution.png')
    
    return fig


def plot_payment_sources(df: pd.DataFrame, save: bool = True):
    """
    Plot breakdown of payment sources
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with payment source columns
    save : bool, default True
        Whether to save the figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Calculate totals
    payment_totals = {source: df[var].sum() for source, var in PAYMENT_SOURCES.items()}
    payment_means = {source: df[var].mean() for source, var in PAYMENT_SOURCES.items()}
    
    # Filter non-zero payments for pie chart
    nonzero_payments = {k: v for k, v in payment_totals.items() if v > 0}
    
    # Pie chart
    axes[0].pie(nonzero_payments.values(), labels=nonzero_payments.keys(), 
                autopct='%1.1f%%', startangle=90)
    axes[0].set_title('Distribution of Total Payments by Source')
    
    # Bar chart
    axes[1].barh(list(payment_means.keys()), list(payment_means.values()), color='steelblue')
    axes[1].set_xlabel('Mean Payment ($)')
    axes[1].set_title('Average Payment by Source')
    axes[1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save:
        save_figure(fig, '02_payment_sources.png')
    
    return fig


def plot_expenditure_by_category(
    df: pd.DataFrame, 
    category_var: str,
    category_name: str,
    filename: str,
    save: bool = True
):
    """
    Plot expenditures by a categorical variable
    
    Parameters
    ----------
    df : pd.DataFrame
        Data
    category_var : str
        Column name for category
    category_name : str
        Display name for category
    filename : str
        Output filename
    save : bool, default True
        Whether to save the figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    df.boxplot(column=OUTCOME_VAR, by=category_var, ax=ax, patch_artist=True)
    ax.set_xlabel(category_name)
    ax.set_ylabel('Total Expenditure ($)')
    ax.set_title(f'Orthodontic Expenditures by {category_name}')
    plt.suptitle('')  # Remove default title
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save:
        save_figure(fig, filename)
    
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame, 
    variables: List[str],
    save: bool = True
):
    """
    Plot correlation heatmap for numeric variables
    
    Parameters
    ----------
    df : pd.DataFrame
        Data
    variables : list of str
        Variables to include in correlation
    save : bool, default True
        Whether to save the figure
    """
    # Select only numeric variables that exist
    available_vars = [v for v in variables if v in df.columns and pd.api.types.is_numeric_dtype(df[v])]
    
    if len(available_vars) < 2:
        print("Not enough numeric variables for correlation plot")
        return None
    
    # Calculate correlation
    corr = df[available_vars].corr()
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Correlation Matrix of Key Variables')
    
    plt.tight_layout()
    
    if save:
        save_figure(fig, '06_correlation_heatmap.png')
    
    return fig


def plot_model_performance(
    results: Dict[str, Dict[str, float]],
    save: bool = True
):
    """
    Plot model performance comparison
    
    Parameters
    ----------
    results : dict
        Dictionary with model names as keys and metric dictionaries as values
        Example: {'Linear Regression': {'RMSE': 1234, 'MAE': 890, 'R2': 0.65}}
    save : bool, default True
        Whether to save the figure
    """
    models = list(results.keys())
    metrics = list(results[models[0]].keys())
    
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
    
    for idx, metric in enumerate(metrics):
        values = [results[model][metric] for model in models]
        axes[idx].bar(models, values, color='steelblue')
        axes[idx].set_title(metric)
        axes[idx].set_ylabel(metric)
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save:
        save_figure(fig, '07_model_performance.png')
    
    return fig


if __name__ == "__main__":
    print("Visualization module loaded successfully")
