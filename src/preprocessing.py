"""
Data preprocessing and cleaning utilities
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple

from config import MEPS_MISSING_CODES, OUTCOME_VAR


def handle_meps_missing_codes(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Replace MEPS missing codes with NaN
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data
    columns : list of str, optional
        Columns to process. If None, processes all numeric columns
        
    Returns
    -------
    pd.DataFrame
        Data with missing codes replaced
    """
    df = df.copy()
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    missing_values = list(MEPS_MISSING_CODES.keys())
    
    for col in columns:
        if col in df.columns:
            df[col] = df[col].replace(missing_values, np.nan)
    
    return df


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate missing data summary
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data
        
    Returns
    -------
    pd.DataFrame
        Summary with missing counts and percentages
    """
    missing = pd.DataFrame({
        'Variable': df.columns,
        'Missing_Count': df.isnull().sum(),
        'Missing_Percentage': (df.isnull().sum() / len(df) * 100)
    })
    
    return missing[missing['Missing_Count'] > 0].sort_values('Missing_Percentage', ascending=False)


def remove_zero_expenditures(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate records with zero expenditures
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with outcome variable
        
    Returns
    -------
    tuple of pd.DataFrame
        (data with positive expenditures, data with zero expenditures)
    """
    df_positive = df[df[OUTCOME_VAR] > 0].copy()
    df_zero = df[df[OUTCOME_VAR] == 0].copy()
    
    print(f"Records with positive expenditures: {len(df_positive):,}")
    print(f"Records with zero expenditures: {len(df_zero):,}")
    
    return df_positive, df_zero


def create_age_groups(df: pd.DataFrame, age_var: str = 'AGE23X') -> pd.DataFrame:
    """
    Create age group categories
    
    Parameters
    ----------
    df : pd.DataFrame
        Data with age variable
    age_var : str, default 'AGE23X'
        Name of age variable
        
    Returns
    -------
    pd.DataFrame
        Data with age_group column added
    """
    df = df.copy()
    
    df['age_group'] = pd.cut(
        df[age_var],
        bins=[0, 12, 18, 25, 35, 50, 100],
        labels=['0-12', '13-18', '19-25', '26-35', '36-50', '50+'],
        include_lowest=True
    )
    
    return df


def encode_categorical_variables(
    df: pd.DataFrame,
    categorical_vars: List[str],
    method: str = 'onehot'
) -> pd.DataFrame:
    """
    Encode categorical variables
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data
    categorical_vars : list of str
        Categorical variables to encode
    method : str, default 'onehot'
        Encoding method ('onehot' or 'label')
        
    Returns
    -------
    pd.DataFrame
        Data with encoded variables
    """
    df = df.copy()
    
    for var in categorical_vars:
        if var not in df.columns:
            continue
            
        if method == 'onehot':
            dummies = pd.get_dummies(df[var], prefix=var, drop_first=True)
            df = pd.concat([df, dummies], axis=1)
        elif method == 'label':
            df[f'{var}_encoded'] = pd.Categorical(df[var]).codes
    
    return df


def prepare_features_target(
    df: pd.DataFrame,
    feature_vars: List[str],
    target_var: str = OUTCOME_VAR,
    drop_missing: bool = True
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare feature matrix and target vector
    
    Parameters
    ----------
    df : pd.DataFrame
        Input data
    feature_vars : list of str
        Feature variable names
    target_var : str
        Target variable name
    drop_missing : bool, default True
        Whether to drop rows with missing values
        
    Returns
    -------
    tuple of (pd.DataFrame, pd.Series)
        Feature matrix and target vector
    """
    # Select available features
    available_features = [v for v in feature_vars if v in df.columns]
    
    X = df[available_features].copy()
    y = df[target_var].copy()
    
    if drop_missing:
        # Drop rows with any missing values
        valid_idx = X.notna().all(axis=1) & y.notna()
        X = X[valid_idx]
        y = y[valid_idx]
        print(f"After dropping missing: {len(X):,} records")
    
    return X, y


if __name__ == "__main__":
    print("Preprocessing module loaded successfully")
