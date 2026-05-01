"""
Data loading utilities for MEPS orthodontic cost analysis
"""

import pandas as pd
from pathlib import Path
from typing import List, Optional
import warnings

from config import (
    DENTAL_FILE, PERSON_FILE, ORTHO_FILTER_VAR, ORTHO_FILTER_VALUE,
    MERGE_KEY, PREDICTOR_VARS, OUTCOME_VAR, PAYMENT_SOURCES, WEIGHT_VAR
)


def load_dental_data(filepath: Optional[Path] = None, nrows: Optional[int] = None) -> pd.DataFrame:
    """
    Load MEPS dental visits data (h248b)
    
    Parameters
    ----------
    filepath : Path, optional
        Path to dental data file. If None, uses config.DENTAL_FILE
    nrows : int, optional
        Number of rows to load (for testing)
        
    Returns
    -------
    pd.DataFrame
        Dental visits data
    """
    filepath = filepath or DENTAL_FILE
    
    print(f"Loading dental data from: {filepath}")
    df = pd.read_excel(filepath, nrows=nrows, engine='openpyxl')
    print(f"  Loaded {len(df):,} records with {df.shape[1]} variables")
    
    return df


def load_person_data(
    filepath: Optional[Path] = None, 
    columns: Optional[List[str]] = None,
    nrows: Optional[int] = None
) -> pd.DataFrame:
    """
    Load MEPS person-level consolidated data (h251)
    
    Parameters
    ----------
    filepath : Path, optional
        Path to person data file. If None, uses config.PERSON_FILE
    columns : list of str, optional
        Specific columns to load. If None, loads only predictor variables
    nrows : int, optional
        Number of rows to load (for testing)
        
    Returns
    -------
    pd.DataFrame
        Person-level data
    """
    filepath = filepath or PERSON_FILE
    
    # Default to loading only necessary columns to improve performance
    if columns is None:
        # Include merge key, weight, and predictor variables
        columns_to_load = [MERGE_KEY, WEIGHT_VAR] + [v for v in PREDICTOR_VARS if v]
        # Remove duplicates
        columns_to_load = list(set(columns_to_load))
    else:
        columns_to_load = columns
    
    print(f"Loading person data from: {filepath}")
    print(f"  Loading {len(columns_to_load)} columns")
    
    try:
        df = pd.read_excel(filepath, usecols=columns_to_load, nrows=nrows, engine='openpyxl')
        print(f"  Loaded {len(df):,} records")
    except ValueError as e:
        # Some columns might not exist, try loading all and then selecting
        warnings.warn(f"Could not load specific columns: {e}. Loading all columns...")
        df = pd.read_excel(filepath, nrows=nrows, engine='openpyxl')
        # Select only columns that exist
        available_cols = [c for c in columns_to_load if c in df.columns]
        df = df[available_cols]
        print(f"  Loaded {len(df):,} records with {len(available_cols)} available columns")
    
    return df


def filter_orthodontic_visits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter dental data for orthodontic visits only
    
    Parameters
    ----------
    df : pd.DataFrame
        Dental visits data
        
    Returns
    -------
    pd.DataFrame
        Filtered data with orthodontic visits only
    """
    print(f"\nFiltering for orthodontic visits ({ORTHO_FILTER_VAR}={ORTHO_FILTER_VALUE})")
    print(f"  Total dental visits: {len(df):,}")
    
    df_ortho = df[df[ORTHO_FILTER_VAR] == ORTHO_FILTER_VALUE].copy()
    
    print(f"  Orthodontic visits: {len(df_ortho):,}")
    print(f"  Percentage: {len(df_ortho)/len(df)*100:.1f}%")
    print(f"  Unique persons: {df_ortho[MERGE_KEY].nunique():,}")
    
    return df_ortho


def merge_dental_person_data(
    df_dental: pd.DataFrame, 
    df_person: pd.DataFrame,
    how: str = 'inner'
) -> pd.DataFrame:
    """
    Merge dental and person-level data
    
    Parameters
    ----------
    df_dental : pd.DataFrame
        Dental visits data
    df_person : pd.DataFrame
        Person-level consolidated data
    how : str, default 'inner'
        Type of merge (inner, left, right, outer)
        
    Returns
    -------
    pd.DataFrame
        Merged dataset
    """
    print(f"\nMerging dental and person data on '{MERGE_KEY}'")
    print(f"  Dental records: {len(df_dental):,}")
    print(f"  Person records: {len(df_person):,}")
    
    df_merged = df_dental.merge(
        df_person, 
        on=MERGE_KEY, 
        how=how, 
        suffixes=('_dental', '_person')
    )
    
    print(f"  Merged records: {len(df_merged):,}")
    print(f"  Total variables: {df_merged.shape[1]}")
    print(f"  Match rate: {len(df_merged)/len(df_dental)*100:.1f}%")
    
    return df_merged


def load_and_prepare_data(
    use_sample: bool = False,
    sample_size: Optional[int] = 1000
) -> pd.DataFrame:
    """
    Complete data loading pipeline: load, filter, and merge
    
    Parameters
    ----------
    use_sample : bool, default False
        Whether to load a sample of data for testing
    sample_size : int, default 1000
        Size of sample if use_sample=True
        
    Returns
    -------
    pd.DataFrame
        Analysis-ready merged dataset
    """
    print("="*80)
    print("LOADING AND PREPARING MEPS ORTHODONTIC DATA")
    print("="*80)
    
    # Load data
    nrows = sample_size if use_sample else None
    df_dental = load_dental_data(nrows=nrows)
    df_person = load_person_data(nrows=nrows)
    
    # Filter for orthodontic visits
    df_ortho = filter_orthodontic_visits(df_dental)
    
    # Merge datasets
    df_merged = merge_dental_person_data(df_ortho, df_person)
    
    print("\n" + "="*80)
    print("DATA LOADING COMPLETE")
    print("="*80)
    
    return df_merged


if __name__ == "__main__":
    # Test the data loading functions
    print("Testing data loading functions...\n")
    
    # Load sample data
    df = load_and_prepare_data(use_sample=True, sample_size=100)
    
    print(f"\nFinal dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns[:10])}...")
