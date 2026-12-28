# utils/preprocessing.py
"""
Data cleaning and preprocessing utilities.
"""

import pandas as pd
import numpy as np


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply basic cleaning:
    - drop fully empty rows/columns
    - strip whitespace from text columns
    - drop duplicate rows
    - drop constant columns
    - drop common ID columns
    - fill missing values (median for numeric, mode for categorical)
    """
    df_clean = df.copy()

    # 1. Remove fully empty rows and columns
    df_clean = df_clean.dropna(how="all")
    df_clean = df_clean.dropna(axis=1, how="all")

    # 2. Strip whitespace from all text columns
    for col in df_clean.select_dtypes(include=["object"]).columns:
        df_clean[col] = df_clean[col].astype(str).str.strip()
        # Replace string "nan" that appears after astype(str)
        df_clean[col] = df_clean[col].replace("nan", np.nan)

    # 3. Drop duplicate rows
    df_clean = df_clean.drop_duplicates()

    # 4. Drop constant columns
    constant_cols = [col for col in df_clean.columns if df_clean[col].nunique(dropna=False) <= 1]
    df_clean = df_clean.drop(columns=constant_cols)

    # 5. Drop common ID columns
    id_like = ["employee number", "employeenumber", "employee_id", "id", "emp_id", "pid"]
    id_cols = [col for col in df_clean.columns if col.lower().strip() in id_like]
    df_clean = df_clean.drop(columns=id_cols, errors="ignore")

    # 6. Handle missing values
    # Numeric → median
    num_cols = df_clean.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns
    for col in num_cols:
        if df_clean[col].isnull().any():
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    # Categorical → mode
    cat_cols = df_clean.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        if df_clean[col].isnull().any():
            mode_val = df_clean[col].mode()
            if len(mode_val) > 0:
                df_clean[col] = df_clean[col].fillna(mode_val[0])

    return df_clean, constant_cols, id_cols