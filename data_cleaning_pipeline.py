# -*- coding: utf-8 -*-
"""Data Cleaning Pipeline
"""

import os
import pandas as pd
import numpy as np


def load_data(path: str) -> pd.DataFrame:
    """Load CSV, Excel, or JSON into a DataFrame."""
    if path.endswith(".csv"):
        return pd.read_csv(path)
    elif path.endswith(".xlsx"):
        return pd.read_excel(path)
    elif path.endswith(".json"):
        return pd.read_json(path)
    else:
        raise ValueError(f"Unsupported file format: {path}")


def profile_data(df: pd.DataFrame) -> None:
    """Print a quick profile of the dataframe (stdout)."""
    print("Shape: ", df.shape)
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isnull().sum())
    print("\nSummary:\n", df.describe(include="all"))


def handling_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values: mode for categoricals, median for numerics."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            # Covers object, StringDtype (Arrow-backed), datetime, etc.
            if df[col].mode().empty:
                df[col] = df[col].fillna("Unknown")
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
    return df


def drop_empty_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns that are entirely NaN."""
    return df.dropna(axis=1, how="all")


def remove_dublicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    return df.drop_duplicates().reset_index(drop=True)


def standardize_column_name(df: pd.DataFrame) -> pd.DataFrame:
    """Lowercase, strip and replace spaces with underscores in column names."""
    df = df.copy()
    df.columns = (
        df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)
    )
    return df


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Attempt smart type coercion:
    - Columns that *look* like dates (contain 'date'/'time' in name or can be
      parsed as dates without making numeric columns disappear) → datetime.
    - Remaining object columns → try numeric coercion.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].dtype != object:
            # Already typed — leave alone
            continue

        col_lower = col.strip().lower()

        # ── Try datetime only for columns whose name suggests a date/time
        if any(kw in col_lower for kw in ("date", "time", "dt", "year", "month", "day")):
            try:
                converted = pd.to_datetime(df[col], errors="coerce")
                # Accept only if the majority of non-null values parsed successfully
                if converted.notna().mean() >= 0.5:
                    df[col] = converted
                    continue
            except Exception:
                pass

        # ── Try numeric coercion for remaining object columns
        try:
            converted = pd.to_numeric(df[col], errors="coerce")
            # Accept only if the majority of non-null values converted
            if converted.notna().mean() >= 0.5:
                df[col] = converted
        except Exception:
            pass  # leave as object

    return df


def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with outlier values (IQR method) from numeric columns."""
    df = df.copy()
    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue  # skip constant columns — would remove everything
        df = df[(df[col] >= q1 - 1.5 * iqr) & (df[col] <= q3 + 1.5 * iqr)]
    return df.reset_index(drop=True)


def save_data(df: pd.DataFrame, output: str) -> None:
    """Save cleaned DataFrame to a CSV file."""
    if df is None:
        raise ValueError("DataFrame is None. Check pipeline steps.")
    df.to_csv(output, index=False)


def data_transformation(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode all remaining categorical columns."""
    df = pd.get_dummies(df, drop_first=True)
    return df


def full_pipeline(file_path: str) -> pd.DataFrame:
    """
    Run the complete data-cleaning pipeline on *file_path* and return the
    cleaned DataFrame.  Also saves a copy alongside the original file.
    """
    df = load_data(file_path)
    profile_data(df)

    df = drop_empty_columns(df)
    df = handling_missing(df)
    df = fix_types(df)
    df = remove_dublicates(df)
    df = remove_outliers(df)
    df = standardize_column_name(df)

    profile_data(df)

    # Save next to the original file (not in a random CWD)
    dir_name  = os.path.dirname(os.path.abspath(file_path))
    base_name = os.path.basename(file_path)
    stem, _   = os.path.splitext(base_name)
    output_path = os.path.join(dir_name, f"Clean_{stem}.csv")
    save_data(df, output_path)

    return df


# ---------------------------------------------------------------------------
# Guard module-level execution so importing this module is always safe.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python data_cleaning_pipeline.py <file_path>")
        sys.exit(1)
    result = full_pipeline(sys.argv[1])
    print(f"\nDone! Cleaned dataset has {result.shape[0]:,} rows × {result.shape[1]} columns.")
