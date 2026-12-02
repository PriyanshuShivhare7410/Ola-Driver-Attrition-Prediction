"""Data loading, validation, cleaning and driver-level feature engineering.

The label is 1 when a driver has a recorded LastWorkingDate and 0 otherwise.
LastWorkingDate is deliberately excluded from model features to prevent direct
label leakage.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = [
    "MMM-YY", "Driver_ID", "Age", "Gender", "City", "Education_Level",
    "Income", "Dateofjoining", "LastWorkingDate", "Joining Designation",
    "Grade", "Total Business Value", "Quarterly Rating",
]
DATE_COLUMNS = ["MMM-YY", "Dateofjoining", "LastWorkingDate"]


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load the source CSV and normalize its date columns."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Place ola_driver_scaler.csv in data/raw/."
        )
    df = pd.read_csv(csv_path)
    missing_columns = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    # Unnamed: 0 is an index/export artifact, not a predictive feature.
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed:")], errors="ignore")
    for col in DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], format="mixed", dayfirst=True, errors="coerce")

    if df["Driver_ID"].isna().any():
        raise ValueError("Driver_ID contains missing values; cannot build driver-level records.")
    return df


def _first_non_null(series: pd.Series) -> Any:
    values = series.dropna()
    return values.iloc[0] if not values.empty else np.nan


def _last_non_null(series: pd.Series) -> Any:
    values = series.dropna()
    return values.iloc[-1] if not values.empty else np.nan


def _safe_mode(series: pd.Series) -> Any:
    values = series.dropna()
    if values.empty:
        return np.nan
    modes = values.mode()
    return modes.iloc[0] if not modes.empty else values.iloc[0]


def build_driver_level_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly panel rows to one row per driver.

    Retains the fields required by the Scaler case: demographic, joining,
    performance, income, business value, quarterly-rating movement, tenure,
    and driver attrition target.
    """
    required = set(EXPECTED_COLUMNS)
    missing_columns = required - set(raw_df.columns)
    # The exported row index is optional after load_raw_data has removed it.
    if missing_columns:
        raise ValueError(f"Input dataframe is missing columns: {sorted(missing_columns)}")

    rows: list[dict[str, Any]] = []
    for driver_id, group in raw_df.sort_values("MMM-YY").groupby("Driver_ID", sort=True):
        g = group.sort_values("MMM-YY").copy()
        first = g.iloc[0]
        last = g.iloc[-1]

        income_first = _first_non_null(g["Income"])
        income_last = _last_non_null(g["Income"])
        rating_first = _first_non_null(g["Quarterly Rating"])
        rating_last = _last_non_null(g["Quarterly Rating"])
        grade_first = _first_non_null(g["Joining Designation"])
        grade_last = _last_non_null(g["Grade"])
        join_date = g["Dateofjoining"].min()
        last_observed_month = g["MMM-YY"].max()
        tenure_months = (
            (last_observed_month - join_date).days / 30.4375
            if pd.notna(last_observed_month) and pd.notna(join_date)
            else np.nan
        )

        rows.append({
            "Driver_ID": driver_id,
            "Age_Last": _last_non_null(g["Age"]),
            "Age_Mean": g["Age"].mean(),
            "Gender": _safe_mode(g["Gender"]),
            "City": _safe_mode(g["City"]),
            "Education_Level": _last_non_null(g["Education_Level"]),
            "Joining_Designation": grade_first,
            "Grade_Last": grade_last,
            "Grade_Change": (grade_last - grade_first)
                if pd.notna(grade_last) and pd.notna(grade_first) else np.nan,
            "Income_First": income_first,
            "Income_Last": income_last,
            "Income_Mean": g["Income"].mean(),
            "Income_Std": g["Income"].std(ddof=0),
            "Income_Increased": int(income_last > income_first)
                if pd.notna(income_last) and pd.notna(income_first) else np.nan,
            "Quarterly_Rating_First": rating_first,
            "Quarterly_Rating_Last": rating_last,
            "Quarterly_Rating_Mean": g["Quarterly Rating"].mean(),
            "Quarterly_Rating_Std": g["Quarterly Rating"].std(ddof=0),
            "Quarterly_Rating_Increased": int(rating_last > rating_first)
                if pd.notna(rating_last) and pd.notna(rating_first) else np.nan,
            "Total_Business_Value_Last": _last_non_null(g["Total Business Value"]),
            "Total_Business_Value_Mean": g["Total Business Value"].mean(),
            "Total_Business_Value_Sum": g["Total Business Value"].sum(),
            "Total_Business_Value_Std": g["Total Business Value"].std(ddof=0),
            "Months_Observed": int(len(g)),
            "Tenure_Months": tenure_months,
            # This is the sole target definition; never put LastWorkingDate in X.
            "Target": int(g["LastWorkingDate"].notna().any()),
        })

    driver_df = pd.DataFrame(rows)
    if driver_df["Driver_ID"].duplicated().any():
        raise AssertionError("Driver-level aggregation produced duplicate Driver_ID values.")
    if driver_df["Target"].isna().any():
        raise AssertionError("Target contains missing values after aggregation.")
    return driver_df


def build_data_quality_summary(raw_df: pd.DataFrame, driver_df: pd.DataFrame) -> dict[str, Any]:
    """Return source and derived-dataset quality indicators."""
    return {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "unique_drivers": int(raw_df["Driver_ID"].nunique()),
        "duplicate_raw_rows": int(raw_df.duplicated().sum()),
        "missing_age_raw": int(raw_df["Age"].isna().sum()),
        "missing_gender_raw": int(raw_df["Gender"].isna().sum()),
        "missing_last_working_date_raw": int(raw_df["LastWorkingDate"].isna().sum()),
        "driver_level_rows": int(len(driver_df)),
        "driver_level_unique_ids": int(driver_df["Driver_ID"].nunique()),
        "drivers_left": int(driver_df["Target"].sum()),
        "drivers_retained": int((driver_df["Target"] == 0).sum()),
        "attrition_rate_pct": float(driver_df["Target"].mean() * 100),
        "retention_rate_pct": float((1 - driver_df["Target"].mean()) * 100),
    }
