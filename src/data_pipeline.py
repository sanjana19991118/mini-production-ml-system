from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {"date", "store", "item", "sales"}


def resolve_dataset_path(
    csv_path: str | Path | None = None,
    filename: str = "train.csv",
) -> Path:
    """Resolve a local CSV path or download the Kaggle competition files."""
    if csv_path is not None:
        path = Path(csv_path).expanduser()
    else:
        import kagglehub

        dataset_dir = Path(
            kagglehub.competition_download("demand-forecasting-kernels-only")
        )
        path = dataset_dir / filename

    if not path.is_file():
        raise FileNotFoundError(f"Dataset CSV was not found: {path}")
    return path


def load_raw_sales(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load and validate the competition's date/store/item/sales CSV."""
    path = resolve_dataset_path(csv_path)
    frame = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("Dataset contains missing or invalid dates.")

    for column in ("store", "item", "sales"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError(f"Dataset contains missing or non-numeric {column} values.")

    return frame


def audit_data_quality(frame: pd.DataFrame) -> dict[str, Any]:
    """Return basic, non-mutating data-quality counts for a sales frame."""
    audit: dict[str, Any] = {
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "missing_values": frame.isna().sum().astype(int).to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
    }

    if "date" in frame.columns:
        parsed_dates = pd.to_datetime(frame["date"], errors="coerce")
        audit["invalid_dates"] = int(parsed_dates.isna().sum())
        audit["unique_dates"] = int(parsed_dates.nunique())

    for column in ("store", "item"):
        if column in frame.columns:
            audit[f"unique_{column}s"] = int(frame[column].nunique(dropna=True))

    if "sales" in frame.columns:
        sales = pd.to_numeric(frame["sales"], errors="coerce")
        audit["invalid_sales"] = int(sales.isna().sum())
        audit["negative_sales"] = int(sales.lt(0).sum())

    return audit


def temporal_split(
    frame: pd.DataFrame,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows chronologically, keeping every date in only one partition."""
    if "date" not in frame.columns:
        raise ValueError("Cannot create a temporal split without a 'date' column.")
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1:
        raise ValueError("Train and validation ratios must be between 0 and 1.")
    if train_ratio + validation_ratio >= 1:
        raise ValueError("Train and validation ratios must sum to less than 1.")

    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Cannot create a temporal split with missing or invalid dates.")

    unique_dates = pd.Index(dates.unique()).sort_values()
    date_count = len(unique_dates)
    train_end = int(date_count * train_ratio)
    validation_end = train_end + int(date_count * validation_ratio)
    if train_end < 1 or validation_end <= train_end or validation_end >= date_count:
        raise ValueError(
            "Not enough distinct dates for non-empty train, validation, and test splits."
        )

    train_dates = unique_dates[:train_end]
    validation_dates = unique_dates[train_end:validation_end]
    test_dates = unique_dates[validation_end:]
    return (
        frame.loc[dates.isin(train_dates)].copy(),
        frame.loc[dates.isin(validation_dates)].copy(),
        frame.loc[dates.isin(test_dates)].copy(),
    )


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe calendar and identifier features for each sales row.

    The returned frame contains predictors only; use the corresponding ``sales``
    column from the input frame as the training target.
    """
    required = {"date", "store", "item"}
    missing_columns = required.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Cannot build features; missing columns: {missing}")

    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Cannot build features with missing or invalid dates.")

    day_of_year = dates.dt.day_of_year
    day_of_week = dates.dt.day_of_week
    week_of_year = dates.dt.isocalendar().week.astype("int64")

    features = pd.DataFrame(index=frame.index)
    features["store"] = frame["store"]
    features["item"] = frame["item"]
    features["year"] = dates.dt.year
    features["month"] = dates.dt.month
    features["day"] = dates.dt.day
    features["day_of_week"] = day_of_week
    features["day_of_year"] = day_of_year
    features["week_of_year"] = week_of_year
    features["is_weekend"] = day_of_week.isin((5, 6)).astype("int8")
    annual_phase = 2 * np.pi * day_of_year / 365.25
    features["day_of_year_sin"] = np.sin(annual_phase)
    features["day_of_year_cos"] = np.cos(annual_phase)
    return features
