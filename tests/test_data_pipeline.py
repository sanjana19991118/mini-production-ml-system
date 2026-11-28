import pandas as pd
import pytest

from src.data_pipeline import (
    audit_data_quality,
    build_features,
    load_raw_sales,
    temporal_split,
)


def _sales_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=20).repeat(2),
            "store": [1, 2] * 20,
            "item": [3, 4] * 20,
            "sales": [10, 12] * 20,
        }
    )


def test_load_raw_sales_parses_dates_and_numeric_columns(tmp_path):
    source = tmp_path / "train.csv"
    _sales_frame().to_csv(source, index=False)

    frame = load_raw_sales(source)

    assert pd.api.types.is_datetime64_any_dtype(frame["date"])
    assert pd.api.types.is_numeric_dtype(frame["sales"])
    assert len(frame) == 40


def test_audit_and_feature_generation():
    frame = _sales_frame()

    audit = audit_data_quality(frame)
    features = build_features(frame)

    assert audit["row_count"] == 40
    assert audit["duplicate_rows"] == 0
    assert features.shape[0] == len(frame)
    assert "sales" not in features.columns
    assert {"store", "item", "year", "day_of_week"} <= set(features.columns)
    assert features.notna().all().all()


def test_temporal_split_keeps_dates_in_order_and_disjoint():
    frame = _sales_frame()

    train, validation, test = temporal_split(frame)

    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()
    assert len(train) + len(validation) + len(test) == len(frame)


def test_temporal_split_rejects_invalid_ratios():
    with pytest.raises(ValueError, match="sum to less than 1"):
        temporal_split(_sales_frame(), train_ratio=0.8, validation_ratio=0.2)
