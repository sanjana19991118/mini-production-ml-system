import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import build_features, load_raw_sales, temporal_split
from src.serving.predict_batch import (
    OUTPUT_COLUMNS,
    _seasonal_naive_values,
    generate_batch_predictions,
    main as predict_batch_main,
)


def _sales_history(
    *,
    stores: int = 1,
    items: int = 1,
    periods: int = 21,
    start: str = "2024-01-01",
) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods)
    series = pd.MultiIndex.from_product(
        [range(1, stores + 1), range(1, items + 1)],
        names=["store", "item"],
    ).to_frame(index=False)
    return (
        series.assign(_join_key=1)
        .merge(pd.DataFrame({"date": dates, "_join_key": 1}), on="_join_key")
        .drop(columns="_join_key")
        .assign(sales=lambda frame: 10 + frame["store"] + frame["item"])
        .sort_values(["date", "store", "item"])
        .reset_index(drop=True)
    )


def test_temporal_split_has_non_overlapping_ordered_date_ranges():
    frame = _sales_history(stores=2, items=2, periods=40)

    train, validation, test = temporal_split(frame)
    train_dates = set(train["date"].unique())
    validation_dates = set(validation["date"].unique())
    test_dates = set(test["date"].unique())

    assert train_dates.isdisjoint(validation_dates)
    assert train_dates.isdisjoint(test_dates)
    assert validation_dates.isdisjoint(test_dates)
    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test["date"].min()
    assert len(train) + len(validation) + len(test) == len(frame)


def test_t_minus_14_features_are_invariant_to_future_sales_mutation():
    history = _sales_history(periods=60)
    cutoff_date = history["date"].max() - pd.Timedelta(days=14)
    mutated = history.copy()
    mutated.loc[mutated["date"] > cutoff_date, "sales"] = 100_000

    original_features = build_features(history.loc[history["date"] <= cutoff_date])
    mutated_features = build_features(mutated.loc[mutated["date"] <= cutoff_date])

    pd.testing.assert_frame_equal(original_features, mutated_features)


def test_batch_forecast_has_7000_rows_for_500_series_and_14_days(tmp_path):
    history = _sales_history(stores=10, items=50, periods=7)

    predictions, fallback_counts = generate_batch_predictions(
        history,
        artifacts_dir=tmp_path / "missing-artifacts",
        horizon=14,
    )

    assert len(history[["store", "item"]].drop_duplicates()) == 500
    assert len(predictions) == 500 * 14
    assert predictions.columns.tolist() == OUTPUT_COLUMNS
    assert predictions.groupby(["store", "item"], observed=True).size().eq(14).all()
    assert predictions["method"].notna().all()
    assert (predictions[["pred", "p10", "p90"]] >= 0).all().all()
    assert fallback_counts == {"model": 0, "seasonal_naive": 500 * 14, "historical_mean": 0}


def test_empty_history_fails_and_unseen_series_uses_global_historical_mean():
    with pytest.raises(ValueError, match="empty"):
        generate_batch_predictions(pd.DataFrame())

    history = _sales_history(periods=2)
    future = pd.DataFrame(
        {
            "store": [999],
            "item": [888],
            "date": [history["date"].max() + pd.Timedelta(days=1)],
        }
    )
    seasonal, historical = _seasonal_naive_values(history, future)

    assert np.isnan(seasonal[0])
    assert historical[0] == pytest.approx(history["sales"].mean())


def test_nan_sales_is_rejected_by_loader_and_batch_inference(tmp_path):
    frame = _sales_history(periods=2)
    frame.loc[0, "sales"] = np.nan
    source = tmp_path / "nan_sales.csv"
    frame.to_csv(source, index=False)

    with pytest.raises(ValueError, match="sales"):
        load_raw_sales(source)
    with pytest.raises(ValueError, match="sales"):
        generate_batch_predictions(frame)


def test_missing_weekly_history_uses_historical_mean_fallback(tmp_path):
    history = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-09"]),
            "store": [1, 1],
            "item": [1, 1],
            "sales": [10.0, 30.0],
        }
    )
    predictions, counts = generate_batch_predictions(
        history,
        artifacts_dir=tmp_path / "missing-artifacts",
        horizon=1,
    )

    assert predictions.loc[0, "method"] == "historical_mean"
    assert predictions.loc[0, "pred"] == pytest.approx(20)
    assert counts == {"model": 0, "seasonal_naive": 0, "historical_mean": 1}


def test_extreme_sales_outlier_keeps_fallback_predictions_finite_and_non_negative(
    tmp_path,
):
    history = _sales_history(periods=7)
    history.loc[history["date"] == history["date"].max(), "sales"] = 100_000

    predictions, counts = generate_batch_predictions(
        history,
        artifacts_dir=tmp_path / "missing-artifacts",
        horizon=14,
    )

    assert np.isfinite(predictions[["pred", "p10", "p90"]].to_numpy()).all()
    assert (predictions[["pred", "p10", "p90"]] >= 0).all().all()
    assert predictions.loc[6, "pred"] == 100_000
    assert counts == {"model": 0, "seasonal_naive": 14, "historical_mean": 0}


@pytest.mark.parametrize(
    ("filename", "contents"),
    [
        ("malformed.csv", 'date,store,item,sales\n"2024-01-01,1,1,10\n'),
        ("missing_columns.csv", "date,store,sales\n2024-01-01,1,10\n"),
        ("empty.csv", ""),
        (
            "nan_sales.csv",
            "date,store,item,sales\n2024-01-01,1,1,\n",
        ),
    ],
)
def test_malformed_or_invalid_csv_exits_nonzero(tmp_path, filename, contents, caplog):
    source = tmp_path / filename
    source.write_text(contents, encoding="utf-8")
    output = tmp_path / "predictions.csv"

    exit_code = predict_batch_main(
        [
            "--input",
            str(source),
            "--output",
            str(output),
            "--artifacts-dir",
            str(tmp_path / "artifacts"),
        ]
    )

    assert exit_code != 0
    assert "Batch inference failed" in caplog.text
    assert not output.exists()