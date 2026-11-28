import numpy as np
import pandas as pd
import pytest

from src.serving.benchmark import (
    benchmark_sizes,
    calculate_sales_drift,
    population_stability_index,
)


class SumModel:
    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return features["store"].to_numpy(dtype=float)


def test_population_stability_index_detects_scaled_distribution_shift():
    reference = pd.Series(np.tile(np.arange(1, 21), 100))
    comparison = reference * 1.5

    actual_psi = population_stability_index(reference, reference)
    shifted_psi = population_stability_index(reference, comparison)

    assert actual_psi == pytest.approx(0)
    assert shifted_psi > 0.25


def test_calculate_sales_drift_uses_training_cutoff_and_q4_test_window():
    dates = pd.date_range("2017-09-20", "2017-12-31")
    frame = pd.DataFrame(
        {
            "date": dates,
            "sales": np.tile(np.arange(1, 13), len(dates) // 12 + 1)[: len(dates)],
        }
    )

    result = calculate_sales_drift(frame, "2017-09-30")

    assert result["comparison_rows"].eq(92).all()
    assert result.loc[1, "psi"] > 0.25
    assert result.loc[1, "alert"] == "ALERT"


def test_benchmark_sizes_reports_median_stage_timings():
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=30),
            "store": np.arange(30) % 3 + 1,
            "item": np.arange(30) % 5 + 1,
            "sales": np.arange(30) + 10,
        }
    )
    feature_columns = [
        "store",
        "item",
        "year",
        "month",
        "day",
        "day_of_week",
        "day_of_year",
        "week_of_year",
        "is_weekend",
        "day_of_year_sin",
        "day_of_year_cos",
    ]
    models = {"point": SumModel(), "q10": SumModel(), "q90": SumModel()}

    results = benchmark_sizes(frame, feature_columns, models, sizes=[10, 20], runs=2)

    assert results["rows"].tolist() == [10, 20]
    assert (results["feature_time_median_s"] > 0).all()
    assert (results["scoring_time_median_s"] > 0).all()
    assert (results["records_per_sec"] > 0).all()
