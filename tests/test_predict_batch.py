import numpy as np
import pandas as pd
import pytest

from src.serving import predict_batch


class ConstantModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value)


def _history(periods: int = 14) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=periods),
            "store": 1,
            "item": 2,
            "sales": np.arange(periods, dtype=float) + 10,
        }
    )


def test_generate_batch_predictions_uses_models_and_expected_schema(monkeypatch, tmp_path):
    monkeypatch.setattr(
        predict_batch,
        "_load_model_bundle",
        lambda _: (
            [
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
            ],
            {
                "point": ConstantModel(20),
                "q10": ConstantModel(15),
                "q90": ConstantModel(25),
            },
        ),
    )

    predictions, counts = predict_batch.generate_batch_predictions(
        _history(), artifacts_dir=tmp_path
    )

    assert predictions.columns.tolist() == predict_batch.OUTPUT_COLUMNS
    assert len(predictions) == 14
    assert predictions["date"].min() == pd.Timestamp("2024-01-15")
    assert predictions["date"].max() == pd.Timestamp("2024-01-28")
    assert predictions["method"].eq("model").all()
    assert (predictions["pred"] >= 0).all()
    assert counts == {"model": 14, "seasonal_naive": 0, "historical_mean": 0}


def test_generate_batch_predictions_uses_seasonal_and_historical_fallbacks(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        predict_batch,
        "_load_model_bundle",
        lambda _: (
            ["store"],
            {
                "point": ConstantModel(-1),
                "q10": ConstantModel(-1),
                "q90": ConstantModel(-1),
            },
        ),
    )

    predictions, counts = predict_batch.generate_batch_predictions(
        _history(), artifacts_dir=tmp_path
    )

    assert predictions["method"].eq("seasonal_naive").all()
    assert counts == {"model": 0, "seasonal_naive": 14, "historical_mean": 0}
    assert (predictions[["pred", "p10", "p90"]] >= 0).all().all()

    short_predictions, short_counts = predict_batch.generate_batch_predictions(
        _history(periods=1), artifacts_dir=tmp_path
    )
    assert short_counts == {"model": 0, "seasonal_naive": 2, "historical_mean": 12}
    assert short_predictions.loc[6, "method"] == "seasonal_naive"
    assert short_predictions.loc[13, "method"] == "seasonal_naive"
    assert short_predictions.loc[0, "method"] == "historical_mean"


def test_input_validation_rejects_empty_and_duplicate_rows():
    with pytest.raises(ValueError, match="empty"):
        predict_batch.generate_batch_predictions(pd.DataFrame())
    with pytest.raises(ValueError, match="duplicate"):
        predict_batch.generate_batch_predictions(pd.concat([_history(1)] * 2))


def test_atomic_writer_produces_expected_csv(tmp_path):
    output = tmp_path / "nested" / "preds.csv"
    expected, _ = predict_batch.generate_batch_predictions(
        _history(), artifacts_dir=tmp_path / "no-artifacts"
    )

    written_path = predict_batch.write_predictions_atomic(expected, output)
    loaded = pd.read_csv(written_path)

    assert written_path == output
    assert loaded.columns.tolist() == predict_batch.OUTPUT_COLUMNS
    assert len(loaded) == len(expected)
