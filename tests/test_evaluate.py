import json

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import build_features
from src.evaluate import TEST_END, TEST_START, evaluate


class ConstantModel:
    def __init__(self, value: float):
        self.value = value

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value)


def test_evaluate_uses_fixed_test_window_and_saves_report_files(tmp_path):
    history_dates = pd.date_range("2017-09-01", "2017-09-24")
    validation_dates = pd.date_range("2017-09-25", "2017-09-30")
    test_dates = pd.date_range(TEST_START, TEST_END)
    dates = history_dates.append(validation_dates).append(test_dates)
    frame = pd.DataFrame(
        {
            "date": dates,
            "store": 1,
            "item": 1,
            "sales": 10 + dates.day_of_week,
        }
    )

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir()
    feature_columns = build_features(frame.iloc[:1]).columns.tolist()
    config = {
        "model_type": "Test constant model",
        "feature_columns": feature_columns,
        "models": {
            "point": "model_point.joblib",
            "q10": "model_q10.joblib",
            "q90": "model_q90.joblib",
        },
        "train_date_end": "2017-09-24",
        "validation_date_start": "2017-09-25",
        "validation_date_end": "2017-09-30",
    }
    (artifacts_dir / "feature_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    for model_key, value in (("point", 13), ("q10", 9), ("q90", 17)):
        joblib.dump(
            ConstantModel(value),
            artifacts_dir / config["models"][model_key],
        )

    metrics, plots = evaluate(
        frame,
        artifacts_dir=artifacts_dir,
        plots_dir=tmp_path / "plots",
        outputs_dir=tmp_path / "outputs",
    )

    test_rows = metrics.loc[metrics["Split"] == "Test"]
    assert len(test_rows) == 6
    interval = test_rows.loc[
        test_rows["Model"] == "P10-P90 prediction interval"
    ].iloc[0]
    assert interval["Interval coverage (%)"] == 100
    assert interval["Mean interval width"] == 8
    assert len(plots) == 4
    assert all(path.is_file() for path in plots)
    assert (tmp_path / "outputs" / "evaluation_metrics.csv").is_file()
