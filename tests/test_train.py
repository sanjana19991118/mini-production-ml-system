import json

import joblib
import pandas as pd

from src.data_pipeline import build_features
from src.train import train_models


def test_train_models_saves_loadable_models_and_metadata(tmp_path):
    dates = pd.date_range("2024-01-01", periods=40)
    frame = pd.DataFrame(
        {
            "date": dates.repeat(2),
            "store": [1, 2] * len(dates),
            "item": [3, 4] * len(dates),
            "sales": [10, 12] * len(dates),
        }
    )

    metrics = train_models(frame, artifacts_dir=tmp_path, max_iter=2)
    sample_features = build_features(frame.iloc[[0]])

    for filename in ("model_point.joblib", "model_q10.joblib", "model_q90.joblib"):
        model = joblib.load(tmp_path / filename)
        assert len(model.predict(sample_features)) == 1

    config = json.loads((tmp_path / "feature_config.json").read_text(encoding="utf-8"))
    stats = json.loads((tmp_path / "train_feature_stats.json").read_text(encoding="utf-8"))
    assert config["feature_columns"]
    assert stats["row_count"] > 0
    assert metrics["test_rows"] > 0
    assert 0 <= metrics["validation_interval_coverage"] <= 1
