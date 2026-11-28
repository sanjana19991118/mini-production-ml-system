import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_pinball_loss

from src.data_pipeline import build_features, load_raw_sales, temporal_split


DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"
MODEL_SPECS = {
    "model_point.joblib": {"loss": "squared_error"},
    "model_q10.joblib": {"loss": "quantile", "quantile": 0.1},
    "model_q90.joblib": {"loss": "quantile", "quantile": 0.9},
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2, allow_nan=False)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _save_model(path: Path, model: HistGradientBoostingRegressor) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        joblib.dump(model, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _feature_stats(features: pd.DataFrame, target: pd.Series) -> dict[str, Any]:
    stats: dict[str, Any] = {
        "row_count": int(len(features)),
        "features": {},
        "target_sales": {},
    }
    for column in features.columns:
        values = features[column]
        stats["features"][column] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    stats["target_sales"] = {
        "mean": float(target.mean()),
        "std": float(target.std(ddof=0)),
        "min": float(target.min()),
        "max": float(target.max()),
    }
    return stats


def train_models(
    frame: pd.DataFrame,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    max_iter: int = 100,
    learning_rate: float = 0.1,
) -> dict[str, float]:
    """Train point and quantile sales models, saving models and feature metadata."""
    if max_iter < 1:
        raise ValueError("max_iter must be at least 1.")
    if not 0 < learning_rate <= 1:
        raise ValueError("learning_rate must be greater than 0 and at most 1.")
    if frame.empty:
        raise ValueError("Cannot train models on an empty dataset.")
    if "sales" not in frame.columns:
        raise ValueError("Training data must contain a 'sales' target column.")
    if not np.isfinite(pd.to_numeric(frame["sales"], errors="coerce")).all():
        raise ValueError("Training target 'sales' must contain only finite numbers.")

    train_frame, validation_frame, test_frame = temporal_split(frame)
    train_features = build_features(train_frame)
    validation_features = build_features(validation_frame)
    test_features = build_features(test_frame)
    train_target = train_frame["sales"].astype(float)
    validation_target = validation_frame["sales"].astype(float)
    test_target = test_frame["sales"].astype(float)

    output_dir = Path(artifacts_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    models: dict[str, HistGradientBoostingRegressor] = {}
    validation_predictions: dict[str, np.ndarray] = {}
    for filename, model_spec in MODEL_SPECS.items():
        model = HistGradientBoostingRegressor(
            **model_spec,
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            early_stopping=False,
            random_state=42,
        )
        model.fit(train_features, train_target)
        models[filename] = model
        validation_predictions[filename] = model.predict(validation_features)

    point_prediction = validation_predictions["model_point.joblib"]
    q10_prediction = validation_predictions["model_q10.joblib"]
    q90_prediction = validation_predictions["model_q90.joblib"]
    metrics = {
        "validation_mae": float(mean_absolute_error(validation_target, point_prediction)),
        "validation_rmse": float(
            np.sqrt(mean_squared_error(validation_target, point_prediction))
        ),
        "validation_pinball_q10": float(
            mean_pinball_loss(validation_target, q10_prediction, alpha=0.1)
        ),
        "validation_pinball_q90": float(
            mean_pinball_loss(validation_target, q90_prediction, alpha=0.9)
        ),
        "validation_interval_coverage": float(
            ((validation_target >= q10_prediction) & (validation_target <= q90_prediction)).mean()
        ),
        "test_rows": float(len(test_frame)),
    }

    trained_at = datetime.now(timezone.utc).isoformat()
    feature_config = {
        "model_type": "HistGradientBoostingRegressor",
        "target": "sales",
        "feature_columns": train_features.columns.tolist(),
        "models": {
            "point": "model_point.joblib",
            "q10": "model_q10.joblib",
            "q90": "model_q90.joblib",
        },
        "model_parameters": {
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
            "random_state": 42,
        },
        "train_rows": int(len(train_frame)),
        "validation_rows": int(len(validation_frame)),
        "test_rows": int(len(test_frame)),
        "train_date_end": str(pd.to_datetime(train_frame["date"]).max().date()),
        "validation_date_start": str(pd.to_datetime(validation_frame["date"]).min().date()),
        "validation_date_end": str(pd.to_datetime(validation_frame["date"]).max().date()),
        "test_date_start": str(pd.to_datetime(test_frame["date"]).min().date()),
        "trained_at_utc": trained_at,
    }

    for filename, model in models.items():
        _save_model(output_dir / filename, model)
    _write_json(output_dir / "feature_config.json", feature_config)
    _write_json(
        output_dir / "train_feature_stats.json",
        _feature_stats(train_features, train_target),
    )

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train point and quantile models for daily store-item sales."
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Path to train.csv. Defaults to KaggleHub's competition download/cache.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help=f"Directory for trained models and metadata (default: {DEFAULT_ARTIFACTS_DIR}).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=100,
        help="Number of boosting iterations per model (default: 100).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.1,
        help="Boosting learning rate (default: 0.1).",
    )
    args = parser.parse_args()

    training_frame = load_raw_sales(args.data)
    metrics = train_models(
        training_frame,
        artifacts_dir=args.artifacts_dir,
        max_iter=args.max_iter,
        learning_rate=args.learning_rate,
    )
    print(f"Trained models saved to: {args.artifacts_dir.resolve()}")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
