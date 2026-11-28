import argparse
import json
import logging
import os
import pickle
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import build_features, load_raw_sales


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "preds.csv"
REQUIRED_COLUMNS = {"date", "store", "item", "sales"}
OUTPUT_COLUMNS = ["record_id", "store", "item", "date", "pred", "p10", "p90", "method"]
LOGGER = logging.getLogger("src.serving.predict_batch")
MODEL_ERRORS = (
    OSError,
    EOFError,
    pickle.UnpicklingError,
    ValueError,
    TypeError,
    ImportError,
    AttributeError,
)


def _validate_input(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Input data is empty; provide historical sales rows.")
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Input is missing required columns: " + ", ".join(sorted(missing_columns))
        )

    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    if data["date"].isna().any():
        raise ValueError("Input column 'date' must contain valid dates.")
    for column in ("store", "item", "sales"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        values = data[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Input column '{column}' must contain finite numeric values.")
    if data.duplicated(["date", "store", "item"]).any():
        raise ValueError("Input contains duplicate date/store/item rows.")
    return data


def _load_model_bundle(
    artifacts_dir: Path,
) -> tuple[list[str] | None, dict[str, Any]]:
    config_path = artifacts_dir / "feature_config.json"
    try:
        with config_path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
    except FileNotFoundError:
        LOGGER.warning("Feature config not found at %s; model inference is disabled.", config_path)
        return None, {}
    except (OSError, json.JSONDecodeError) as error:
        LOGGER.warning(
            "Could not read feature config at %s (%s); model inference is disabled.",
            config_path,
            error,
        )
        return None, {}

    feature_columns = config.get("feature_columns")
    model_paths = config.get("models")
    if not isinstance(feature_columns, list) or not feature_columns:
        LOGGER.warning("Feature config has no feature_columns; model inference is disabled.")
        return None, {}
    if not isinstance(model_paths, dict):
        LOGGER.warning("Feature config has no models mapping; model inference is disabled.")
        return None, {}

    models: dict[str, Any] = {}
    for key in ("point", "q10", "q90"):
        filename = model_paths.get(key)
        if not isinstance(filename, str) or not filename:
            LOGGER.warning("Feature config has no '%s' model; model fallback will be used.", key)
            return feature_columns, {}
        model_path = artifacts_dir / filename
        try:
            models[key] = joblib.load(model_path)
        except FileNotFoundError:
            LOGGER.warning("Model artifact %s is missing; model fallback will be used.", model_path)
            return feature_columns, {}
        except MODEL_ERRORS as error:
            LOGGER.warning(
                "Could not load model artifact %s (%s); model fallback will be used.",
                model_path,
                error,
            )
            return feature_columns, {}
    return feature_columns, models


def _seasonal_naive_values(
    history: pd.DataFrame,
    future: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    history_values = {
        (row.store, row.item, row.date): float(row.sales)
        for row in history[["store", "item", "date", "sales"]].itertuples(index=False)
    }
    fallback_values: dict[tuple[Any, Any, pd.Timestamp], float] = {}
    means = history.groupby(["store", "item"], observed=True)["sales"].mean()
    global_mean = float(history["sales"].mean())
    seasonal = np.empty(len(future), dtype=float)
    historical = np.empty(len(future), dtype=float)

    for position, row in enumerate(
        future[["store", "item", "date"]].itertuples(index=False)
    ):
        series_key = (row.store, row.item)
        prior_date = row.date - pd.Timedelta(days=7)
        prior_key = (row.store, row.item, prior_date)
        seasonal_value = fallback_values.get(
            prior_key,
            history_values.get(prior_key, np.nan),
        )
        historical_value = means.get(series_key, global_mean)
        if not np.isfinite(historical_value):
            historical_value = global_mean
        historical[position] = max(float(historical_value), 0.0)
        seasonal[position] = (
            max(float(seasonal_value), 0.0) if np.isfinite(seasonal_value) else np.nan
        )
        if np.isfinite(seasonal[position]):
            fallback_values[(row.store, row.item, row.date)] = seasonal[position]

    return seasonal, historical


def _predict_models(
    future: pd.DataFrame,
    feature_columns: list[str] | None,
    models: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if feature_columns is None or len(models) != 3:
        return None
    try:
        features = build_features(future)
        missing_columns = set(feature_columns).difference(features.columns)
        if missing_columns:
            raise ValueError(
                "Generated features do not match model configuration; missing: "
                + ", ".join(sorted(missing_columns))
            )
        features = features.loc[:, feature_columns]
        predictions = tuple(
            np.asarray(models[key].predict(features), dtype=float).reshape(-1)
            for key in ("point", "q10", "q90")
        )
    except MODEL_ERRORS as error:
        LOGGER.warning("Model prediction failed (%s); row-level fallbacks will be used.", error)
        return None

    if any(len(values) != len(future) for values in predictions):
        LOGGER.warning("Model returned the wrong prediction count; row-level fallbacks will be used.")
        return None
    return predictions[0], predictions[1], predictions[2]


def generate_batch_predictions(
    frame: pd.DataFrame,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    horizon: int = 14,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Generate future daily predictions with model and historical fallbacks."""
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least one day.")
    history = _validate_input(frame)
    latest_date = history["date"].max().normalize()
    forecast_dates = pd.date_range(latest_date + pd.Timedelta(days=1), periods=horizon)
    series = history[["store", "item"]].drop_duplicates().sort_values(
        ["store", "item"]
    )
    future = (
        series.assign(_join_key=1)
        .merge(pd.DataFrame({"date": forecast_dates, "_join_key": 1}), on="_join_key")
        .drop(columns="_join_key")
        .reset_index(drop=True)
    )

    feature_columns, models = _load_model_bundle(Path(artifacts_dir))
    model_predictions = _predict_models(future, feature_columns, models)
    seasonal, historical = _seasonal_naive_values(history, future)

    if model_predictions is None:
        point = np.full(len(future), np.nan)
        lower = np.full(len(future), np.nan)
        upper = np.full(len(future), np.nan)
    else:
        point, lower, upper = model_predictions
        lower = np.minimum(lower, upper)
        upper = np.maximum(model_predictions[1], model_predictions[2])

    predictions = np.empty(len(future), dtype=float)
    p10 = np.empty(len(future), dtype=float)
    p90 = np.empty(len(future), dtype=float)
    methods = np.empty(len(future), dtype=object)

    for index in range(len(future)):
        model_valid = (
            model_predictions is not None
            and np.isfinite(point[index])
            and np.isfinite(lower[index])
            and np.isfinite(upper[index])
            and point[index] >= 0
            and lower[index] >= 0
            and upper[index] >= 0
        )
        if model_valid:
            predictions[index] = point[index]
            p10[index] = min(lower[index], point[index])
            p90[index] = max(upper[index], point[index])
            methods[index] = "model"
        elif np.isfinite(seasonal[index]):
            predictions[index] = seasonal[index]
            p10[index] = seasonal[index]
            p90[index] = seasonal[index]
            methods[index] = "seasonal_naive"
        else:
            predictions[index] = historical[index]
            p10[index] = historical[index]
            p90[index] = historical[index]
            methods[index] = "historical_mean"

    result = pd.DataFrame(
        {
            "record_id": np.arange(len(future), dtype=np.int64),
            "store": future["store"],
            "item": future["item"],
            "date": future["date"],
            "pred": predictions,
            "p10": p10,
            "p90": p90,
            "method": methods,
        },
        columns=OUTPUT_COLUMNS,
    )
    if not np.isfinite(result[["pred", "p10", "p90"]].to_numpy(dtype=float)).all():
        raise ValueError("Prediction output contains non-finite values.")
    if (result[["pred", "p10", "p90"]] < 0).any().any():
        raise ValueError("Prediction output contains negative values after fallback.")

    fallback_counts = {
        "model": int(result["method"].eq("model").sum()),
        "seasonal_naive": int(result["method"].eq("seasonal_naive").sum()),
        "historical_mean": int(result["method"].eq("historical_mean").sum()),
    }
    return result, fallback_counts


def write_predictions_atomic(predictions: pd.DataFrame, output_path: str | Path) -> Path:
    """Write a CSV beside its destination and atomically replace the destination."""
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            predictions.to_csv(temporary_file, index=False)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a 14-day batch forecast from historical daily sales."
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="Historical sales CSV. Defaults to the KaggleHub competition train.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Prediction CSV path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help=f"Trained model artifacts directory (default: {DEFAULT_ARTIFACTS_DIR}).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=14,
        help="Number of days to forecast (default: 14).",
    )
    args = parser.parse_args(argv)

    started_at = datetime.now(timezone.utc)
    start_clock = time.perf_counter()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    LOGGER.info("Batch inference started at %s", started_at.isoformat())
    try:
        history = load_raw_sales(args.input)
        LOGGER.info("Validated %d historical input rows.", len(history))
        predictions, fallback_counts = generate_batch_predictions(
            history,
            artifacts_dir=args.artifacts_dir,
            horizon=args.horizon,
        )
        destination = write_predictions_atomic(predictions, args.output)
        LOGGER.info(
            "Wrote %d prediction rows to %s; fallback counts: model=%d, "
            "seasonal_naive=%d, historical_mean=%d.",
            len(predictions),
            destination.resolve(),
            fallback_counts["model"],
            fallback_counts["seasonal_naive"],
            fallback_counts["historical_mean"],
        )
        return 0
    except (OSError, ValueError, TypeError, ImportError, json.JSONDecodeError) as error:
        LOGGER.error("Batch inference failed: %s", error)
        return 2
    finally:
        ended_at = datetime.now(timezone.utc)
        LOGGER.info(
            "Batch inference ended at %s (elapsed %.2f seconds).",
            ended_at.isoformat(),
            time.perf_counter() - start_clock,
        )


if __name__ == "__main__":
    raise SystemExit(main())
