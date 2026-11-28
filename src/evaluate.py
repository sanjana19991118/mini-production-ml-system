import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_pipeline import build_features, load_raw_sales


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_PLOTS_DIR = PROJECT_ROOT / "plots"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
TEST_START = pd.Timestamp("2017-10-01")
TEST_END = pd.Timestamp("2017-12-31")
SERIES_COLUMNS = ["store", "item"]
KEY_COLUMNS = ["store", "item", "day_of_week"]


def _load_artifacts(artifacts_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config_path = artifacts_dir / "feature_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Feature configuration not found: {config_path}")

    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    required_config = {
        "feature_columns",
        "models",
        "train_date_end",
        "validation_date_start",
        "validation_date_end",
    }
    missing_keys = required_config.difference(config)
    if missing_keys:
        raise ValueError(
            "Feature configuration is missing required keys: "
            + ", ".join(sorted(missing_keys))
        )

    models: dict[str, Any] = {}
    for model_key in ("point", "q10", "q90"):
        filename = config["models"].get(model_key)
        if not filename:
            raise ValueError(f"Feature configuration has no '{model_key}' model path.")
        model_path = artifacts_dir / filename
        if not model_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {model_path}")
        models[model_key] = joblib.load(model_path)
    return config, models


def _wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = np.abs(actual).sum()
    if denominator == 0:
        raise ValueError("WAPE is undefined because all actual sales are zero.")
    return float(np.abs(actual - predicted).sum() / denominator * 100)


def _regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    if not np.isfinite(predicted).all():
        raise ValueError("A model or baseline produced non-finite predictions.")
    residual = actual - predicted
    return {
        "MAE": float(np.abs(residual).mean()),
        "WAPE (%)": _wape(actual, predicted),
    }


def _fit_baselines(
    history: pd.DataFrame,
) -> tuple[float, pd.Series, pd.Series]:
    if history.empty:
        raise ValueError("No training history is available to fit evaluation baselines.")
    history = history.assign(
        day_of_week=pd.to_datetime(history["date"]).dt.day_of_week
    )
    global_mean = float(history["sales"].mean())
    series_mean = history.groupby(SERIES_COLUMNS, observed=True)["sales"].mean()
    weekday_mean = history.groupby(KEY_COLUMNS, observed=True)["sales"].mean()
    return global_mean, series_mean, weekday_mean


def _baseline_predictions(
    frame: pd.DataFrame,
    baselines: tuple[float, pd.Series, pd.Series],
) -> tuple[np.ndarray, np.ndarray]:
    global_mean, series_mean, weekday_mean = baselines
    series_keys = pd.MultiIndex.from_frame(frame[SERIES_COLUMNS])
    weekday_keys = pd.MultiIndex.from_arrays(
        [
            frame["store"].to_numpy(),
            frame["item"].to_numpy(),
            pd.to_datetime(frame["date"]).dt.day_of_week.to_numpy(),
        ],
        names=KEY_COLUMNS,
    )
    mean_prediction = series_keys.map(series_mean).to_numpy(dtype=float)
    mean_prediction = np.where(np.isfinite(mean_prediction), mean_prediction, global_mean)

    weekday_prediction = weekday_keys.map(weekday_mean).to_numpy(dtype=float)
    weekday_prediction = np.where(
        np.isfinite(weekday_prediction), weekday_prediction, mean_prediction
    )
    return mean_prediction, weekday_prediction


def _predict_split(
    frame: pd.DataFrame,
    feature_columns: list[str],
    models: dict[str, Any],
    baselines: tuple[float, pd.Series, pd.Series],
) -> dict[str, np.ndarray]:
    features = build_features(frame)
    missing = set(feature_columns).difference(features.columns)
    if missing:
        raise ValueError(
            "Generated features do not match model configuration; missing: "
            + ", ".join(sorted(missing))
        )
    features = features.loc[:, feature_columns]
    point = np.asarray(models["point"].predict(features), dtype=float).reshape(-1)
    q10 = np.asarray(models["q10"].predict(features), dtype=float).reshape(-1)
    q90 = np.asarray(models["q90"].predict(features), dtype=float).reshape(-1)
    mean_baseline, weekday_baseline = _baseline_predictions(frame, baselines)
    if not np.isfinite(point).all() or not np.isfinite(q10).all() or not np.isfinite(q90).all():
        raise ValueError("A saved model produced non-finite predictions.")

    # Independent quantile models can cross; reorder them into a valid interval.
    lower = np.minimum(q10, q90)
    upper = np.maximum(q10, q90)
    return {
        "Training mean baseline": mean_baseline,
        "Training weekday-mean baseline": weekday_baseline,
        "Point model": point,
        "P10 quantile": q10,
        "P90 quantile": q90,
        "interval_lower": lower,
        "interval_upper": upper,
        "interval_crossing": (q10 > q90).astype(float),
    }


def _add_regression_rows(
    rows: list[dict[str, Any]],
    split_name: str,
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> None:
    for model_name in (
        "Training mean baseline",
        "Training weekday-mean baseline",
        "Point model",
        "P10 quantile",
        "P90 quantile",
    ):
        rows.append(
            {
                "Split": split_name,
                "Model": model_name,
                **_regression_metrics(actual, predictions[model_name]),
                "Interval coverage (%)": np.nan,
                "Mean interval width": np.nan,
                "Quantile crossing rate (%)": np.nan,
            }
        )

    lower = predictions["interval_lower"]
    upper = predictions["interval_upper"]
    rows.append(
        {
            "Split": split_name,
            "Model": "P10-P90 prediction interval",
            "MAE": np.nan,
            "WAPE (%)": np.nan,
            "Interval coverage (%)": float(
                ((actual >= lower) & (actual <= upper)).mean() * 100
            ),
            "Mean interval width": float((upper - lower).mean()),
            "Quantile crossing rate (%)": float(
                predictions["interval_crossing"].mean() * 100
            ),
        }
    )


def _save_plots(
    test_frame: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    plots_dir: Path,
    sample_store: int | None,
    sample_item: int | None,
) -> list[Path]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    plotted = test_frame.copy()
    plotted["point_prediction"] = predictions["Point model"]
    plotted["p10"] = predictions["interval_lower"]
    plotted["p90"] = predictions["interval_upper"]
    plotted["absolute_error"] = np.abs(
        plotted["sales"].to_numpy(dtype=float) - plotted["point_prediction"].to_numpy()
    )

    sample = plotted
    if sample_store is not None:
        sample = sample.loc[sample["store"] == sample_store]
    if sample_item is not None:
        sample = sample.loc[sample["item"] == sample_item]
    if sample.empty:
        available = plotted[["store", "item"]].drop_duplicates().head(10)
        raise ValueError(
            f"No test observations found for store={sample_store}, item={sample_item}. "
            f"Available examples: {available.to_dict(orient='records')}"
        )

    sample = sample.sort_values("date")
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(sample["date"], sample["sales"], label="Actual", linewidth=1.5)
    axis.plot(
        sample["date"],
        sample["point_prediction"],
        label="Point model",
        linewidth=1.5,
    )
    axis.fill_between(
        sample["date"],
        sample["p10"],
        sample["p90"],
        alpha=0.2,
        label="P10-P90 interval",
    )
    axis.set(title=f"Daily sales: store {sample_store}, item {sample_item}",
             xlabel="Date", ylabel="Sales")
    axis.legend()
    figure.tight_layout()
    actual_path = plots_dir / "test_actual_vs_predicted_interval.png"
    figure.savefig(actual_path, dpi=150)
    plt.close(figure)

    plotted["horizon_day"] = (plotted["date"] - TEST_START).dt.days + 1
    daily_error = plotted.groupby("horizon_day", observed=True).agg(
        point_mae=("absolute_error", "mean")
    )
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(daily_error.index, daily_error["point_mae"], linewidth=1.2)
    axis.set(
        title="Point-model MAE by test horizon day",
        xlabel="Horizon day",
        ylabel="MAE across store-item series",
    )
    figure.tight_layout()
    horizon_path = plots_dir / "test_mae_by_horizon_day.png"
    figure.savefig(horizon_path, dpi=150)
    plt.close(figure)

    plotted["day_of_week"] = plotted["date"].dt.day_of_week
    weekday_errors = plotted.groupby("day_of_week", observed=True).agg(
        point_mae=("absolute_error", "mean")
    )
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(weekday_errors.index, weekday_errors["point_mae"])
    axis.set(
        title="Point-model MAE by day of week",
        xlabel="Day of week (Monday=0)",
        ylabel="MAE across test rows",
        xticks=range(7),
    )
    figure.tight_layout()
    weekday_path = plots_dir / "test_mae_by_day_of_week.png"
    figure.savefig(weekday_path, dpi=150)
    plt.close(figure)

    residuals = plotted["sales"].to_numpy(dtype=float) - plotted[
        "point_prediction"
    ].to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(residuals, bins=50, edgecolor="white")
    axis.axvline(0, color="black", linewidth=1)
    axis.set(
        title="Point-model residuals on the held-out test set",
        xlabel="Actual sales - predicted sales",
        ylabel="Count",
    )
    figure.tight_layout()
    residual_path = plots_dir / "test_residual_histogram.png"
    figure.savefig(residual_path, dpi=150)
    plt.close(figure)

    return [actual_path, horizon_path, weekday_path, residual_path]


def evaluate(
    frame: pd.DataFrame,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    plots_dir: str | Path = DEFAULT_PLOTS_DIR,
    outputs_dir: str | Path = DEFAULT_OUTPUTS_DIR,
    sample_store: int | None = 1,
    sample_item: int | None = 1,
) -> tuple[pd.DataFrame, list[Path]]:
    """Evaluate saved models once on validation and the fixed final test window."""
    artifacts_path = Path(artifacts_dir)
    config, models = _load_artifacts(artifacts_path)
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Evaluation data contains missing or invalid dates.")

    train_date_end = pd.Timestamp(config["train_date_end"])
    validation_start = pd.Timestamp(config["validation_date_start"])
    validation_end = pd.Timestamp(config["validation_date_end"])
    if train_date_end >= TEST_START:
        raise ValueError(
            f"Saved model training ends on {train_date_end.date()}, which overlaps "
            f"the final test period beginning {TEST_START.date()}."
        )
    if validation_start <= train_date_end or validation_end < validation_start:
        raise ValueError("Saved validation dates are inconsistent with the training cutoff.")

    history = frame.loc[dates <= train_date_end].copy()
    validation_mask = dates.between(validation_start, validation_end, inclusive="both")
    test_mask = dates.between(TEST_START, TEST_END, inclusive="both")
    validation_frame = frame.loc[validation_mask].copy()
    test_frame = frame.loc[test_mask].copy()
    if history.empty or validation_frame.empty or test_frame.empty:
        raise ValueError(
            "Evaluation requires training history, the saved validation window, and "
            f"test data from {TEST_START.date()} through {TEST_END.date()}."
        )

    expected_test_dates = pd.date_range(TEST_START, TEST_END, freq="D")
    observed_test_dates = pd.DatetimeIndex(pd.to_datetime(test_frame["date"]).unique()).sort_values()
    if not observed_test_dates.equals(expected_test_dates):
        raise ValueError(
            "The held-out test data must contain every date from "
            f"{TEST_START.date()} through {TEST_END.date()}."
        )
    if test_frame.duplicated(["date", "store", "item"]).any():
        raise ValueError("Test data contains duplicate date/store/item observations.")

    baselines = _fit_baselines(history)
    feature_columns = list(config["feature_columns"])
    rows: list[dict[str, Any]] = []
    split_predictions: dict[str, dict[str, np.ndarray]] = {}
    for split_name, split_frame in (
        ("Validation", validation_frame),
        ("Test", test_frame),
    ):
        predictions = _predict_split(split_frame, feature_columns, models, baselines)
        split_predictions[split_name] = predictions
        _add_regression_rows(
            rows,
            split_name,
            split_frame["sales"].to_numpy(dtype=float),
            predictions,
        )

    metrics = pd.DataFrame(rows)
    outputs_path = Path(outputs_dir)
    outputs_path.mkdir(parents=True, exist_ok=True)
    metrics_path = outputs_path / "evaluation_metrics.csv"
    metrics.to_csv(metrics_path, index=False, float_format="%.6f")

    plots = _save_plots(
        test_frame,
        split_predictions["Test"],
        Path(plots_dir),
        sample_store,
        sample_item,
    )
    print(f"Test window: {TEST_START.date()} through {TEST_END.date()}")
    print(f"Point model artifact type: {config.get('model_type', 'unspecified')}")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Metrics saved to: {metrics_path.resolve()}")
    print("Diagnostic plots saved:")
    for plot_path in plots:
        print(f"  {plot_path.resolve()}")

    return metrics, plots


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved sales models on validation and the fixed 2017 Q4 test set."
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
        help="Directory containing saved models and feature configuration.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=DEFAULT_PLOTS_DIR,
        help="Directory for final-test diagnostic plots.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        help="Directory for the validation/test metrics CSV.",
    )
    parser.add_argument("--sample-store", type=int, default=1)
    parser.add_argument("--sample-item", type=int, default=1)
    args = parser.parse_args()

    data = load_raw_sales(args.data)
    evaluate(
        data,
        artifacts_dir=args.artifacts_dir,
        plots_dir=args.plots_dir,
        outputs_dir=args.outputs_dir,
        sample_store=args.sample_store,
        sample_item=args.sample_item,
    )


if __name__ == "__main__":
    main()
