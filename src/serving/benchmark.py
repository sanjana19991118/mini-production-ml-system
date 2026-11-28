import argparse
import json
import logging
import os
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import build_features, load_raw_sales


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SIZES = [500, 5_000, 50_000, 500_000]
DEFAULT_RUNS = 5
TEST_START = pd.Timestamp("2017-10-01")
TEST_END = pd.Timestamp("2017-12-31")
LOGGER = logging.getLogger("src.serving.benchmark")


def _load_models(artifacts_dir: Path) -> tuple[list[str], dict[str, Any]]:
    config_path = artifacts_dir / "feature_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Feature configuration not found: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)

    feature_columns = config.get("feature_columns")
    model_paths = config.get("models")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(f"No feature_columns configured in {config_path}")
    if not isinstance(model_paths, dict):
        raise ValueError(f"No models mapping configured in {config_path}")

    models: dict[str, Any] = {}
    for key in ("point", "q10", "q90"):
        filename = model_paths.get(key)
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"No '{key}' model configured in {config_path}")
        model_path = artifacts_dir / filename
        if not model_path.is_file():
            raise FileNotFoundError(f"Model artifact not found: {model_path}")
        models[key] = joblib.load(model_path)
    return feature_columns, models


def _score(
    features: pd.DataFrame,
    feature_columns: list[str],
    models: dict[str, Any],
) -> None:
    missing_columns = set(feature_columns).difference(features.columns)
    if missing_columns:
        raise ValueError(
            "Generated features do not match model configuration; missing: "
            + ", ".join(sorted(missing_columns))
        )
    aligned_features = features.loc[:, feature_columns]
    for model in models.values():
        predictions = np.asarray(model.predict(aligned_features), dtype=float).reshape(-1)
        if len(predictions) != len(aligned_features):
            raise ValueError("A model returned an unexpected number of predictions.")
        if not np.isfinite(predictions).all():
            raise ValueError("A model returned non-finite predictions during benchmarking.")


def _sample_frame(frame: pd.DataFrame, row_count: int, seed: int) -> pd.DataFrame:
    if row_count > len(frame):
        raise ValueError(
            f"Requested {row_count:,} benchmark rows but input has only {len(frame):,}."
        )
    if row_count == len(frame):
        return frame.reset_index(drop=True)
    return frame.sample(n=row_count, random_state=seed).reset_index(drop=True)


def benchmark_sizes(
    frame: pd.DataFrame,
    feature_columns: list[str],
    models: dict[str, Any],
    sizes: list[int] | tuple[int, ...] = tuple(DEFAULT_SIZES),
    runs: int = DEFAULT_RUNS,
) -> pd.DataFrame:
    """Measure median feature engineering and model-scoring time per workload."""
    if runs < 1:
        raise ValueError("runs must be at least one.")
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError("Benchmark sizes must be positive row counts.")
    if not {"date", "store", "item", "sales"}.issubset(frame.columns):
        raise ValueError("Benchmark input must contain date, store, item, and sales.")

    rows: list[dict[str, float | int]] = []
    for size in sizes:
        sample = _sample_frame(frame, size, seed=42 + size)
        feature_times: list[float] = []
        scoring_times: list[float] = []

        # Warm each code path once so first-call setup does not skew the trials.
        warm_features = build_features(sample)
        _score(warm_features, feature_columns, models)

        for _ in range(runs):
            start = time.perf_counter()
            features = build_features(sample)
            feature_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            _score(features, feature_columns, models)
            scoring_times.append(time.perf_counter() - start)

        feature_median = median(feature_times)
        scoring_median = median(scoring_times)
        total_median = feature_median + scoring_median
        rows.append(
            {
                "rows": int(size),
                "runs": int(runs),
                "feature_time_median_s": feature_median,
                "scoring_time_median_s": scoring_median,
                "total_time_median_s": total_median,
                "feature_records_per_sec": size / feature_median,
                "scoring_records_per_sec": size / scoring_median,
                "records_per_sec": size / total_median,
            }
        )
        LOGGER.info(
            "%s rows: feature %.4fs, scoring %.4fs, total %.4fs, %.0f records/s",
            f"{size:,}",
            feature_median,
            scoring_median,
            total_median,
            size / total_median,
        )
    return pd.DataFrame(rows)


def population_stability_index(
    reference: pd.Series | np.ndarray,
    comparison: pd.Series | np.ndarray,
    bins: int = 10,
) -> float:
    """Compute PSI using reference quantile bins and a small proportion floor."""
    if bins < 2:
        raise ValueError("PSI requires at least two bins.")
    reference_values = np.asarray(reference, dtype=float)
    comparison_values = np.asarray(comparison, dtype=float)
    reference_values = reference_values[np.isfinite(reference_values)]
    comparison_values = comparison_values[np.isfinite(comparison_values)]
    if reference_values.size == 0 or comparison_values.size == 0:
        raise ValueError("PSI requires non-empty finite reference and comparison data.")

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference_values, quantiles))
    if edges.size <= 1:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    reference_counts = np.histogram(reference_values, bins=edges)[0].astype(float)
    comparison_counts = np.histogram(comparison_values, bins=edges)[0].astype(float)
    reference_proportions = np.maximum(reference_counts / reference_values.size, 1e-6)
    comparison_proportions = np.maximum(comparison_counts / comparison_values.size, 1e-6)
    return float(
        np.sum(
            (comparison_proportions - reference_proportions)
            * np.log(comparison_proportions / reference_proportions)
        )
    )


def calculate_sales_drift(
    frame: pd.DataFrame,
    train_date_end: str | pd.Timestamp,
) -> pd.DataFrame:
    """Compare Q4 2017 sales distribution with training sales and a 1.5x shift."""
    dates = pd.to_datetime(frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("PSI input contains invalid dates.")
    training_end = pd.Timestamp(train_date_end)
    reference = pd.to_numeric(
        frame.loc[dates <= training_end, "sales"], errors="coerce"
    ).to_numpy(dtype=float)
    test_mask = dates.between(TEST_START, TEST_END, inclusive="both")
    test = pd.to_numeric(frame.loc[test_mask, "sales"], errors="coerce").to_numpy(
        dtype=float
    )
    if not np.isfinite(reference).all() or not np.isfinite(test).all():
        raise ValueError("PSI sales values must be finite numeric values.")
    if reference.size == 0 or test.size == 0:
        raise ValueError(
            "PSI demonstration requires training-period data and rows from "
            f"{TEST_START.date()} through {TEST_END.date()}."
        )

    scaled_test = test * 1.5
    comparisons = [
        ("Actual Q4 2017 test vs training", test),
        ("Q4 2017 test scaled by 1.5x vs training", scaled_test),
    ]
    rows = []
    for label, comparison in comparisons:
        psi = population_stability_index(reference, comparison)
        rows.append(
            {
                "comparison": label,
                "reference_rows": int(reference.size),
                "comparison_rows": int(comparison.size),
                "psi": psi,
                "alert": "ALERT" if psi > 0.25 else "OK",
            }
        )
    return pd.DataFrame(rows)


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            frame.to_csv(temporary_file, index=False, float_format="%.6f")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def run_benchmark(
    frame: pd.DataFrame,
    artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    outputs_dir: str | Path = DEFAULT_OUTPUTS_DIR,
    sizes: list[int] | tuple[int, ...] = tuple(DEFAULT_SIZES),
    runs: int = DEFAULT_RUNS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    artifacts_path = Path(artifacts_dir)
    with (artifacts_path / "feature_config.json").open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    feature_columns, models = _load_models(artifacts_path)
    benchmark_results = benchmark_sizes(frame, feature_columns, models, sizes, runs)
    drift_results = calculate_sales_drift(frame, config["train_date_end"])

    output_path = Path(outputs_dir)
    _write_csv_atomic(benchmark_results, output_path / "benchmark_results.csv")
    _write_csv_atomic(drift_results, output_path / "benchmark_psi.csv")

    print("\nThroughput benchmark (median of repeated runs)")
    print(
        benchmark_results.to_string(
            index=False,
            formatters={
                "feature_time_median_s": "{:.4f}".format,
                "scoring_time_median_s": "{:.4f}".format,
                "total_time_median_s": "{:.4f}".format,
                "feature_records_per_sec": "{:,.0f}".format,
                "scoring_records_per_sec": "{:,.0f}".format,
                "records_per_sec": "{:,.0f}".format,
            },
        )
    )
    print("\nPopulation Stability Index (PSI); alert threshold: 0.25")
    print(drift_results.to_string(index=False, formatters={"psi": "{:.4f}".format}))
    print(f"\nBenchmark CSV: {(output_path / 'benchmark_results.csv').resolve()}")
    print(f"PSI CSV: {(output_path / 'benchmark_psi.csv').resolve()}")
    return benchmark_results, drift_results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark feature and model throughput and demonstrate sales PSI drift."
    )
    parser.add_argument(
        "--data",
        type=Path,
        help="Historical sales CSV. Defaults to KaggleHub's competition train.csv.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help=f"Saved models and feature config (default: {DEFAULT_ARTIFACTS_DIR}).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=DEFAULT_OUTPUTS_DIR,
        help=f"Benchmark reports directory (default: {DEFAULT_OUTPUTS_DIR}).",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=DEFAULT_SIZES,
        help="Positive row counts to benchmark (default: 500 5000 50000 500000).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help=f"Repeated timed trials per size (default: {DEFAULT_RUNS}).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.runs < 1:
        parser.error("--runs must be at least 1.")
    if any(size < 1 for size in args.sizes):
        parser.error("--sizes values must be positive.")

    try:
        data = load_raw_sales(args.data)
        LOGGER.info("Loaded %s input rows for benchmarking.", f"{len(data):,}")
        run_benchmark(
            data,
            artifacts_dir=args.artifacts_dir,
            outputs_dir=args.outputs_dir,
            sizes=args.sizes,
            runs=args.runs,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        LOGGER.error("Benchmark failed: %s", error)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
