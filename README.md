# Mini Production ML System

A reproducible daily store-item sales forecasting pipeline. It loads the Kaggle
Store Item Demand Forecasting Challenge data, trains a point estimator and
10th/90th percentile estimators, evaluates them on fixed chronological
partitions, produces a 14-day batch forecast, and benchmarks throughput and
sales-distribution drift.

## Problem and forecasting approach

The task is to forecast daily sales independently for each `(store, item)` pair.
Given the historical sales file, the serving CLI predicts the next 14 calendar
days for every observed series. It scores all future dates directly with the
same trained model; it does not feed its own predictions back as future sales.

The current model uses store/item identifiers and calendar features (year,
month, weekday, day of year, and annual sine/cosine terms). **It does not
currently use sales-lag features.** This avoids target-derived feature leakage
in the implemented feature builder. If lag features are added in a later
version, the shortest allowed lag is 14 days (`lag >= 14`) for a 14-day forecast;
each feature must be calculated using observations available at the forecast
origin only.

The saved models are scikit-learn `HistGradientBoostingRegressor` models: one
point model and separate 10th- and 90th-percentile models. The quantile models
form a prediction interval. The batch inference layer falls back from an
invalid/negative model prediction to a seven-day seasonal naive value, then to
the historical mean for that store/item (or the global mean for an unseen
series).

## Environment setup

The pinned dependency set was captured from the validated Python 3.15
environment. From Git Bash at the project root:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

In PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

All commands below should be run from the project root with this environment
active.

## Dataset and Kaggle authentication

The default data source is the `demand-forecasting-kernels-only` Kaggle
competition, downloaded/cached by KaggleHub. You need a Kaggle account, must
accept the competition rules on the [competition rules page](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/rules),
and must have an API token configured. If Kaggle marks the competition as late
submission and does not allow you to join, use a previously downloaded copy
that you are authorized to use; place it at `data/train.csv` or pass its path
with `--data`/`--input`.

To supply a token for the current Git Bash session without putting it in a
command or source file:

```bash
read -rsp "Kaggle API token: " KAGGLE_API_TOKEN
printf '\n'
export KAGGLE_API_TOKEN
```

Generate the token from [Kaggle API settings](https://www.kaggle.com/settings/api).
Keep it private and never commit it. The shell environment variable is used by
KaggleHub for subsequent Python processes in this terminal. You can also use
KaggleHub's documented credential-file setup instead. Raw CSVs are excluded by
`.gitignore`; `data/README.md` contains additional data-handling notes.

## Workflow

### 1. Train

Download/use the default KaggleHub `train.csv`:

```bash
python -m src.train
```

Or use a local training file:

```bash
python -m src.train --data data/train.csv
```

Training writes `model_point.joblib`, `model_q10.joblib`,
`model_q90.joblib`, `feature_config.json`, and `train_feature_stats.json` to
`artifacts/`. These are generated, machine-specific files and are intentionally
not tracked in Git. Run training before evaluation, inference, or benchmarking.

### 2. Evaluate once on the held-out test period

```bash
python -m src.evaluate
```

The evaluator compares training-history baselines and saved models on the
validation window and the fixed final test window, **2017-10-01 through
2017-12-31**. Do not tune hyperparameters or select models based on test
metrics. It writes `outputs/evaluation_metrics.csv` and diagnostic charts to
`plots/`.

### 3. Generate 14-day batch predictions

```bash
python -m src.serving.predict_batch --output outputs/preds.csv
```

The input defaults to KaggleHub's `train.csv`. To use a local file:

```bash
python -m src.serving.predict_batch --input data/train.csv --output outputs/preds.csv
```

The output columns are `record_id`, `store`, `item`, `date`, `pred`, `p10`,
`p90`, and `method`. Writes are atomic and predictions are constrained to
non-negative values.

Example `outputs/preds.csv` rows:

```csv
record_id,store,item,date,pred,p10,p90,method
0,1,1,2018-01-01,14.9836,7.7882,18.8983,model
1,1,1,2018-01-02,15.9417,9.4671,20.7227,model
2,1,1,2018-01-03,15.9417,9.4671,20.7227,model
```

### 4. Benchmark throughput and drift

```bash
python -m src.serving.benchmark
```

The benchmark runs five timed trials at 500, 5,000, 50,000, and 500,000 rows
by default. It reports median feature-engineering and model-scoring time,
throughput, and writes `outputs/benchmark_results.csv`. Its PSI demonstration
compares the Q4 2017 test-sales distribution with training sales, then compares
a synthetic 1.5x-scaled test distribution; PSI above 0.25 is flagged as drift.
Use `--runs 10`, `--sizes 500 5000`, or `--data path/to/train.csv` to customize
the run.

### 5. Run tests

```bash
pytest -v
```

Tests cover chronological split boundaries, future-sales mutation invariance
for earlier features, batch output schema/shape, fallback behavior, malformed
inputs, training artifacts, evaluation outputs, and benchmark/PSI calculations.

## Project layout and generated files

- `src/data_pipeline.py`: data loading, validation, splits, and shared features
- `src/train.py`: model training and artifact generation
- `src/evaluate.py`: validation and one-shot final test evaluation
- `src/serving/predict_batch.py`: atomic batch forecasting CLI
- `src/serving/benchmark.py`: throughput and PSI benchmark
- `tests/`: unit, leakage, inference, and robustness tests
- `data/README.md`: dataset and usage notes
- `artifacts/`, `outputs/`, and `plots/`: generated files excluded from Git
