# Data

The default source is Kaggle's Store Item Demand Forecasting Challenge,
identified by the KaggleHub handle `demand-forecasting-kernels-only`. The
training and batch-serving CLIs download/cache the competition files through
KaggleHub when no local CSV path is supplied.

Kaggle requires an authenticated account and acceptance of the competition
rules before competition files can be accessed. If the competition is closed
to new participants, use an existing local copy only if you are authorized to
use it. Place a local training CSV at `data/train.csv`, or pass its path to the
CLI. Kaggle tokens and raw dataset files must never be committed; CSV files are
excluded by the repository `.gitignore`.

For each experiment, record the dataset source/version and ensure its license,
attribution, and Kaggle terms are followed.
