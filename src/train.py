"""
Train a model that predicts hourly bike rentals (cnt), and measure how good it is.

Input : data/processed/reference.csv   (2011, produced by split_data.py)
Output: one MLflow run with the parameters, metrics, the trained model, and tags
        saying which code (Git commit) and which data (DVC hash) were used.

Needs a running MLflow server (see technical-notes.md, Lesson 4):
    mlflow server --backend-store-uri sqlite:///mlflow.db \
                  --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5001

Steps:
  1. Load the 2011 data and keep only the agreed features + target.
  2. Hold back the LAST 20% of 2011 (in time order) as a validation set.
  3. Measure a simple baseline, so the model's score has something to be compared with.
  4. Train a gradient boosting model on the first 80% and measure it on the last 20%.
  5. Log everything to MLflow, so this run can be compared with every other run.

Run from the project root (normally via `dvc repro`):
    python src/train.py
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# ---------------------------------------------------------------------------
# What the model is allowed to see, and what it predicts.
# Dropped on purpose: casual, registered (leakage: they add up to cnt),
# instant (row number), dteday (raw date, info already in other columns),
# yr (always 0 in 2011, so nothing to learn from it).
# ---------------------------------------------------------------------------
FEATURES = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
]
TARGET = "cnt"

# Hyperparameters (settings we choose, not ones the model learns) live in params.yaml,
# not in the code. DVC tracks that file, so changing a value reruns training, and the
# values are versioned in Git together with the code.
PARAMS_FILE = Path("params.yaml")

# Training writes its headline numbers here too, so DVC can show and compare them
# across commits with `dvc metrics show` / `dvc metrics diff` (MLflow has the full detail).
METRICS_FILE = Path("metrics/train.json")

# Which MLflow run this training produced. The promote stage reads it to find the new
# model (the "challenger"). It's a DVC output, so promote reruns whenever training does.
RUN_INFO_FILE = Path("outputs/train_run.json")


# Where the MLflow server is. An environment variable can override it later (e.g. in CI),
# so the same script works anywhere without code changes.
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
EXPERIMENT_NAME = "bike-demand"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the bike demand model.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/reference.csv"))
    return parser.parse_args()


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 'dvc repro' first to create it.")
    df = pd.read_csv(path, parse_dates=["dteday"])
    # The split script already sorted the rows, but sorting again makes this script
    # safe on its own: the time-based validation split below depends on the order.
    return df.sort_values(["dteday", "hr"]).reset_index(drop=True)


def load_params(path: Path = PARAMS_FILE, section: str = "train") -> dict:
    """Read one section of params.yaml (default: 'train')."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found.")
    return yaml.safe_load(path.read_text())[section]


def training_window(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the last `window_months` months before the cutoff (a sliding window).

    Why: the backtest showed that with concept drift, old data hurts. Adding H1 2012 to
    all of 2011 left the July 2012 error unchanged (2011 behaviour dominated), while
    training on the last 6 months cut it by ~40%. `null` keeps all the data.
    train.py and promote.py both call this, so they always agree on the window.
    """
    window_months = load_params()["window_months"]
    if window_months is None:
        return df
    cutoff = pd.Timestamp(load_params(section="split")["cutoff"])
    start = cutoff - pd.DateOffset(months=window_months)
    window = df[df["dteday"] >= start].reset_index(drop=True)
    if window.empty:
        raise ValueError(f"No training data between {start.date()} and {cutoff.date()}.")
    return window


def git_commit() -> str:
    """The current Git commit, so every run records exactly which code produced it.

    Adds '-dirty' if there are uncommitted changes: then the commit alone does NOT
    describe the code that ran, and the run can't be reproduced exactly.
    """
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        return f"{sha}-dirty" if dirty else sha
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def data_version(lock_file: Path = Path("dvc.lock")) -> str:
    """The DVC hash of data/processed, read from dvc.lock: which data this run trained on."""
    if not lock_file.exists():
        return "unknown"
    lock = yaml.safe_load(lock_file.read_text()) or {}
    # .get() instead of [...]: a missing entry gives "unknown" instead of crashing training.
    for out in lock.get("stages", {}).get("split", {}).get("outs", []):
        if out.get("path") == "data/processed":
            return out.get("md5", "unknown")
    return "unknown"


def time_split(df: pd.DataFrame, val_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First (1 - val_fraction) of the rows for training, the latest rows for validation.

    Same idea as the 2011/2012 split: the model must be tested on data that comes
    AFTER the data it learned from, never on randomly mixed rows.
    """
    cut = int(len(df) * (1 - val_fraction))
    return df.iloc[:cut], df.iloc[cut:]


def main() -> None:
    args = parse_args()
    params = load_params()
    df = training_window(load_data(args.input))
    train_df, val_df = time_split(df, params["val_fraction"])

    # Separate inputs (X) from the answer (y). This X / y naming is the usual convention.
    X_train, y_train = train_df[FEATURES], train_df[TARGET]
    X_val, y_val = val_df[FEATURES], val_df[TARGET]

    print(f"train: {len(train_df):>5} rows  {train_df['dteday'].min().date()} -> {train_df['dteday'].max().date()}")
    print(f"val  : {len(val_df):>5} rows  {val_df['dteday'].min().date()} -> {val_df['dteday'].max().date()}")

    # --- Baseline -----------------------------------------------------------
    # A "dumb" prediction to compare against: for each hour of the day, predict the
    # average rentals at that hour in the training data. If the real model can't
    # beat this, it isn't worth anything.
    hourly_mean = train_df.groupby("hr")[TARGET].mean()
    baseline_pred = val_df["hr"].map(hourly_mean)
    baseline_mae = mean_absolute_error(y_val, baseline_pred)

    # --- Model --------------------------------------------------------------
    model = HistGradientBoostingRegressor(
        max_iter=params["max_iter"],
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        random_state=params["random_state"],
    )
    model.fit(X_train, y_train)            # learning happens here
    val_pred = model.predict(X_val)        # predictions for rows it has never seen
    model_mae = mean_absolute_error(y_val, val_pred)

    improvement = 1 - model_mae / baseline_mae

    # --- Report -------------------------------------------------------------
    print(f"\nbaseline MAE (hourly average): {baseline_mae:6.1f} bikes/hour")
    print(f"model MAE                    : {model_mae:6.1f} bikes/hour")
    print(f"improvement over baseline    : {improvement:6.1%}")

    # Small metrics file for DVC (json.dumps keeps it readable in Git diffs).
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps({
        "val_mae": round(model_mae, 3),
        "baseline_mae": round(baseline_mae, 3),
        "improvement_over_baseline": round(improvement, 4),
    }, indent=2) + "\n")

    # --- Track in MLflow ----------------------------------------------------
    mlflow.set_tracking_uri(TRACKING_URI)   # connect to the server (client/server)
    mlflow.set_experiment(EXPERIMENT_NAME)  # group runs; created on first use

    # Everything inside this "with" block belongs to one run. The run is closed
    # automatically at the end, and marked FAILED if an error happens inside.
    with mlflow.start_run() as run:
        # Parameters: what I chose before training.
        mlflow.log_params({
            **params,                       # everything from params.yaml
            "n_features": len(FEATURES),
            "train_rows": len(train_df),
        })

        # Metrics: what came out.
        mlflow.log_metrics({
            "val_mae": model_mae,
            "baseline_mae": baseline_mae,
            "improvement_over_baseline": improvement,
        })

        # Tags: context that links this run to its exact code and data.
        mlflow.set_tags({
            "git_commit": git_commit(),
            "data_version": data_version(),
            "cutoff": load_params(section="split")["cutoff"],
            "train_period": f"{train_df['dteday'].min().date()} to {train_df['dteday'].max().date()}",
            "val_period": f"{val_df['dteday'].min().date()} to {val_df['dteday'].max().date()}",
            "features": ",".join(FEATURES),
        })

        # Artifact: the trained model itself. input_example records what the model
        # expects as input (column names and types), which the serving API uses later.
        #
        # MLflow saves scikit-learn models with "skops", a safer format than pickle:
        # loading a pickle file can run arbitrary code, skops only rebuilds types on an
        # allow-list. The tree objects inside this model type aren't on that list by
        # default, so we declare them trusted. That's safe here because we created the
        # model ourselves; never do this for a model file from an unknown source.
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_val.head(5),
            skops_trusted_types=[
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
            ],
        )

        RUN_INFO_FILE.parent.mkdir(parents=True, exist_ok=True)
        RUN_INFO_FILE.write_text(json.dumps({
            "run_id": run.info.run_id,
            "model_uri": f"runs:/{run.info.run_id}/model",
        }, indent=2) + "\n")

        print(f"\nMLflow run: {run.info.run_id}")
        print(f"View it at  {TRACKING_URI}/#/experiments/{run.info.experiment_id}/runs/{run.info.run_id}")


if __name__ == "__main__":
    main()
