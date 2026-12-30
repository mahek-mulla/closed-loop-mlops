"""
Monitor the deployed model for one month of production traffic.

    1. Collect the prediction log lines from all bike-api pods (`kubectl logs`).
    2. Keep the predictions for the chosen month and save them as a table.
    3. Data drift: compare that month's inputs with the SAME month of 2011 (Evidently),
       and save an HTML report plus a JSON summary.
    4. Performance: once the true counts are known, join them with the predictions
       (on event_time) and compute the live MAE.
    5. Decision: retrain if the live MAE is clearly worse than the champion's MAE
       at validation time. Data drift is reported, but does not trigger on its own.

Run from the project root, after sending traffic:
    python src/monitor.py --month 2012-06
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import requests
import yaml
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

FEATURES = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
]
# Tell Evidently which columns are categories and which are numbers, so it picks the
# right statistical test for each (instead of guessing from the values).
NUMERICAL = ["hr", "temp", "atemp", "hum", "windspeed"]
CATEGORICAL = ["season", "mnth", "holiday", "weekday", "workingday", "weathersit"]

REFERENCE_FILE = Path("data/processed/reference.csv")
# Stands in for "the true counts arriving later": in production they'd come from the
# rental system's database once each hour is over.
GROUND_TRUTH_FILE = Path("data/processed/current.csv")
PARAMS_FILE = Path("params.yaml")
TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
PREDICTIONS_DIR = Path("data/monitoring")
REPORTS_DIR = Path("monitoring/reports")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drift report for one month of traffic.")
    parser.add_argument("--month", required=True, help="e.g. 2012-06")
    parser.add_argument("--selector", default="app=bike-api", help="label of the API pods")
    parser.add_argument("--champion-mae", type=float, default=None,
                        help="override the champion's validation MAE (skips the MLflow lookup)")
    return parser.parse_args()


def collect_predictions(selector: str) -> pd.DataFrame:
    """Read the prediction lines from the stdout logs of every matching pod.

    Limitation: `kubectl logs` only has what the pods currently running have printed.
    If a pod is replaced, its log is gone. In production a log collector would ship
    every line to central storage first; here, run the monitor before any restart.
    """
    output = subprocess.check_output(
        ["kubectl", "logs", "-l", selector, "--tail=-1", "--max-log-requests=10"],
        text=True,
    )
    records = []
    for line in output.splitlines():
        if not line.startswith("{"):
            continue                       # uvicorn's own log lines, not predictions
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("type") == "prediction":
            records.append(record)
    if not records:
        raise SystemExit("No prediction lines found. Did you send traffic to the API?")
    return pd.DataFrame(records)


def month_window(predictions: pd.DataFrame, month: str) -> pd.DataFrame:
    """Predictions for the chosen month only. Sending the same month twice would log
    each hour twice, so keep only the latest prediction per hour."""
    predictions = predictions.dropna(subset=["event_time"]).copy()
    predictions["event_time"] = pd.to_datetime(predictions["event_time"])
    window = predictions[predictions["event_time"].dt.strftime("%Y-%m") == month]
    if window.empty:
        raise SystemExit(f"No logged predictions with event_time in {month}.")
    return (window.sort_values("logged_at")
                  .drop_duplicates(subset="event_time", keep="last")
                  .sort_values("event_time")
                  .reset_index(drop=True))


def drifted(metric: dict) -> bool:
    """Evidently reports either a p-value (drift if BELOW the threshold) or a distance
    (drift if AT OR ABOVE the threshold), depending on which test it used."""
    method, value, threshold = metric["config"]["method"], metric["value"], metric["config"]["threshold"]
    # bool(...): Evidently returns NumPy numbers, and json can't write NumPy booleans.
    return bool(value < threshold if "p_value" in method else value >= threshold)


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, html_path: Path) -> dict:
    definition = DataDefinition(numerical_columns=NUMERICAL, categorical_columns=CATEGORICAL)
    snapshot = Report([DataDriftPreset()]).run(
        reference_data=Dataset.from_pandas(reference[FEATURES], data_definition=definition),
        current_data=Dataset.from_pandas(current[FEATURES], data_definition=definition),
    )
    snapshot.save_html(str(html_path))

    columns = {}
    share_threshold = None
    for metric in snapshot.dict()["metrics"]:
        name = metric["metric_name"]
        if name.startswith("ValueDrift"):
            columns[metric["config"]["column"]] = {
                "method": metric["config"]["method"],
                "value": round(float(metric["value"]), 4),
                "drifted": drifted(metric),
            }
        elif name.startswith("DriftedColumnsCount"):
            share_threshold = metric["config"]["drift_share"]

    n_drifted = sum(c["drifted"] for c in columns.values())
    share = n_drifted / len(columns)
    return {
        "drifted_columns": sorted(c for c, v in columns.items() if v["drifted"]),
        "drifted_share": round(share, 3),
        "dataset_drift": bool(share >= share_threshold),     # Evidently's default rule: >= 50%
        "columns": columns,
    }


def champion_validation_mae(model_name: str, alias: str) -> tuple[str, float]:
    """Ask the MLflow registry which version is champion and what MAE the gate measured
    for it (the `eval_mae` tag promote.py set). Plain HTTP: the monitor doesn't need the
    whole MLflow package, only one REST call."""
    response = requests.get(
        f"{TRACKING_URI}/api/2.0/mlflow/registered-models/alias",
        params={"name": model_name, "alias": alias},
        timeout=10,
    )
    response.raise_for_status()
    version = response.json()["model_version"]
    tags = {t["key"]: t["value"] for t in version.get("tags", [])}
    return version["version"], float(tags["eval_mae"])


def performance(window: pd.DataFrame) -> pd.DataFrame:
    """Join each logged prediction with its true count on event_time.

    Only hours whose count is known can be judged. Here that's all of them, because the
    2012 file already has every count; in production the newest hours would still be
    missing ("delayed labels") and simply drop out of the join.
    """
    truth = pd.read_csv(GROUND_TRUTH_FILE, parse_dates=["dteday"])
    truth["event_time"] = truth["dteday"] + pd.to_timedelta(truth["hr"], unit="h")
    joined = window.merge(truth[["event_time", "cnt"]], on="event_time", how="inner")
    joined["error"] = joined["prediction"] - joined["cnt"]    # negative = predicted too low
    return joined


def main() -> None:
    args = parse_args()
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    window = month_window(collect_predictions(args.selector), args.month)
    window.to_csv(PREDICTIONS_DIR / f"predictions_{args.month}.csv", index=False)

    # Seasonal data needs a seasonal reference: June 2012 is compared with June 2011,
    # not with the whole of 2011 (that would flag "it's warmer in June" as drift).
    month_number = int(args.month.split("-")[1])
    reference = pd.read_csv(REFERENCE_FILE)
    reference = reference[reference["mnth"] == month_number]

    summary = drift_report(reference, window, REPORTS_DIR / f"drift_{args.month}.html")
    # --- Performance + decision -------------------------------------------
    params = yaml.safe_load(PARAMS_FILE.read_text())
    gate, limits = params["promote"], params["monitor"]
    if args.champion_mae is not None:
        champion_version, champion_mae = "override", args.champion_mae
    else:
        champion_version, champion_mae = champion_validation_mae(gate["model_name"], gate["alias"])

    joined = performance(window)
    live_mae = float(joined["error"].abs().mean())
    bias = float(joined["error"].mean())
    allowed_mae = limits["max_mae_ratio"] * champion_mae

    if len(joined) < limits["min_samples"]:
        retrain, reason = False, f"only {len(joined)} hours with known counts (need {limits['min_samples']})"
    elif live_mae > allowed_mae:
        retrain, reason = True, (f"live MAE {live_mae:.1f} > {limits['max_mae_ratio']} x "
                                 f"validation MAE {champion_mae:.1f} = {allowed_mae:.1f}")
    else:
        retrain, reason = False, f"live MAE {live_mae:.1f} within limit {allowed_mae:.1f}"

    summary.update({
        "month": args.month,
        "n_predictions": len(window),
        "model_versions": sorted(window["model_version"].astype(str).unique()),
        "performance": {
            "n_with_truth": len(joined),
            "live_mae": round(live_mae, 2),
            "bias": round(bias, 2),
            "champion_version": champion_version,
            "champion_validation_mae": round(champion_mae, 2),
            "allowed_mae": round(allowed_mae, 2),
        },
        "retrain": retrain,
        "reason": reason,
    })
    (REPORTS_DIR / f"drift_{args.month}.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"month            : {args.month}  ({len(window)} hourly predictions, "
          f"model version(s) {summary['model_versions']})")
    print(f"reference        : {len(reference)} hours of month {month_number} in 2011")
    print(f"drifted columns  : {summary['drifted_columns']} "
          f"({summary['drifted_share']:.0%} of features)")
    print(f"dataset drift    : {summary['dataset_drift']}")
    print(f"report           : {REPORTS_DIR / f'drift_{args.month}.html'}")
    who = "given" if champion_version == "override" else f"champion v{champion_version}"
    print(f"live MAE         : {live_mae:.1f} on {len(joined)} hours "
          f"({who} validation MAE: {champion_mae:.1f})")
    print(f"bias             : {bias:+.1f} bikes/hour "
          f"({'predicts too low' if bias < 0 else 'predicts too high'} on average)")
    print(f"decision         : {'RETRAIN' if retrain else 'no action'} ({reason})")


if __name__ == "__main__":
    main()
