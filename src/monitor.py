"""
Monitor the deployed model for one month of production traffic.

    1. Collect the prediction log lines from all bike-api pods (`kubectl logs`).
    2. Keep the predictions for the chosen month and save them as a table.
    3. Data drift: compare that month's inputs with the SAME month of 2011 (Evidently),
       and save an HTML report plus a JSON summary.

Step 2 of Lesson 11 adds performance (joining predictions with the true counts).

Run from the project root, after sending traffic:
    python src/monitor.py --month 2012-06
"""

import argparse
import json
import subprocess
from pathlib import Path

import pandas as pd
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
PREDICTIONS_DIR = Path("data/monitoring")
REPORTS_DIR = Path("monitoring/reports")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Drift report for one month of traffic.")
    parser.add_argument("--month", required=True, help="e.g. 2012-06")
    parser.add_argument("--selector", default="app=bike-api", help="label of the API pods")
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
    summary.update({
        "month": args.month,
        "n_predictions": len(window),
        "model_versions": sorted(window["model_version"].astype(str).unique()),
    })
    (REPORTS_DIR / f"drift_{args.month}.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"month            : {args.month}  ({len(window)} hourly predictions, "
          f"model version(s) {summary['model_versions']})")
    print(f"reference        : {len(reference)} hours of month {month_number} in 2011")
    print(f"drifted columns  : {summary['drifted_columns']} "
          f"({summary['drifted_share']:.0%} of features)")
    print(f"dataset drift    : {summary['dataset_drift']}")
    print(f"report           : {REPORTS_DIR / f'drift_{args.month}.html'}")


if __name__ == "__main__":
    main()
