"""
Simulate production traffic: send one month of 2012 hours to the prediction API.

In a real system, requests would come from users or other services. Here, the 2012
rows play that role: their weather and calendar values are what "reality" sends the
model after it was deployed on 2011 data. Only the features (plus the hour each
prediction is for, `event_time`) are sent, never `cnt`: in production the true
answer isn't known at prediction time.

Run (with `kubectl port-forward service/bike-api 8080:80` active):
    python scripts/simulate_traffic.py --month 2012-06
"""

import argparse
from pathlib import Path

import pandas as pd
import requests

FEATURES = [
    "season", "mnth", "hr", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send a month of 2012 data to the API.")
    parser.add_argument("--month", required=True, help="e.g. 2012-06")
    parser.add_argument("--data", type=Path, default=Path("data/processed/current.csv"))
    parser.add_argument("--url", default="http://127.0.0.1:8080/predict")
    parser.add_argument("--batch-size", type=int, default=100, help="rows per request")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data, parse_dates=["dteday"])
    month = df[df["dteday"].dt.strftime("%Y-%m") == args.month]
    if month.empty:
        raise SystemExit(f"No rows for month {args.month} in {args.data}")

    rows = month[FEATURES].to_dict(orient="records")
    # The hour each row describes, e.g. "2012-06-01T08:00:00": the key for joining
    # predictions with the true counts later.
    event_times = (month["dteday"] + pd.to_timedelta(month["hr"], unit="h")).dt.strftime("%Y-%m-%dT%H:%M:%S")
    for row, event_time in zip(rows, event_times):
        row["event_time"] = event_time
    versions = set()
    for start in range(0, len(rows), args.batch_size):
        response = requests.post(args.url, json={"rows": rows[start:start + args.batch_size]}, timeout=30)
        response.raise_for_status()           # stop loudly on any error, don't skip silently
        versions.add(response.json()["model_version"])

    print(f"sent {len(rows)} hours of {args.month} in "
          f"{-(-len(rows) // args.batch_size)} requests; answered by model version(s) {sorted(versions)}")


if __name__ == "__main__":
    main()
