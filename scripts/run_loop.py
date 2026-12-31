"""
The closed loop, automated. For each month:

    1. serve:    send that month's traffic to the deployed API
    2. monitor:  drift report + live MAE vs the champion  (monitor's own venv)
    3. retrain:  if the monitor says so, move the cutoff to the start of the next month
                 (so the new model learns from the month that just went wrong) and run
                 `dvc repro`  ->  split, train, promotion gate
    4. deploy:   if the gate promoted the challenger, rolling-restart the API so it
                 loads the new champion

Nothing is decided here: the monitor decides whether to retrain, the gate decides whether
to promote. This script only connects the steps (an "orchestrator").

Needs: MLflow server running, Kind cluster with bike-api deployed. It manages its own
`kubectl port-forward` (a rolling restart breaks the tunnel, so it reconnects).

    python scripts/run_loop.py --months 2012-08 2012-09 2012-10
    python scripts/run_loop.py --months 2012-08 --commit     # also commit each retrain
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

PARAMS_FILE = Path("params.yaml")
PROMOTE_FILE = Path("metrics/promote.json")
REPORTS_DIR = Path("monitoring/reports")
MONITOR_PYTHON = Path(".venv-monitor/bin/python")
API = "http://127.0.0.1:8080"


def run(cmd: list[str]) -> str:
    """Run one step; stop the whole loop if it fails (fail loudly, never half-continue)."""
    print(f"  $ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout[-2000:], result.stderr[-2000:], sep="\n")
        raise SystemExit(f"step failed: {' '.join(cmd)}")
    return result.stdout


class PortForward:
    """Keep a tunnel from localhost:8080 to the bike-api Service, restartable."""

    def __init__(self) -> None:
        self.process = None

    def start(self) -> None:
        self.stop()
        self.process = subprocess.Popen(
            ["kubectl", "port-forward", "service/bike-api", "8080:80"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        for _ in range(30):                              # wait up to ~30 s
            try:
                version = requests.get(f"{API}/health", timeout=2).json()["version"]
                print(f"  API reachable, serving model v{version}")
                return
            except (requests.RequestException, ValueError, KeyError):
                time.sleep(1)
        raise SystemExit("API not reachable through port-forward")

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()


def current_cutoff() -> str:
    match = re.search(r'cutoff:\s*"([\d-]+)"', PARAMS_FILE.read_text())
    return match.group(1)


def set_cutoff(new_cutoff: str) -> None:
    """Change only the cutoff line. (yaml.dump would rewrite the file and drop the comments.)"""
    text = PARAMS_FILE.read_text()
    new_text = re.sub(r'(cutoff:\s*")[\d-]+(")', rf'\g<1>{new_cutoff}\g<2>', text, count=1)
    PARAMS_FILE.write_text(new_text)


def start_of_next_month(month: str) -> str:
    return (pd.Period(month, "M") + 1).start_time.strftime("%Y-%m-%d")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the closed loop month by month.")
    parser.add_argument("--months", nargs="+", required=True, help="e.g. 2012-08 2012-09")
    parser.add_argument("--commit", action="store_true", help="git-commit every retrain")
    args = parser.parse_args()

    tunnel = PortForward()
    history = []
    try:
        tunnel.start()
        for month in args.months:
            print(f"\n=== {month} ===")
            if month < current_cutoff()[:7]:
                raise SystemExit(f"{month} is before the cutoff {current_cutoff()}: "
                                 "that's training data now, not future traffic.")

            # 1. serve
            print(run([sys.executable, "scripts/simulate_traffic.py", "--month", month]).strip())

            # 2. monitor (its own environment: Evidently needs pandas 2)
            print(run([str(MONITOR_PYTHON), "src/monitor.py", "--month", month]).strip())
            verdict = json.loads((REPORTS_DIR / f"drift_{month}.json").read_text())
            entry = {"month": month, "live_mae": verdict["performance"]["live_mae"],
                     "champion": verdict["performance"]["champion_version"],
                     "retrain": verdict["retrain"], "promoted": None}

            # 3. retrain
            if verdict["retrain"]:
                new_cutoff = start_of_next_month(month)
                print(f"  retraining with cutoff {current_cutoff()} -> {new_cutoff}")
                set_cutoff(new_cutoff)
                print(run(["dvc", "repro"])[-600:].strip())
                decision = json.loads(PROMOTE_FILE.read_text())
                entry["promoted"] = bool(decision["promoted"])

                # 4. deploy
                if decision["promoted"]:
                    run(["kubectl", "rollout", "restart", "deployment/bike-api"])
                    run(["kubectl", "rollout", "status", "deployment/bike-api", "--timeout=180s"])
                    tunnel.start()                       # old tunnel pointed at a removed pod

                if args.commit:
                    run(["git", "add", "params.yaml", "dvc.lock", "metrics/", "outputs/"])
                    run(["git", "commit", "-m",
                         f"Auto-retrain after {month}: cutoff {new_cutoff}, "
                         f"{'promoted v' + str(decision['challenger_version']) if decision['promoted'] else 'challenger rejected'}"])
            history.append(entry)
    finally:
        tunnel.stop()

    print("\nmonth     champion  live MAE  retrain  promoted")
    for e in history:
        promoted = "-" if e["promoted"] is None else ("yes" if e["promoted"] else "no")
        print(f"{e['month']}  v{e['champion']:<8} {e['live_mae']:>7.1f}  "
              f"{'yes' if e['retrain'] else 'no':<7}  {promoted}")


if __name__ == "__main__":
    main()
