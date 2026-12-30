"""
Promotion gate: decide whether the newly trained model replaces the one in production.

    challenger = the model just trained (its run ID comes from outputs/train_run.json)
    champion   = the version in the MLflow registry that carries the alias "champion"

Steps:
  1. Register the challenger as a new version of the registered model.
  2. Score challenger AND champion on the same data, which neither trained on
     (the validation part of 2011, cut exactly as in train.py).
  3. Gate:
       - the challenger must beat the naive baseline (else something is broken), and
       - if a champion exists, the challenger must be at least `min_improvement` better.
  4. Passed  -> move the "champion" alias to the challenger's version.
     Failed  -> the champion stays. The challenger stays registered, tagged as rejected,
                so the decision and its reason are visible in the MLflow UI.

Rolling back later is the same operation as promoting: move the alias to another version.

Run from the project root (normally via `dvc repro`):
    python src/promote.py
"""

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import mean_absolute_error

# Reuse train.py's definitions, so both scripts are guaranteed to use the same features,
# the same data loading and the same validation cut. Importing is safe because train.py
# only trains inside `if __name__ == "__main__":`, which doesn't run on import.
from train import (
    FEATURES,
    RUN_INFO_FILE,
    TARGET,
    TRACKING_URI,
    load_data,
    load_params,
    time_split,
    training_window,
)

PARAMS_FILE = Path("params.yaml")
DATA_FILE = Path("data/processed/reference.csv")
DECISION_FILE = Path("metrics/promote.json")


def mae_on(model, X, y) -> float:
    return float(mean_absolute_error(y, model.predict(X)))


def main() -> None:
    gate = yaml.safe_load(PARAMS_FILE.read_text())["promote"]
    name, alias = gate["model_name"], gate["alias"]

    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    # --- Evaluation data: same window and cut as in train.py, so neither model trained on it.
    # After a retrain this is RECENT data: exactly where the old champion should struggle.
    train_df, val_df = time_split(training_window(load_data(DATA_FILE)), load_params()["val_fraction"])
    X_val, y_val = val_df[FEATURES], val_df[TARGET]

    # Naive baseline (average per hour of the day), the minimum any model must beat.
    hourly_mean = train_df.groupby("hr")[TARGET].mean()
    baseline_mae = float(mean_absolute_error(y_val, val_df["hr"].map(hourly_mean)))

    # --- 1. Register the challenger -----------------------------------------
    run_info = json.loads(RUN_INFO_FILE.read_text())
    challenger_version = mlflow.register_model(run_info["model_uri"], name).version
    challenger = mlflow.sklearn.load_model(f"models:/{name}/{challenger_version}")
    challenger_mae = mae_on(challenger, X_val, y_val)

    # --- 2. Find and score the current champion (if there is one) -----------
    try:
        champion_mv = client.get_model_version_by_alias(name, alias)
        champion_version = champion_mv.version
        champion = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
        champion_mae = mae_on(champion, X_val, y_val)
    except MlflowException:
        champion_version, champion_mae = None, None   # first run: nothing in production yet

    # --- 3. The gate -----------------------------------------------------------
    beats_baseline = challenger_mae < baseline_mae
    if champion_mae is None:
        improvement = None
        promote = beats_baseline
        reason = ("no champion yet; beats baseline" if promote
                  else "no champion yet, but does NOT beat the baseline")
    else:
        improvement = 1 - challenger_mae / champion_mae      # e.g. 0.03 = 3% lower error
        good_enough = improvement >= gate["min_improvement"]
        promote = beats_baseline and good_enough
        if not beats_baseline:
            reason = "does not beat the baseline"
        elif improvement < 0:
            reason = f"{-improvement:.2%} worse than champion"
        elif not good_enough:
            reason = (f"only {improvement:.2%} better than champion "
                      f"(needs {gate['min_improvement']:.0%})")
        else:
            reason = f"{improvement:.2%} better than champion"

    # --- 4. Act on the decision -----------------------------------------------
    if promote:
        client.set_registered_model_alias(name, alias, challenger_version)

    # Record the decision on the version itself, so the registry shows why.
    for key, value in {
        "gate_decision": "promoted" if promote else "rejected",
        "gate_reason": reason,
        "eval_mae": round(challenger_mae, 3),
        "compared_to_version": champion_version or "none",
    }.items():
        client.set_model_version_tag(name, challenger_version, key, str(value))

    DECISION_FILE.parent.mkdir(parents=True, exist_ok=True)
    DECISION_FILE.write_text(json.dumps({
        "promoted": int(promote),                 # 1/0 so DVC can show it as a metric
        "challenger_version": int(challenger_version),
        "challenger_mae": round(challenger_mae, 3),
        "champion_mae": None if champion_mae is None else round(champion_mae, 3),
        "baseline_mae": round(baseline_mae, 3),
    }, indent=2) + "\n")

    # --- Report ---------------------------------------------------------------
    print(f"challenger: v{challenger_version}  MAE {challenger_mae:.2f}")
    if champion_mae is None:
        print("champion  : none yet")
    else:
        print(f"champion  : v{champion_version}  MAE {champion_mae:.2f}")
    print(f"baseline  :       MAE {baseline_mae:.2f}")
    print(f"decision  : {'PROMOTED' if promote else 'REJECTED'} ({reason})")
    current = challenger_version if promote else champion_version
    print(f"{alias} is now: v{current}" if current else f"no {alias} set")


if __name__ == "__main__":
    main()
