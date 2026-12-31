"""
Point the champion alias at a specific model version: used for ROLLBACK.

Promotion and rollback are the same operation in the registry: move the alias. The
API picks the change up on its next (rolling) restart.

    python scripts/set_champion.py --version 1
    kubectl rollout restart deployment/bike-api
"""

import argparse
import os

from mlflow import MlflowClient
import mlflow
import yaml

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")


def main() -> None:
    parser = argparse.ArgumentParser(description="Move the champion alias (rollback).")
    parser.add_argument("--version", required=True, help="model version, e.g. 1")
    parser.add_argument("--reason", default="manual rollback")
    args = parser.parse_args()

    gate = yaml.safe_load(open("params.yaml"))["promote"]
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    try:
        previous = client.get_model_version_by_alias(gate["model_name"], gate["alias"]).version
    except Exception:
        previous = None
    client.set_registered_model_alias(gate["model_name"], gate["alias"], args.version)
    # Leave a trace on the version, like the gate does: who/why, auditable in the UI.
    client.set_model_version_tag(gate["model_name"], args.version, "set_champion_reason", args.reason)
    print(f"{gate['alias']}: v{previous} -> v{args.version} ({args.reason})")


if __name__ == "__main__":
    main()
