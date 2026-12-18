import argparse
import os
import sys

import mlflow
import requests
from filelock import Timeout
from mlflow.tracking import MlflowClient

from churn.config import model_name, tracking_uri
from churn.registry.production import candidate_version, ensure_loadable
from churn.registry.promote import promote_model
from churn.training.status import decision_lock, read_status, update_status

SERVICES = {
    "api": os.getenv("API_URL", "http://api:8000"),
    "monitor": os.getenv("MONITOR_URL", "http://monitor:8001"),
}


def reload_services(version):
    failed = []
    for name, url in SERVICES.items():
        try:
            response = requests.post(f"{url}/admin/reload-production", timeout=30)
            response.raise_for_status()
            loaded = response.json()["version"]
            if str(loaded) != str(version):
                raise ValueError(f"expected version {version}, got {loaded}")
            print(f"{name} reloaded: version {loaded}")
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            failed.append(name)
            print(f"{name} not reloaded: {e}")
    return failed


def record_decision(version, decision):
    try:
        mlflow.set_tracking_uri(tracking_uri)
        MlflowClient().set_model_version_tag(model_name, version, "approval", decision)
    finally:
        update_status(version, decision)


def decide(version, *, reject=False):
    try:
        with decision_lock().acquire(timeout=0):
            return _decide_locked(str(version), reject)
    except Timeout:
        print("Training or another decision is in progress. Check the version again afterwards.")
        return 1


def _decide_locked(version, reject):
    current = candidate_version()
    if current is None or current != version:
        print(f"Expected candidate {version}, found {current}. No changes made.")
        return 1

    if reject:
        mlflow.set_tracking_uri(tracking_uri)
        MlflowClient().delete_registered_model_alias(model_name, "candidate")
        decision = "rejected"
        print(f"Version {version} rejected, production model unchanged.")
    else:
        record = read_status() or {}
        if record.get("status") != "waiting" or record.get("version") != version:
            print(f"No matching validation result for version {version}. No changes made.")
            return 1
        try:
            ensure_loadable(version)
        except RuntimeError as exc:
            print(f"{exc}. No changes made.")
            return 1
        promote_model(version)
        decision = "approved"
        print(f"Version {version} is now in production.")

    # The alias change is committed. Metadata failures must not skip reload.
    result = 0
    try:
        record_decision(version, decision)
    except Exception as exc:
        print(f"Version {version} {decision}, but recording the decision failed: {exc}")
        result = 1

    if not reject:
        failed = reload_services(version)
        if failed:
            print(f"Call POST /admin/reload-production on: {', '.join(failed)}")
            result = 1
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=int, required=True, help="candidate version reviewed in Grafana")
    parser.add_argument("--reject", action="store_true", help="reject the waiting model instead of deploying it")
    args = parser.parse_args(argv)
    return decide(args.version, reject=args.reject)


if __name__ == "__main__":
    sys.exit(main())
