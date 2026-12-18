import argparse
import os
import sys

import mlflow
import requests
from mlflow.tracking import MlflowClient

from churn.config import model_name, tracking_uri
from churn.registry.production import candidate_version
from churn.registry.promote import promote_model
from churn.training.status import update_status

SERVICES = {
    "api": os.getenv("API_URL", "http://api:8000"),
    "monitor": os.getenv("MONITOR_URL", "http://monitor:8001"),
}


def reload_services():
    failed = []
    for name, url in SERVICES.items():
        try:
            response = requests.post(f"{url}/admin/reload-production", timeout=30)
            response.raise_for_status()
            print(f"{name} reloaded: version {response.json()['version']}")
        except requests.RequestException as e:
            failed.append(name)
            print(f"{name} not reloaded: {e}")
    return failed


def record_decision(version, decision):
    mlflow.set_tracking_uri(tracking_uri)
    MlflowClient().set_model_version_tag(model_name, version, "approval", decision)
    update_status(version, decision)


def approve():
    version = candidate_version()
    if version is None:
        print("No model is waiting for approval.")
        return 1

    promote_model(version)
    print(f"Version {version} is now in production.")
    record_decision(version, "approved")

    if reload_services():
        print("Some services still run the old model. Call POST /admin/reload-production on them.")
        return 1
    return 0


def reject():
    version = candidate_version()
    if version is None:
        print("No model is waiting for approval.")
        return 1

    mlflow.set_tracking_uri(tracking_uri)
    MlflowClient().delete_registered_model_alias(model_name, "candidate")
    record_decision(version, "rejected")
    print(f"Version {version} rejected, production model unchanged.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reject", action="store_true", help="reject the waiting model instead of deploying it")
    sys.exit(reject() if parser.parse_args().reject else approve())
