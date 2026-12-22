from churn.config import (model_name, tracking_uri)
from churn.registry.production import NO_PRODUCTION

import mlflow
from mlflow.tracking import MlflowClient


def model_registry(uri, metrics):
    mlflow.set_tracking_uri(tracking_uri)
    registered = mlflow.register_model(model_uri=uri, name = model_name)

    for key, value in metrics.items():
        MlflowClient().set_model_version_tag(model_name, registered.version, key, value)
    return registered.version


def mark_waiting(version, algorithm, compared_with, f1):
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    tags = {
        "algorithm": algorithm,
        "compared_with": compared_with or NO_PRODUCTION,
        "valid_f1": f1["new_valid"],
        "test_f1": f1["new_test"],
        "production_valid_f1": f1["old_valid"],
        # Last, so a version is never listed with missing details
        "approval": "waiting",
    }
    for key, value in tags.items():
        if value is not None:
            client.set_model_version_tag(model_name, version, key, value)
