from churn.config import (model_name, tracking_uri)

import mlflow
from mlflow.tracking import MlflowClient


def model_registry(uri, metrics):
    mlflow.set_tracking_uri(tracking_uri)
    registered = mlflow.register_model(model_uri=uri, name = model_name)

    for key, value in metrics.items():
        MlflowClient().set_model_version_tag(model_name, registered.version, key, value)
    return registered.version


def set_candidate(version):
    mlflow.set_tracking_uri(tracking_uri)
    MlflowClient().set_registered_model_alias(model_name, "candidate", version)
