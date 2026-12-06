import mlflow
from mlflow.tracking import MlflowClient

from churn.config import model_name, tracking_uri
from churn.registry.production import production_version


def promote_model(new_version):
    old_version = production_version()

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    if old_version is not None:
        client.delete_registered_model_alias(model_name, "production")
        client.set_registered_model_alias(model_name, "archived", old_version)

    client.delete_registered_model_alias(model_name, "candidate")
    client.set_registered_model_alias(model_name, "production", new_version)
