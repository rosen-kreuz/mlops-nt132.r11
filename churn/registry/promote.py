import mlflow
from mlflow.tracking import MlflowClient

from churn.config import model_name, tracking_uri
from churn.registry.production import registered_aliases


def promote_model(new_version):
    aliases = registered_aliases()
    old_version = aliases.get("production")

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    if old_version is not None:
        client.set_registered_model_alias(model_name, "archived", old_version)
    try:
        client.set_registered_model_alias(model_name, "production", new_version)
    except mlflow.exceptions.MlflowException:
        # The second write may fail (or time out after committing). Only undo
        # our archive change if the server still reports the original model.
        if old_version is not None:
            current = registered_aliases()
            if current.get("production") == old_version and current.get("archived") == old_version:
                if "archived" in aliases:
                    client.set_registered_model_alias(model_name, "archived", aliases["archived"])
                else:
                    client.delete_registered_model_alias(model_name, "archived")
        raise
