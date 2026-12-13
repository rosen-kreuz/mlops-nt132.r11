import logging

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from churn.config import model_name, tracking_uri
from churn.registry.production import production_version

logger = logging.getLogger(__name__)


def promote_model(new_version):
    old_version = production_version()

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    if old_version is not None:
        client.set_registered_model_alias(model_name, "archived", old_version)
    client.set_registered_model_alias(model_name, "production", new_version)

    try:
        client.delete_registered_model_alias(model_name, "candidate")
    except MlflowException as e:
        logger.warning("Version %s is in production but alias candidate was not removed: %s", new_version, e)
