import json
import logging

import joblib
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from churn.config import artifact_dir, model_name, tracking_uri

logger = logging.getLogger(__name__)


def current_production():
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient().get_model_version_by_alias(model_name, "production")


def registered_aliases():
    mlflow.set_tracking_uri(tracking_uri)
    try:
        registered = MlflowClient().get_registered_model(model_name)
    except MlflowException as e:
        if e.error_code == "RESOURCE_DOES_NOT_EXIST":
            return {}
        raise
    return {alias: str(version) for alias, version in registered.aliases.items()}


def production_version():
    return registered_aliases().get("production")


def rollback():
    aliases = registered_aliases()
    previous_ver = aliases.get("archived")
    current_ver = aliases.get("production")
    if previous_ver is None:
        raise RuntimeError("No archived version to roll back to")

    client = MlflowClient()
    client.set_registered_model_alias(model_name, "production", previous_ver)

    if current_ver is not None:
        try:
            client.set_registered_model_alias(model_name, "archived", current_ver)
        except MlflowException as e:
            logger.warning("Rolled back to version %s but alias archived was not moved to %s: %s", previous_ver, current_ver, e)
    return previous_ver


def load_production():
    version = current_production().version
    version_dir = artifact_dir / "versions" / f"v{version}"

    model = joblib.load(version_dir / "churn_model.pkl")
    scaler = joblib.load(version_dir / "scaler.pkl")

    with open(version_dir / "baseline.json", "r") as f:
        baseline = json.load(f)

    with open(version_dir / "prediction_baseline.json", "r") as f:
        prediction_baseline = json.load(f)

    with open(version_dir / "metadata.json", "r") as f:
        metadata = json.load(f)

    return {
        "version_dir": version_dir,
        "version": version,
        "model": model,
        "scaler": scaler,
        "feature_names": metadata["feature_names"],
        "baseline": baseline,
        "prediction_baseline": prediction_baseline,
        "metadata": metadata,
    }
