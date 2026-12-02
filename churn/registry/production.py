import json

import joblib
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from churn.config import artifact_dir, model_name, tracking_uri


def current_production():
    mlflow.set_tracking_uri(tracking_uri)
    return MlflowClient().get_model_version_by_alias(model_name, "production")


def rollback():
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    try:
        previous_ver = client.get_model_version_by_alias(model_name, "archived").version
    except MlflowException:
        raise RuntimeError("No archived version to roll back to")

    client.set_registered_model_alias(model_name, "archived", current_production().version)
    client.set_registered_model_alias(model_name, "production", previous_ver)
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
