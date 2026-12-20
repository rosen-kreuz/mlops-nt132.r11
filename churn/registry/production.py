import json
import logging

import joblib
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from churn.config import artifact_dir, model_name, tracking_uri
from churn.training.status import update_status

logger = logging.getLogger(__name__)

NO_PRODUCTION = "none"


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


def pending_reviews(client):
    query = f"name='{model_name}'"
    page = client.search_model_versions(query)
    while True:
        yield from (v for v in page if v.tags.get("approval") == "waiting")
        token = getattr(page, "token", None)
        if not token:
            return
        page = client.search_model_versions(query, page_token=token)


def waiting_versions():
    # Several versions can wait at once. Each one passed validation against a
    # specific production model, so it only counts while that model is in use.
    production = production_version() or NO_PRODUCTION
    waiting = [
        v for v in pending_reviews(MlflowClient())
        if v.tags.get("compared_with") == production
    ]
    return sorted(waiting, key=lambda v: int(v.version), reverse=True)


def ensure_loadable(version):
    # Use the same loader as both services before touching either alias.
    try:
        load_version(version)
    except Exception as exc:
        raise RuntimeError(f"Cannot load artifacts for version {version}: {exc}") from exc


def rollback():
    aliases = registered_aliases()
    previous_ver = aliases.get("archived")
    current_ver = aliases.get("production")
    if previous_ver is None:
        raise RuntimeError("No archived version to roll back to")
    if previous_ver == current_ver:
        raise RuntimeError(f"Production and archived both point to version {current_ver}, no earlier version to roll back to")

    ensure_loadable(previous_ver)
    client = MlflowClient()
    reviews = list(pending_reviews(client))
    # An earlier partial failure may have left old tags behind. Never revive
    # a stale review when its original production alias returns.
    for item in reviews:
        if item.tags.get("compared_with") == previous_ver:
            client.set_model_version_tag(model_name, item.version, "approval", "expired")
            update_status(item.version, "expired")
    client.set_registered_model_alias(model_name, "production", previous_ver)

    warning = None
    if current_ver is not None:
        try:
            client.set_registered_model_alias(model_name, "archived", current_ver)
        except MlflowException as e:
            warning = f"Alias archived was not moved to version {current_ver}: {e}"
            logger.warning("Rolled back to version %s. %s", previous_ver, warning)
    for item in reviews:
        if item.tags.get("compared_with") == current_ver:
            try:
                client.set_model_version_tag(model_name, item.version, "approval", "expired")
                update_status(item.version, "expired")
            except Exception as exc:
                # Production has changed. Still reload the serving process.
                message = f"Could not record expiration of version {item.version}: {exc}"
                logger.warning(message)
                warning = f"{warning}. {message}" if warning else message
    return previous_ver, warning


def load_production():
    return load_version(current_production().version)


def load_version(version):
    version_dir = artifact_dir / "versions" / f"v{version}"

    model = joblib.load(version_dir / "churn_model.pkl")
    scaler = joblib.load(version_dir / "scaler.pkl")

    with open(version_dir / "baseline.json", "r") as f:
        baseline = json.load(f)

    with open(version_dir / "prediction_baseline.json", "r") as f:
        prediction_baseline = json.load(f)

    with open(version_dir / "metadata.json", "r") as f:
        metadata = json.load(f)

    features = metadata["feature_names"]
    if str(metadata["version"]) != str(version):
        raise ValueError("Metadata version does not match registry version")
    if not features or list(scaler.feature_names_in_) != features or model.n_features_in_ != len(features):
        raise ValueError("Model and scaler do not match feature metadata")
    if set(baseline) != set(features) or "psi" not in prediction_baseline:
        raise ValueError("Incomplete monitoring baselines")

    return {
        "version_dir": version_dir,
        "version": version,
        "model": model,
        "scaler": scaler,
        "feature_names": features,
        "baseline": baseline,
        "prediction_baseline": prediction_baseline,
        "metadata": metadata,
    }
