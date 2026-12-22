from fastapi import Depends, FastAPI, HTTPException
from churn.admin import require_admin
from fastapi.responses import Response

from prometheus_client import (Gauge, generate_latest, CONTENT_TYPE_LATEST)
from churn.registry.production import load_production, production_version, waiting_versions
from churn.monitoring.drift import detect_data_drift, detect_prediction_drift, detect_performance_drift, overall_risk
from churn.training.status import read_status

performance_metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
artifacts, baseline = None, None

def reload_production_artifacts():
    global artifacts, baseline
    try:
        artifacts = load_production()
        baseline  = artifacts["baseline"]
        return True
    except Exception as e:
        print(f"Cannot load production model: {e}")
        return False

reload_production_artifacts()

def sync_if_needed():
    """Report registry availability separately from a missing production alias."""
    try:
        current = production_version()
    except Exception:
        return False
    if current is not None and (artifacts is None or current != artifacts["version"]):
        reload_production_artifacts()
    return True

app = FastAPI(title="Customer Churn Drift Monitor", version=str(artifacts["version"]) if artifacts is not None else "none")

feature_gauges, feature_p_value, feature_drift_risk, feature_weight = {}, {}, {}, {}

def ensure_feature_gauges(feature):
    if feature in feature_gauges:
        return
    name = feature.lower().replace(' ', '_')
    feature_gauges[feature] = Gauge(f"psi_{name}", f"PSI for {feature}")
    feature_p_value[feature] = Gauge(f"p_value_{name}", f"Chi-square p-value for {feature}")
    feature_drift_risk[feature] = Gauge(f"drift_risk_{name}", f"Drift risk for {feature}")
    feature_weight[feature] = Gauge(f"weight_{name}", f"Feature weight for {feature}")

data_drift_features = Gauge("data_drift_features", "Number of features with high drift risk")
loaded_version = Gauge("churn_monitor_loaded_version", "Loaded production version, or zero before deployment")
loaded_version.set_function(lambda: int(artifacts["version"]) if artifacts else 0)

prediction_drift_psi = Gauge("prediction_drift_psi", "PSI of predicted probability vs training pipeline")
prediction_positive_rate = Gauge("prediction_positive_rate", "Predicted churn rate in production")
prediction_positive_rate_shift = Gauge("prediction_positive_rate_shift", "Predicted churn rate minus baseline")
prediction_positive_rate_z = Gauge("prediction_positive_rate_z", "Predicted churn rate shift in standard deviations")

model_performance      = Gauge("model_performance", "Live metric computed from feedback labels", ["metric"])
model_performance_drop = Gauge("model_performance_drop", "Baseline metric minus live metric", ["metric"])
model_error_rate       = Gauge("model_error_rate", "Share of wrong predictions according to feedback")
model_error_rate_baseline = Gauge("model_error_rate_baseline", "Share of wrong predictions at training time")
model_error_rate_z     = Gauge("model_error_rate_z", "Error rate increase in standard deviations")
model_labeled_samples  = Gauge("model_labeled_samples", "Labeled samples used for performance drift")

drift_risk_level = Gauge("drift_risk_level", "Drift risk level (-1=not enough data, 0=low, 1=medium, 2=high)", ["drift_type"])
for drift_type in ("overall", "data", "prediction_psi", "prediction_shift", "performance"):
    drift_risk_level.labels(drift_type).set(-1)

training_statuses = ["running", "waiting", "approved", "kept", "rejected", "failed", "expired"]
training_state   = Gauge("training_state", "Latest training result (" + ", ".join(f"{i}={name}" for i, name in enumerate(training_statuses)) + ")")
training_updated = Gauge("training_updated_timestamp_seconds", "Time of the latest training result")
training_f1      = Gauge("training_f1", "F1 of the old and new model in the latest training", ["model", "dataset"])
waiting_models   = Gauge("models_waiting_approval", "Number of model versions waiting for approval")
waiting_f1       = Gauge("waiting_model_f1", "F1 of each version waiting for approval", ["version", "algorithm", "dataset"])
waiting_gain     = Gauge("waiting_model_f1_gain", "Validation F1 gain over the production model", ["version", "algorithm"])
waiting_created  = Gauge("waiting_model_created_timestamp_seconds", "Registration time of each version waiting for approval", ["version", "algorithm"])
training_info    = Gauge("training_info", "Details of the latest training", ["version", "algorithm", "reason"])

def update_waiting_models(registry_available=True):
    for gauge in (waiting_f1, waiting_gain, waiting_created):
        gauge.clear()
    # A second DNS timeout in the same scrape can exceed Prometheus's 5s budget.
    if not registry_available:
        waiting_models.set(float("nan"))
        return
    try:
        waiting = waiting_versions()
    except Exception as e:
        print(f"Cannot read the versions waiting for approval: {e}")
        waiting_models.set(float("nan"))
        return

    waiting_models.set(len(waiting))
    for item in waiting:
        try:
            labels = (str(item.version), item.tags["algorithm"])
            valid_f1 = float(item.tags["valid_f1"])
            test_f1 = float(item.tags["test_f1"])
            old_f1 = float(item.tags["production_valid_f1"]) if "production_valid_f1" in item.tags else None
        except (KeyError, ValueError, TypeError) as exc:
            print(f"Invalid review metadata for version {item.version}: {exc}")
            waiting_models.set(float("nan"))
            continue
        waiting_f1.labels(*labels, "valid").set(valid_f1)
        waiting_f1.labels(*labels, "test").set(test_f1)
        waiting_created.labels(*labels).set(item.creation_timestamp / 1000)
        # The first deployment has no production model to compare with
        if old_f1 is not None:
            waiting_gain.labels(*labels).set(valid_f1 - old_f1)

def update_training_status():
    training_info.clear()
    training_f1.clear()
    record = read_status()
    if record is None:
        training_state.set(float("nan"))
        training_updated.set(float("nan"))
        return

    training_state.set(training_statuses.index(record["status"]))
    training_updated.set(record["updated_at"])
    training_info.labels(record.get("version", ""), record.get("algorithm", ""), record.get("reason", "")).set(1)
    for name, value in record.get("f1", {}).items():
        if value is not None:
            training_f1.labels(*name.split("_")).set(value)

def calculate_data_drift():
    report = detect_data_drift(baseline, artifacts["version"])
    if report["status"] != "ok":
        for feature in feature_gauges:
            feature_gauges[feature].set(float("nan"))
            feature_p_value[feature].set(float("nan"))
            feature_drift_risk[feature].set(float("nan"))
            feature_weight[feature].set(float("nan"))
        data_drift_features.set(float("nan"))
        drift_risk_level.labels("data").set(-1)
        return report

    for feature, item in report["features"].items():
        ensure_feature_gauges(feature)
        feature_gauges[feature].set(item["psi"])
        feature_p_value[feature].set(item["p_value"])
        feature_drift_risk[feature].set(item["risk"])
        feature_weight[feature].set(item["weight"])
    data_drift_features.set(len(report["drifted_features"]))
    drift_risk_level.labels("data").set(report["risk"])
    return report

def calculate_prediction_drift():
    report = detect_prediction_drift(artifacts["prediction_baseline"], artifacts["version"])
    if report["status"] != "ok":
        prediction_drift_psi.set(float("nan"))
        prediction_positive_rate.set(float("nan"))
        prediction_positive_rate_shift.set(float("nan"))
        prediction_positive_rate_z.set(float("nan"))
        drift_risk_level.labels("prediction_psi").set(-1)
        drift_risk_level.labels("prediction_shift").set(-1)
        return report

    prediction_drift_psi.set(report["psi"])
    prediction_positive_rate.set(report["positive_rate"])
    prediction_positive_rate_shift.set(report["positive_rate_shift"])
    prediction_positive_rate_z.set(report["shift_z"])
    drift_risk_level.labels("prediction_psi").set(report["psi_risk"])
    drift_risk_level.labels("prediction_shift").set(report["shift_risk"])
    return report

def calculate_performance_drift():
    report = detect_performance_drift(artifacts["metadata"]["metrics"], artifacts["version"])
    if report["status"] != "ok":
        for name in performance_metrics:
            model_performance.labels(name).set(float("nan"))
            model_performance_drop.labels(name).set(float("nan"))
        model_error_rate.set(float("nan"))
        model_error_rate_baseline.set(float("nan"))
        model_error_rate_z.set(float("nan"))
        model_labeled_samples.set(float("nan"))
        drift_risk_level.labels(drift_type="performance").set(-1)
        return report

    for name in performance_metrics:
        model_performance.labels(name).set(report["current_metrics"].get(name))
        model_performance_drop.labels(name).set(report["metric_drops"].get(name))
    model_error_rate.set(report["error_rate"])
    model_error_rate_baseline.set(report["baseline_error_rate"])
    model_error_rate_z.set(report["error_z"])
    model_labeled_samples.set(report["labeled_samples"])
    drift_risk_level.labels(drift_type="performance").set(report["risk"])
    return report

def calculate_overall_drift(data_report, prediction_report, performance_report):
    risk = overall_risk(data_report, prediction_report, performance_report)
    drift_risk_level.labels(drift_type="overall").set(risk)
    return risk

@app.get("/health")
def health():
    sync_if_needed()
    if artifacts is None:
        raise HTTPException(503, "Model is not loaded")
    return {
        "status": "healthy", "version": artifacts["version"]}

@app.get("/metrics")
def metrics():
    registry_available = sync_if_needed()
    update_training_status()
    update_waiting_models(registry_available)

    if artifacts is not None:
        calculate_overall_drift(
            calculate_data_drift(),
            calculate_prediction_drift(),
            calculate_performance_drift(),
        )

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/admin/reload-production", dependencies=[Depends(require_admin)])
def reload_production():
    if not reload_production_artifacts():
        raise HTTPException(503, "Cannot load production model")
    return {"status": "success", "version": artifacts["version"]}
