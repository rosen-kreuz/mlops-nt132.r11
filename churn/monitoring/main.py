from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

from prometheus_client import (Gauge, generate_latest, CONTENT_TYPE_LATEST)
from churn.registry.production import load_production, current_production
from churn.monitoring.drift import detect_data_drift, detect_prediction_drift, detect_performance_drift, combine_drift

performance_metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
def reload_production_artifacts():
    global artifacts, baseline
    try:
        artifacts = load_production()
        baseline  = artifacts["baseline"]
    except Exception as e:
        print(f"No production model loaded: {e}")
        artifacts, baseline = None, None

reload_production_artifacts()

def sync_if_needed():
    try:
        current = current_production().version
    except Exception:
        if artifacts is None:
            reload_production_artifacts()
        return
    if artifacts is None or current != artifacts["version"]:
        reload_production_artifacts()

app = FastAPI(title="Customer Churn Drift Monitor", version=str(artifacts["version"]) if artifacts is not None else "none")

feature_gauges, feature_drift_risk, feature_weight = {}, {}, {}

def ensure_feature_gauges(feature):
    if feature in feature_gauges:
        return
    name = feature.lower().replace(' ', '_')
    feature_gauges[feature] = Gauge(f"psi_{name}", f"PSI for {feature}")
    feature_drift_risk[feature] = Gauge(f"drift_risk_{name}", f"Drift risk for {feature}")
    feature_weight[feature] = Gauge(f"weight_{name}", f"Feature weight for {feature}")

overall_data_drift = Gauge("overall_data_drift", "Overall Data Drift Score")

prediction_drift_psi = Gauge("prediction_drift_psi", "PSI of predicted probability vs training pipeline")
prediction_positive_rate = Gauge("prediction_positive_rate", "Predicted churn rate in production")
prediction_positive_rate_shift = Gauge("prediction_positive_rate_shift", "Predicted churn rate minus baseline")

model_performance      = Gauge("model_performance", "Live metric computed from feedback labels", ["metric"])
model_performance_drop = Gauge("model_performance_drop", "Baseline metric minus live metric", ["metric"])
model_f1_drop          = Gauge("model_f1_drop", "Baseline F1 minus live F1")
model_labeled_samples  = Gauge("model_labeled_samples", "Labeled samples used for performance drift")

overall_drift_score = Gauge("overall_drift_score", "Weighted drift score across data, prediction and performance")

drift_risk_level = Gauge("drift_risk_level", "Drift risk level (-1=not enough data, 0=low, 1=medium, 2=high)", ["drift_type"])

def calculate_data_drift():
    report = detect_data_drift(baseline, artifacts["version"])
    if report["status"] != "ok":
        for feature in feature_gauges:
            feature_gauges[feature].set(float("nan"))
            feature_drift_risk[feature].set(float("nan"))
            feature_weight[feature].set(float("nan"))
        overall_data_drift.set(float("nan"))
        drift_risk_level.labels("data").set(-1)
        return report

    for feature, item in report["features_psi"].items():
        ensure_feature_gauges(feature)
        feature_gauges[feature].set(item["psi"])
        feature_drift_risk[feature].set(item["risk"])
        feature_weight[feature].set(item["weight"])
    overall_data_drift.set(report["overall_data_drift"])
    drift_risk_level.labels("data").set(report["risk"])
    return report

def calculate_prediction_drift():
    report = detect_prediction_drift(artifacts["prediction_baseline"], artifacts["version"])
    if report["status"] != "ok":
        prediction_drift_psi.set(float("nan"))
        prediction_positive_rate.set(float("nan"))
        prediction_positive_rate_shift.set(float("nan"))
        drift_risk_level.labels("prediction_psi").set(-1)
        drift_risk_level.labels("prediction_shift").set(-1)
        return report

    prediction_drift_psi.set(report["psi"])
    prediction_positive_rate.set(report["positive_rate"])
    prediction_positive_rate_shift.set(report["positive_rate_shift"])
    drift_risk_level.labels("prediction_psi").set(report["psi_risk"])
    drift_risk_level.labels("prediction_shift").set(report["shift_risk"])
    return report

def calculate_performance_drift():
    report = detect_performance_drift(artifacts["metadata"]["metrics"], artifacts["version"])
    if report["status"] != "ok":
        for name in performance_metrics:
            model_performance.labels(name).set(float("nan"))
            model_performance_drop.labels(name).set(float("nan"))
        model_f1_drop.set(float("nan"))
        model_labeled_samples.set(float("nan"))
        drift_risk_level.labels(drift_type="performance").set(-1)
        return report

    for name in performance_metrics:
        model_performance.labels(name).set(report["current_metrics"].get(name))
        model_performance_drop.labels(name).set(report["metric_drops"].get(name))
    model_f1_drop.set(report["f1_drop"])
    model_labeled_samples.set(report["labeled_samples"])
    drift_risk_level.labels(drift_type="performance").set(report["risk"])
    return report

def calculate_overall_drift(data_report, prediction_report, performance_report):
    report = combine_drift(data_report, prediction_report, performance_report)
    if report["status"] != "ok":
        overall_drift_score.set(float("nan"))
        drift_risk_level.labels(drift_type="overall").set(-1)
        return report

    overall_drift_score.set(report["score"])
    drift_risk_level.labels(drift_type="overall").set(report["risk"])
    return report

@app.get("/health")
def health():
    sync_if_needed()
    if artifacts is None:
        raise HTTPException(503, "Model is not loaded")
    return {
        "status": "healthy", "version": artifacts["version"]}

@app.get("/metrics")
def metrics():
    sync_if_needed()

    if artifacts is not None:
        calculate_overall_drift(
            calculate_data_drift(),
            calculate_prediction_drift(),
            calculate_performance_drift(),
        )

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/admin/reload-production")
def reload_production():
    try:
        reload_production_artifacts()
        if artifacts is None:
            raise RuntimeError("No production model available")
        return {"status": "success", "version": artifacts["version"]}
    except Exception as e:
        raise HTTPException(503, str(e))
