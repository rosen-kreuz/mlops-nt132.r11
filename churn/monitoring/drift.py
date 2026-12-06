import os
import numpy as np
import pandas as pd

from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

from churn.config import (production_logs, prediction_logs, feedback_logs, drift_weights)

psi_eps = 1e-4

thresholds = {
    "psi": {"warn": 0.10, "crit": 0.25},
    "f1_drop": {"warn": 0.03, "crit": 0.05},
    "positive_rate_shift": {"warn": 0.03, "crit": 0.05},
    "overall": {"warn": 0.4, "crit": 0.7},
}

def classify_risk(value, metric):
    cfg = thresholds[metric]

    if value >= cfg["crit"]: return 2
    if value >= cfg["warn"]: return 1
    return 0

def actual_distribution(column, psi_spec):
    if psi_spec["type"] == "numeric":
        idx = np.searchsorted(psi_spec["values"], column, side="right")
        counts = np.bincount(idx, minlength=len(psi_spec["expected"]))
    else:
        counts = np.array([(column == v).sum() for v in psi_spec["values"]])
        counts = np.append(counts, len(column) - counts.sum())
    return counts / len(column)

def calculate_psi(expected, actual):
    e = np.clip(expected, psi_eps, None)
    a = np.clip(actual, psi_eps, None)
    e /= e.sum()
    a /= a.sum()
    return float(np.sum((a - e) * np.log(a / e)))

def read_csv(path):
    if not os.path.isfile(path): return None
    return pd.read_csv(path)

def detect_data_drift(baseline, version):
    logs = read_csv(production_logs)
    if logs is None: return {"status": "no_data", "message": "No production logs "}
    logs = logs[logs["version"].astype(str) == str(version)].tail(500)
    if len(logs) < 100: return {"status": "insufficient_data", "message": "Not enough sample", "sample": len(logs)}

    weights, features_psi, psi_values, weighted_psi_sum ={}, {}, [], 0.0
    for feature, stats in baseline.items():
        weights[feature] = stats["weight"]
    for feature, stats in baseline.items():
        actual = actual_distribution(logs[feature], stats["psi"])
        psi    = calculate_psi(stats["psi"]["expected"], actual)
        psi_values.append(psi)
        weighted_psi_sum += weights[feature] * psi
        features_psi[feature] = {
            "psi": round(psi, 4),
            "weight": weights[feature],
            "risk" : classify_risk(psi, "psi")
        }

    return {
        "status": "ok",
        "sample": len(logs),
        "features_psi": features_psi,
        "overall_data_drift": round(float(weighted_psi_sum), 4),
        "risk": classify_risk(weighted_psi_sum, "psi")
    }

def detect_prediction_drift(prediction_baseline, version):
    logs = read_csv(prediction_logs)
    if logs is None: return {"status": "no_data", "message": "No prediction logs "}
    logs = logs[logs["version"].astype(str) == str(version)].tail(500)
    if len(logs) < 100: return {"status": "insufficient_data", "message": "Not enough sample", "sample": len(logs)}

    psi = calculate_psi(prediction_baseline["psi"]["expected"],actual_distribution(logs["probability"], prediction_baseline["psi"]))
    positive_rate = float(logs["prediction"].mean())
    positive_rate_shift = positive_rate - prediction_baseline["positive_rate"]

    return {
        "status": "ok",
        "sample": len(logs),
        "psi": psi,
        "positive_rate": positive_rate,
        "baseline_positive_rate": prediction_baseline["positive_rate"],
        "positive_rate_shift": positive_rate_shift,
        "mean_probability": logs["probability"].mean(),
        "baseline_mean_probability": prediction_baseline["mean_prob"],
        "psi_risk": classify_risk(psi, "psi"),
        "shift_risk": classify_risk(abs(positive_rate_shift), "positive_rate_shift")
    }

def detect_performance_drift(baseline_metrics, version):
    preds = read_csv(prediction_logs)
    fbs   = read_csv(feedback_logs)
    if preds is None or fbs is None or fbs.empty: return {"status": "no_data", "message": "No feedback"}

    fbs = fbs.drop_duplicates("prediction_id", keep="last")
    merged = preds.merge(fbs[["prediction_id", "actual"]], on="prediction_id")
    merged = merged[merged["version"].astype(str) == str(version)].tail(500)
    if len(merged) < 100: return {"status": "insufficient_data", "message": "Not enough sample", "sample": len(merged)}
    if merged["actual"].nunique() < 2: return {"status": "insufficient_data", "message": "Feedback has only one class", "sample": len(merged)}

    metrics = {
        "accuracy":  round(accuracy_score(merged["actual"], merged["prediction"]), 4),
        "precision": round(precision_score(merged["actual"], merged["prediction"]), 4),
        "recall":  round(recall_score(merged["actual"], merged["prediction"]), 4),
        "f1_score":  round(f1_score(merged["actual"], merged["prediction"]), 4),
        "roc_auc":  round(roc_auc_score(merged["actual"], merged["probability"]), 4)
    }

    drops = {}
    for metric, value in metrics.items():
        drops[metric] = round(baseline_metrics[metric] - value, 4)
    f1_drop = max(drops["f1_score"], 0.0)

    return{
        "status": "ok",
        "labeled_samples": len(merged),
        "current_metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "metric_drops": drops,
        "f1_drop": f1_drop,
        "risk": classify_risk(f1_drop, "f1_drop")
    }

def normalize(value, metric):
    return min(max(value, 0.0) / thresholds[metric]["crit"], 1.0)

def combine_drift(data_report, prediction_report, performance_report):
    scores = {}
    if data_report["status"] == "ok":
        scores["data"] = normalize(data_report["overall_data_drift"], "psi")
    if prediction_report["status"] == "ok":
        scores["prediction"] = max(
            normalize(prediction_report["psi"], "psi"),
            normalize(abs(prediction_report["positive_rate_shift"]), "positive_rate_shift"),
        )
    if performance_report["status"] == "ok":
        scores["performance"] = normalize(performance_report["f1_drop"], "f1_drop")
    if not scores:
        return {"status": "insufficient_data"}

    total_weight = sum(drift_weights[name] for name in scores)
    score = sum(drift_weights[name] * value for name, value in scores.items()) / total_weight

    return {
        "status": "ok",
        "components": {name: round(value, 4) for name, value in scores.items()},
        "score": round(score, 4),
        "risk": classify_risk(score, "overall")
    }
