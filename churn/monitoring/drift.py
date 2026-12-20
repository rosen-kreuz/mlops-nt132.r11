import os
import numpy as np
import pandas as pd

from scipy.stats import binomtest, chi2
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

from churn.config import (production_logs, prediction_logs, feedback_logs)
from churn.logs import log_lock

psi_eps = 1e-4

# Compare the latest window only, and only once it is full
window_size = 500
min_samples = 500

thresholds = {
    # Lewis (1994)
    "psi": {"warn": 0.10, "crit": 0.25},
    # Standard deviations from the baseline rate, levels from DDM (Gama et al., 2004)
    "z_score": {"warn": 2.0, "crit": 3.0},
}

# Two-sided significance of 2 and 3 standard deviations, split over the features (Bonferroni)
p_value_levels = {"warn": 0.05, "crit": 0.0027}
min_expected_count = 5

def classify_risk(value, metric):
    cfg = thresholds[metric]

    if value >= cfg["crit"]: return 2
    if value >= cfg["warn"]: return 1
    return 0

def classify_p_value(p_value, tests):
    if p_value < p_value_levels["crit"] / tests: return 2
    if p_value < p_value_levels["warn"] / tests: return 1
    return 0

def rate_z_score(rate, baseline_rate, samples):
    sigma = np.sqrt(baseline_rate * (1 - baseline_rate) / samples)
    if sigma == 0: return 0.0 if rate == baseline_rate else float(np.copysign(np.inf, rate - baseline_rate))
    return float((rate - baseline_rate) / sigma)

def chi_square_p_value(expected, actual, samples):
    expected = np.asarray(expected, float)
    actual_counts = np.asarray(actual, float) * samples

    # A new category must not cancel a drop in an existing category. Ignore
    # isolated unknowns, but a populated bin with zero null mass is impossible.
    known = expected > 0
    unseen = int(round(actual_counts[~known].sum()))
    if unseen >= min_expected_count:
        return 0.0
    expected = expected[known]
    actual_counts = actual_counts[known]
    n = samples - unseen
    if not n:
        return 1.0
    probs = expected / expected.sum()
    rare = probs * n < min_expected_count
    # Pooling a rare bin with a common one can hide a complete shift.
    # Test each rare count against its exact binomial marginal instead.
    p_values = [
        binomtest(int(round(count)), n, float(prob)).pvalue
        for count, prob in zip(actual_counts[rare], probs[rare])
    ]
    common = actual_counts[~rare]
    if len(common) >= 2 and common.sum() > 0:
        reference = probs[~rare]
        counts = reference / reference.sum() * common.sum()
        statistic = ((common - counts) ** 2 / counts).sum()
        p_values.append(float(chi2.sf(statistic, len(common) - 1)))

    # Correct within this feature before the existing across-feature correction.
    return min(1.0, len(p_values) * min(p_values)) if p_values else 1.0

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
    if not os.path.isfile(path):
        return None
    with log_lock(path):
        return pd.read_csv(path)

def detect_data_drift(baseline, version):
    logs = read_csv(production_logs)
    if logs is None: return {"status": "no_data", "message": "No production logs "}
    logs = logs[logs["version"].astype(str) == str(version)].tail(window_size)
    if len(logs) < min_samples: return {"status": "insufficient_data", "message": "Not enough sample", "sample": len(logs)}

    features = {}
    for feature, stats in baseline.items():
        expected = stats["psi"]["expected"]
        actual   = actual_distribution(logs[feature], stats["psi"])
        p_value  = chi_square_p_value(expected, actual, len(logs))
        features[feature] = {
            "psi": round(calculate_psi(expected, actual), 4),
            "p_value": p_value,
            "weight": stats["weight"],
            "risk" : classify_p_value(p_value, len(baseline))
        }

    return {
        "status": "ok",
        "sample": len(logs),
        "features": features,
        "drifted_features": [name for name, item in features.items() if item["risk"] == 2],
        "risk": max(item["risk"] for item in features.values())
    }

def detect_prediction_drift(prediction_baseline, version):
    logs = read_csv(prediction_logs)
    if logs is None: return {"status": "no_data", "message": "No prediction logs "}
    logs = logs[logs["version"].astype(str) == str(version)].tail(window_size)
    if len(logs) < min_samples: return {"status": "insufficient_data", "message": "Not enough sample", "sample": len(logs)}

    psi = calculate_psi(prediction_baseline["psi"]["expected"],actual_distribution(logs["probability"], prediction_baseline["psi"]))
    positive_rate = float(logs["prediction"].mean())
    positive_rate_shift = positive_rate - prediction_baseline["positive_rate"]
    shift_z = rate_z_score(positive_rate, prediction_baseline["positive_rate"], len(logs))

    return {
        "status": "ok",
        "sample": len(logs),
        "psi": psi,
        "positive_rate": positive_rate,
        "baseline_positive_rate": prediction_baseline["positive_rate"],
        "positive_rate_shift": positive_rate_shift,
        "shift_z": shift_z,
        "mean_probability": logs["probability"].mean(),
        "baseline_mean_probability": prediction_baseline["mean_prob"],
        "psi_risk": classify_risk(psi, "psi"),
        "shift_risk": classify_risk(abs(shift_z), "z_score")
    }

def detect_performance_drift(baseline_metrics, version):
    preds = read_csv(prediction_logs)
    fbs   = read_csv(feedback_logs)
    if preds is None or fbs is None or fbs.empty: return {"status": "no_data", "message": "No feedback"}

    fbs = fbs.drop_duplicates("prediction_id", keep="last")
    merged = preds.merge(fbs[["prediction_id", "actual"]], on="prediction_id")
    merged = merged[merged["version"].astype(str) == str(version)].tail(window_size)
    if len(merged) < min_samples: return {"status": "insufficient_data", "message": "Not enough sample", "sample": len(merged)}
    # The error rate is still defined when the feedback contains one class.
    has_both_classes = merged["actual"].nunique() == 2
    metrics = {
        "accuracy":  round(accuracy_score(merged["actual"], merged["prediction"]), 4),
        "precision": round(precision_score(merged["actual"], merged["prediction"], zero_division=0), 4),
        "recall":  round(recall_score(merged["actual"], merged["prediction"], zero_division=0), 4),
        "f1_score":  round(f1_score(merged["actual"], merged["prediction"], zero_division=0), 4),
        "roc_auc": round(roc_auc_score(merged["actual"], merged["probability"]), 4)
                   if has_both_classes else float("nan"),
    }

    drops = {}
    for metric, value in metrics.items():
        drops[metric] = round(baseline_metrics[metric] - value, 4)

    error_rate = float((merged["actual"] != merged["prediction"]).mean())
    baseline_error_rate = 1 - baseline_metrics["accuracy"]
    error_z = rate_z_score(error_rate, baseline_error_rate, len(merged))

    return{
        "status": "ok",
        "labeled_samples": len(merged),
        "current_metrics": metrics,
        "baseline_metrics": baseline_metrics,
        "metric_drops": drops,
        "error_rate": error_rate,
        "baseline_error_rate": baseline_error_rate,
        "error_z": error_z,
        "risk": classify_risk(error_z, "z_score")
    }

def overall_risk(data_report, prediction_report, performance_report):
    # One detector is enough to report drift, so nothing is averaged away
    risks = []
    if data_report["status"] == "ok": risks.append(data_report["risk"])
    if prediction_report["status"] == "ok": risks += [prediction_report["psi_risk"], prediction_report["shift_risk"]]
    if performance_report["status"] == "ok": risks.append(performance_report["risk"])
    return max(risks, default=-1)
