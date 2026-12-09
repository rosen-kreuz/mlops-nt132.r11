import logging

import joblib
import numpy as np

from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)

from mlflow.exceptions import MlflowException

from churn.config import artifact_dir
from churn.registry.production import production_version

MIN_F1_OVER_BASELINE = 0.05
MIN_F1_IMPROVEMENT = 0.005
MAX_F1_DROP = 0.02

logger = logging.getLogger(__name__)

def evaluate(model, X, y):
    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]

    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC_AUC": roc_auc_score(y, prob)
    }

def results(deploy, reason, old_metrics, new_metrics):
    return {
        "deploy": deploy,
        "reason": reason,
        "old_metrics": old_metrics,
        "new_metrics": new_metrics
    }

def compare_models(training_results, validation, X_test, y_test):

    X = validation.drop(columns=["CustomerID", "Churn"])
    y = validation["Churn"].astype(int)

    new_scaler = training_results["scaler"]

    new_X       = new_scaler.transform(X)
    new_metrics = evaluate(training_results["best_model"], new_X, y)

    try:
        old_version = production_version()
    except MlflowException as e:
        logger.error("Cannot check the production model in MLflow: %s", e)
        return results(False, "Deployment stopped: cannot check the production model in MLflow", None, new_metrics)

    if old_version is None:
        required = f1_score(y, np.ones(len(y), dtype=int)) + MIN_F1_OVER_BASELINE
        if new_metrics["F1"] < required:
            return results(False, f"First deployment rejected: F1 {new_metrics['F1']:.4f} below {required:.4f}", None, new_metrics)
        return results(True, "First deployment", None, new_metrics)

    old_dir = artifact_dir / "versions" / f"v{old_version}"
    old_model = joblib.load(old_dir / "churn_model.pkl")
    old_scaler = joblib.load(old_dir / "scaler.pkl")

    old_X = old_scaler.transform(X)
    old_metrics = evaluate(old_model, old_X, y)

    old_test_f1 = f1_score(y_test, old_model.predict(old_scaler.transform(X_test)))
    new_test_f1 = f1_score(y_test, training_results["best_model"].predict(new_scaler.transform(X_test)))

    print("\nProduction Model")
    for metric, value in old_metrics.items():
        print(f"{metric:12}: {value:.4f}")

    print("\nRetrained Model")
    for metric, value in new_metrics.items():
        print(f"{metric:12}: {value:.4f}")

    print("\nDecision")
    print(f"Old F1: {old_metrics['F1']:.4f}")
    print(f"New F1: {new_metrics['F1']:.4f}")
    print(f"Old F1 on test split: {old_test_f1:.4f}")
    print(f"New F1 on test split: {new_test_f1:.4f}")

    drop = old_test_f1 - new_test_f1
    if drop > MAX_F1_DROP:
        return results(
            False,
            f"F1 on test split dropped by {drop:.4f}",
            old_metrics,
            new_metrics
        )

    improvement = new_metrics["F1"] - old_metrics["F1"]
    if improvement >= MIN_F1_IMPROVEMENT:
        return results(
            True,
            f"F1 improved by {improvement:.4f}",
            old_metrics,
            new_metrics
        )

    return results(
        False,
        f"F1 improvement {improvement:.4f} below threshold",
        old_metrics,
        new_metrics
    )
