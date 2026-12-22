import numpy as np
import pandas as pd
import pytest

from churn.monitoring import drift

EXPECTED = [0.1] * 10
BASELINE = {
    "Age": {"weight": 0.9, "psi": {"type": "numeric", "values": list(range(1, 10)), "expected": EXPECTED}},
    "Plan": {"weight": 0.1, "psi": {"type": "categorical", "values": [0, 1], "expected": [0.5, 0.5, 0.0]}},
}
PREDICTION_BASELINE = {
    "positive_rate": 0.4,
    "mean_prob": 0.4,
    "psi": {"type": "numeric", "values": [0.5], "expected": [0.6, 0.4]},
}
METRICS = {"accuracy": 0.92, "precision": 0.9, "recall": 0.9, "f1_score": 0.9, "roc_auc": 0.95}


@pytest.fixture
def logs(tmp_path, monkeypatch):
    for name in ("production_logs", "prediction_logs", "feedback_logs"):
        monkeypatch.setattr(drift, name, tmp_path / f"{name}.csv")
    return lambda name, **columns: pd.DataFrame(columns).to_csv(tmp_path / f"{name}.csv", index=False)


def write_predictions(logs, positives, errors=0, n=500):
    prediction = np.array([1] * positives + [0] * (n - positives))
    ids = [f"id{i}" for i in range(n)]
    logs("prediction_logs", prediction_id=ids, prediction=prediction, probability=prediction * 0.8 + 0.1, version="1")
    actual = prediction.copy()
    actual[:errors] = 1 - actual[:errors]
    logs("feedback_logs", prediction_id=ids, actual=actual)


def write_features(logs, age, n=500, plan=None):
    plan = np.arange(n) % 2 if plan is None else plan
    logs("production_logs", Age=age, Plan=plan, version="1")


@pytest.mark.parametrize("positives, risk", [(200, 0), (221, 0), (222, 1), (232, 1), (233, 2), (167, 2)])
def test_prediction_shift_uses_two_and_three_sigma(logs, positives, risk):
    write_predictions(logs, positives)

    report = drift.detect_prediction_drift(PREDICTION_BASELINE, "1")

    assert report["shift_risk"] == risk


@pytest.mark.parametrize("errors, risk", [(40, 0), (52, 0), (53, 1), (58, 1), (59, 2), (0, 0)])
def test_performance_uses_error_rate(logs, errors, risk):
    write_predictions(logs, 200, errors)

    assert drift.detect_performance_drift(METRICS, "1")["risk"] == risk


def test_same_distribution_is_not_data_drift(logs):
    write_features(logs, np.arange(500) % 10)

    report = drift.detect_data_drift(BASELINE, "1")

    assert report["risk"] == 0
    assert report["drifted_features"] == []


def test_one_shifted_feature_is_data_drift(logs):
    age = np.arange(500) % 10
    age[:60] = 9
    write_features(logs, age)

    report = drift.detect_data_drift(BASELINE, "1")

    assert report["risk"] == 2
    assert report["drifted_features"] == ["Age"]


def test_single_unseen_value_is_not_drift(logs):
    plan = np.arange(500) % 2
    plan[0] = 7
    write_features(logs, np.arange(500) % 10, plan=plan)

    assert drift.detect_data_drift(BASELINE, "1")["risk"] == 0


def test_many_unseen_values_are_drift(logs):
    plan = np.arange(500) % 2
    plan[:100] = 7
    write_features(logs, np.arange(500) % 10, plan=plan)

    assert drift.detect_data_drift(BASELINE, "1")["drifted_features"] == ["Plan"]


@pytest.mark.parametrize("remaining", [0, 1])
def test_new_category_replacing_a_whole_group_is_drift(logs, remaining):
    plan = [remaining] * 250 + [7] * 250
    write_features(logs, np.arange(500) % 10, plan=plan)
    report = drift.detect_data_drift(BASELINE, "1")
    assert report["drifted_features"] == ["Plan"]
    assert report["features"]["Plan"]["p_value"] == 0


@pytest.mark.parametrize("unseen, risk", [(4, 0), (5, 2), (500, 2)])
def test_unseen_category_threshold_for_constant_feature(unseen, risk):
    actual = [(500 - unseen) / 500, unseen / 500]
    p_value = drift.chi_square_p_value([1, 0], actual, 500)
    assert drift.classify_p_value(p_value, 1) == risk


@pytest.mark.parametrize("positives, errors", [(0, 0), (0, 500), (500, 0), (500, 500)])
def test_single_class_feedback_still_measures_error(logs, positives, errors):
    write_predictions(logs, positives, errors)
    report = drift.detect_performance_drift(METRICS, "1")
    assert report["status"] == "ok"
    assert report["labeled_samples"] == 500
    assert report["risk"] == (2 if errors else 0)
    assert report["error_rate"] == errors / 500
    assert np.isnan(report["current_metrics"]["roc_auc"])
    assert np.isnan(report["metric_drops"]["roc_auc"])


def test_not_enough_samples(logs):
    write_features(logs, np.arange(499) % 10, n=499)
    write_predictions(logs, 200, n=499)

    assert drift.detect_data_drift(BASELINE, "1")["status"] == "insufficient_data"
    assert drift.detect_prediction_drift(PREDICTION_BASELINE, "1")["status"] == "insufficient_data"
    assert drift.detect_performance_drift(METRICS, "1")["status"] == "insufficient_data"


def test_false_alarms_are_rare():
    rng = np.random.default_rng(0)
    samples = rng.multinomial(500, EXPECTED, size=5000) / 500
    p_values = np.array([drift.chi_square_p_value(EXPECTED, sample, 500) for sample in samples])

    assert np.mean(p_values < 0.05) == pytest.approx(0.05, abs=0.015)
    assert np.mean(p_values < 0.0027) < 0.01


@pytest.mark.parametrize("amount,risk", [(1, 0), (475, 2), (500, 2)])
def test_rare_bin_is_not_hidden_inside_majority(amount, risk):
    p = drift.chi_square_p_value([0.002, 0.998, 0], [amount / 500, 1 - amount / 500, 0], 500)
    assert drift.classify_p_value(p, 15) == risk


def test_rare_and_common_bins_are_both_checked():
    expected = [0.002, 0.002, 0.498, 0.498]
    assert drift.chi_square_p_value(expected, expected, 500) == pytest.approx(1)
    for observed in ([0.002, 0.002, 0.1, 0.896], [0.2, 0.0, 0.4, 0.4]):
        assert drift.classify_p_value(drift.chi_square_p_value(expected, observed, 500), 15) == 2


def test_multiple_rare_bins_use_within_feature_correction():
    from scipy.stats import binomtest

    # Two rare groups plus one conditional test of the common groups.
    p = drift.chi_square_p_value([0.002, 0.002, 0.498, 0.498], [0.010, 0.002, 0.494, 0.494], 500)
    assert p == pytest.approx(3 * binomtest(5, 500, 0.002).pvalue)


def test_overall_is_the_highest_risk():
    missing = {"status": "insufficient_data"}
    prediction = {"status": "ok", "psi_risk": 0, "shift_risk": 1}

    assert drift.overall_risk(missing, missing, missing) == -1
    assert drift.overall_risk({"status": "ok", "risk": 0}, prediction, missing) == 1
    assert drift.overall_risk({"status": "ok", "risk": 0}, prediction, {"status": "ok", "risk": 2}) == 2
