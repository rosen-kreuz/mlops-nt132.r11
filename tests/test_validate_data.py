import numpy as np
import pandas as pd
import pytest

from churn.training import pipeline
from churn.training.validate_data import DataValidationError, validate_data


@pytest.fixture
def data():
    n = 100
    return pd.DataFrame({
        "CustomerID": range(n),
        "Age": [20 + i % 40 for i in range(n)],
        "Gender": ["Male", "Female"] * (n // 2),
        "Tenure": range(1, n + 1),
        "Usage Frequency": 10,
        "Support Calls": 2,
        "Payment Delay": 5,
        "Subscription Type": "Basic",
        "Contract Length": "Monthly",
        "Total Spend": 500,
        "Last Interaction": 7,
        "Churn": [0, 1] * (n // 2),
    })


def test_clean_data_is_unchanged(data):
    pd.testing.assert_frame_equal(validate_data(data, "train"), data)


@pytest.mark.parametrize("column", ["Age", "Contract Length", "Churn"])
def test_missing_column_stops(data, column):
    with pytest.raises(DataValidationError, match=column):
        validate_data(data.drop(columns=column), "train")


def test_empty_file_stops(data):
    with pytest.raises(DataValidationError):
        validate_data(data.iloc[0:0], "train")


def test_wrong_type_stops(data):
    data["Age"] = data["Age"].astype(object)
    data.loc[0, "Age"] = "abc"

    with pytest.raises(DataValidationError, match="Age"):
        validate_data(data, "train")


@pytest.mark.parametrize("column, value", [
    ("Age", np.nan),
    ("Contract Length", None),
    ("Age", -1),
    ("Age", 121),
    ("Total Spend", -5),
    ("Total Spend", np.inf),
    ("Subscription Type", "Gold"),
    ("Churn", 2),
])
def test_invalid_row_is_removed(data, column, value):
    data[column] = data[column].astype(object)
    data.loc[3, column] = value

    clean = validate_data(data, "train")

    assert len(clean) == len(data) - 1
    assert 3 not in set(clean["CustomerID"])


def test_duplicated_row_is_removed(data):
    copy = data.iloc[[0]].assign(CustomerID=999)

    clean = validate_data(pd.concat([data, copy], ignore_index=True), "train")

    assert len(clean) == len(data)
    assert 999 not in set(clean["CustomerID"])


@pytest.mark.parametrize("invalid_rows, stops", [(10, False), (11, True)])
def test_too_many_invalid_rows_stops(data, invalid_rows, stops):
    data.loc[: invalid_rows - 1, "Age"] = -1

    if stops:
        with pytest.raises(DataValidationError, match="limit"):
            validate_data(data, "train")
    else:
        assert len(validate_data(data, "train")) == len(data) - invalid_rows


def test_single_class_stops(data):
    with pytest.raises(DataValidationError, match="one class"):
        validate_data(data.assign(Churn=0), "train")


def test_unknown_column_is_not_a_feature(data):
    assert "Note" not in validate_data(data.assign(Note="x"), "train").columns


def test_pipeline_stops_before_training(monkeypatch, data):
    trained = []
    monkeypatch.setattr(pipeline, "load_data", lambda *paths: {"train_data": data.drop(columns="Age"), "valid_data": data})
    monkeypatch.setattr(pipeline, "train_models", lambda *args: trained.append(True))

    with pytest.raises(DataValidationError):
        pipeline.main(auto_promote=True)

    assert not trained
