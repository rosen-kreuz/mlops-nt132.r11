import joblib
def test_model():

    model = joblib.load("artifacts/churn_model.pkl")
    scaler = joblib.load("artifacts/scaler.pkl")
    features = joblib.load("artifacts/feature_names.pkl")

    assert len(features) > 0
    