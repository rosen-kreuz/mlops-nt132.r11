from mlflowclient.rollback_model import load_production

def test_model():

    production = load_production()

    assert production["model"] is not None
    assert production["scaler"] is not None
    assert len(production["feature_names"]) > 0
