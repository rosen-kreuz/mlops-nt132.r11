from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_prediction():
    payload={

        "Age":35,
        "Gender": "Female",
        "Tenure":24,
        "Usage_Frequency":20,
        "Support_Calls":2,
        "Payment_Delay":0,
        "Total_Spend":5000,
        "Last_Interaction":5,

        "Subscription_Type": "Basic",
        "Contract_Length":"Monthly",
    }

    response = client.post("/predict", json = payload)

    assert response.status_code == 200

    result = response.json()
    assert "prediction" in result
    assert "probability" in result