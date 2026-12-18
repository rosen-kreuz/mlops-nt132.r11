from fastapi import FastAPI, HTTPException
from mlflow.exceptions import MlflowException
from pydantic import BaseModel, Field
from fastapi.responses import Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from churn.registry.production import rollback, load_production
from churn.config import production_logs, prediction_logs, feedback_logs
from churn.training.feature_engineering import feature_engineering

import time
import uuid
import pandas as pd
from typing import Annotated, Literal

def log(df: pd.DataFrame, path):
    if path.exists():
        df.to_csv(path, mode="a", header=False, index=False)
    else:
        df.to_csv(path, index=False)

artifacts = None

def reload_production_artifacts():
    global artifacts
    try:
        artifacts = load_production()
        return True
    except Exception as e:
        print(f"Cannot load production model: {e}")
        return False

reload_production_artifacts()

prediction_requests = Counter("prediction_requests_total", "Total number of prediction requests")
prediction_errors   = Counter("prediction_errors_total", "Total failed prediction requests")
prediction_latency  = Histogram("prediction_latency_seconds", "Prediction latency")

feedback_received   = Counter("feedback_received_total", "Total number of feedbacks")
feedback_errors   = Counter("feedback_errors_total", "Total failed feedback requests")

app = FastAPI(title= "Customer Churn Prediction API", version=str(artifacts["version"]) if artifacts is not None else "none")

NonNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]

class Customer(BaseModel):
    Age: NonNegative = Field(le=120)
    Tenure: NonNegative
    Usage_Frequency: NonNegative
    Support_Calls: NonNegative
    Payment_Delay: NonNegative
    Subscription_Type: Literal["Basic", "Standard", "Premium"]
    Contract_Length: Literal["Monthly", "Quarterly", "Annual"]
    Total_Spend: NonNegative
    Last_Interaction: NonNegative

class FeedBack(BaseModel):
    prediction_id: str
    actual: Literal[0,1]

@app.get("/health")
def health():
    if artifacts is None:
        raise HTTPException(503, "Model is not loaded")
    return {
        "status": "healthy", "version": artifacts["version"]}

@app.post("/predict")
def predict(customer: Customer):
    start_time = time.time()

    prediction_requests.inc()

    loaded = artifacts
    if loaded is None:
        raise HTTPException(503, "Model is not loaded")

    try:
        data          = customer.model_dump()
        model         = loaded["model"]
        scaler        = loaded["scaler"]
        feature_names = loaded["feature_names"]
        version       = str(loaded["version"])

        df_features = pd.DataFrame([{
            "Age": data["Age"],
            "Tenure": data["Tenure"],
            "Usage Frequency": data["Usage_Frequency"],
            "Support Calls": data["Support_Calls"],
            "Payment Delay": data["Payment_Delay"],
            "Subscription Type": data["Subscription_Type"],
            "Contract Length": data["Contract_Length"],
            "Total Spend": data["Total_Spend"],
            "Last Interaction": data["Last_Interaction"]
        }])

        df_features = feature_engineering(df_features)[feature_names]

        scaled      = scaler.transform(df_features)

        prediction_id = str(uuid.uuid4())
        prediction  = int(model.predict(scaled)[0])
        probability = float(model.predict_proba(scaled)[0][1])

        df_results = pd.DataFrame([{
            "prediction_id": prediction_id,
            "prediction"   : prediction,
            "probability"  : probability,
            "version"      : version
        }])

        # Persist drift samples only after inference succeeded.
        log(df_features.assign(version=version), production_logs)
        log(df_results, prediction_logs)

        prediction_latency.observe(
            time.time() - start_time
        )

        return {
            "prediction_id": prediction_id,
            "prediction": prediction,
            "probability": round(probability, 4)
        }

    except Exception as e:
        prediction_errors.inc()
        raise HTTPException(500, str(e))

@app.get("/metrics")
def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

@app.post("/feedback")
def feedback (fb : FeedBack):
    if not prediction_logs.exists(): raise HTTPException(404, "No production logs.")
    found = pd.read_csv(prediction_logs, usecols=["prediction_id"])["prediction_id"]
    if fb.prediction_id not in set(found): raise HTTPException(404, "Unknown prediction id.")

    df = pd.DataFrame([{
        "prediction_id": fb.prediction_id,
        "actual"       : fb.actual
    }])

    log(df, feedback_logs)
    feedback_received.inc()


@app.post("/admin/rollback_and_load")
def rollback_and_load():
    try:
        after_rollback_ver, warning = rollback()
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    except MlflowException as e:
        reload_production_artifacts()
        raise HTTPException(503, f"Cannot reach MLflow: {e}")
    if not reload_production_artifacts():
        raise HTTPException(503, f"Rolled back to version {after_rollback_ver} but the API could not load it")
    response = {
        "status": "ok",
        "current version": after_rollback_ver
    }
    if warning:
        response["warning"] = warning
    return response

@app.post("/admin/reload-production")
def reload_production():
    if not reload_production_artifacts():
        raise HTTPException(503, "Cannot load production model")
    return {"status": "success", "version": artifacts["version"]}
