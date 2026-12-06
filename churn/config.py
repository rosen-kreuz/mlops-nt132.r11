import os
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent


data_dir = project_root / "data"
artifact_dir = project_root / "artifacts"

train_data = data_dir / "train_data_new.csv"
valid_data = data_dir / "valid_data.csv"


production_logs = artifact_dir / "production_logs.csv"
prediction_logs = artifact_dir / "prediction_logs.csv"
feedback_logs   = artifact_dir / "feedback_logs.csv"

experiment_name = "Customer Churn"
model_name = "Churn_Prediction_Model"
uri_path = project_root / 'mlflow.db'
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{uri_path}")

random_state = 42
test_size = 0.2

drift_weights = {"data": 0.4, "prediction": 0.3, "performance": 0.3}
