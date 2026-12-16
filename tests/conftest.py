import os
os.environ["APP_ENV"] = "test"
os.environ["LOG_DIR"] = "test_output/logs"
os.environ["ARTIFACT_DIR"] = "test_output/artifacts"

import pytest
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from src.app import create_app

class ConstantModel:
    def predict(self, X):
        return [100.0] * len(X)

@pytest.fixture()
def client(tmp_path):
    data_path = tmp_path / "test_data.csv"
    pd.DataFrame([
        {"date": "2024-01-01", "country": "India", "revenue": 90},
        {"date": "2024-01-01", "country": "Canada", "revenue": 80},
        {"date": "2024-01-02", "country": "India", "revenue": 110},
        {"date": "2024-01-02", "country": "Canada", "revenue": 120},
    ]).to_csv(data_path, index=False)
    app = create_app({
        "TESTING": True,
        "DATA_PATH": data_path,
        "MODEL_PATH": tmp_path / "test_model.joblib",
        "METRICS_PATH": tmp_path / "test_metrics.json",
        "MODEL_BUNDLE": {"model": ConstantModel(), "model_name": "test-constant"}
    })
    return app.test_client()
