import pandas as pd
from src.model import prepare_features, predict_one

class ConstantModel:
    def predict(self, X):
        return [123.45]

def test_feature_engineering():
    features = prepare_features(pd.DataFrame([{"date": "2024-01-06", "country": "India"}]))
    assert features.iloc[0]["year"] == 2024
    assert features.iloc[0]["dayofweek"] == 5
    assert features.iloc[0]["weekend"] == 1
    assert features.iloc[0]["country"] == "India"

def test_prediction_output():
    bundle = {"model": ConstantModel(), "model_name": "test"}
    result = predict_one(bundle, "2024-01-01", "India")
    assert isinstance(result, float)
    assert result == 123.45
