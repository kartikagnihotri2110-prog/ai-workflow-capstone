import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES_NUM = ["year", "month", "day", "dayofweek", "dayofyear", "weekend"]
FEATURES_CAT = ["country"]

def prepare_features(df):
    d = pd.DataFrame()
    dates = pd.to_datetime(df["date"])
    d["year"], d["month"], d["day"] = dates.dt.year, dates.dt.month, dates.dt.day
    d["dayofweek"], d["dayofyear"] = dates.dt.dayofweek, dates.dt.dayofyear
    d["weekend"] = (dates.dt.dayofweek >= 5).astype(int)
    d["country"] = df["country"].astype(str)
    return d

def build_pipeline(estimator):
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), FEATURES_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT)
    ])
    return Pipeline([("preprocess", pre), ("model", estimator)])

def train_and_save(data_path, model_path, metrics_path):
    df = pd.read_csv(data_path)
    if not {"date", "country", "revenue"}.issubset(df.columns):
        raise ValueError("Dataset must contain date, country, revenue columns.")
    df = df.dropna(subset=["date", "country", "revenue"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    X = prepare_features(df)
    y = df["revenue"].astype(float)
    split = max(1, int(len(df) * 0.8))
    X_train, X_test, y_train, y_test = X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]
    if len(X_test) == 0:
        raise ValueError("At least two rows are required for a train/test split.")
    models = {
        "Linear Regression": build_pipeline(LinearRegression()),
        "Random Forest": build_pipeline(RandomForestRegressor(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1)),
        "Gradient Boosting": build_pipeline(GradientBoostingRegressor(random_state=42)),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R2": float(r2_score(y_test, pred))
        }
        fitted[name] = model
    baseline = DummyRegressor(strategy="mean").fit(np.zeros((len(y_train), 1)), y_train)
    baseline_pred = baseline.predict(np.zeros((len(y_test), 1)))
    results["Baseline (training mean)"] = {
        "MAE": float(mean_absolute_error(y_test, baseline_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, baseline_pred))),
        "R2": float(r2_score(y_test, baseline_pred))
    }
    best_name = min(models, key=lambda n: results[n]["MAE"])
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": fitted[best_name], "model_name": best_name}, model_path)
    with open(metrics_path, "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)
    return {"best_model": best_name, "results": results}

def load_model(path):
    return joblib.load(path)

def predict_one(bundle, date, country):
    row = pd.DataFrame([{"date": date, "country": country}])
    features = prepare_features(row)
    return float(bundle["model"].predict(features)[0])
