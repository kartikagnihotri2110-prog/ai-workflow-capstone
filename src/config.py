import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = Path(os.getenv("DATA_PATH", ROOT / "data" / "revenue.csv"))
ARTIFACT_DIR = Path(os.getenv("ARTIFACT_DIR", ROOT / "artifacts"))
LOG_DIR = Path(os.getenv("LOG_DIR", ROOT / "logs"))
APP_ENV = os.getenv("APP_ENV", "development")
MODEL_PATH = ARTIFACT_DIR / ("test_model.joblib" if APP_ENV == "test" else "revenue_model.joblib")
METRICS_PATH = ARTIFACT_DIR / ("test_metrics.json" if APP_ENV == "test" else "metrics.json")
LOG_PATH = LOG_DIR / ("test.log" if APP_ENV == "test" else "app.log")
