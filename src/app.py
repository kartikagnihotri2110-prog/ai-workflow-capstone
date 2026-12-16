import time
from flask import Flask, request, jsonify
import pandas as pd
from src.config import DATA_PATH, MODEL_PATH, METRICS_PATH
from src.model import train_and_save, load_model, predict_one
from src.monitoring import get_logger, timed_prediction

def create_app(test_config=None):
    app = Flask(__name__)
    if test_config:
        app.config.update(test_config)
    data_path = app.config.get("DATA_PATH", DATA_PATH)
    model_path = app.config.get("MODEL_PATH", MODEL_PATH)
    metrics_path = app.config.get("METRICS_PATH", METRICS_PATH)
    logger = get_logger()

    if not app.config.get("MODEL_BUNDLE"):
        try:
            bundle = load_model(model_path)
        except FileNotFoundError:
            train_and_save(data_path, model_path, metrics_path)
            bundle = load_model(model_path)
    else:
        bundle = app.config["MODEL_BUNDLE"]

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": bundle.get("model_name", "injected-test-model")})

    @app.get("/predict")
    def predict():
        date = request.args.get("date")
        country = request.args.get("country")
        if not date or not country:
            return jsonify({"error": "date and country query parameters are required"}), 400
        try:
            pd.to_datetime(date, errors="raise")
            value, latency = timed_prediction(lambda: predict_one(bundle, date, country), logger, country)
            return jsonify({"date": date, "country": country, "predicted_revenue": round(value, 2),
                            "latency_ms": round(latency, 3), "model": bundle.get("model_name", "test")})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/predict/all")
    def predict_all():
        date = request.args.get("date")
        if not date:
            return jsonify({"error": "date query parameter is required"}), 400
        try:
            pd.to_datetime(date, errors="raise")
            countries = sorted(pd.read_csv(data_path)["country"].dropna().unique().tolist())
            output = {}
            start = time.perf_counter()
            for country in countries:
                output[country] = round(predict_one(bundle, date, country), 2)
            latency = (time.perf_counter() - start) * 1000
            logger.info("prediction_all date=%s countries=%d latency_ms=%.3f", date, len(countries), latency)
            return jsonify({"date": date, "predictions": output, "combined_predicted_revenue": round(sum(output.values()), 2),
                            "latency_ms": round(latency, 3)})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.get("/metrics")
    def metrics():
        import json
        try:
            with open(metrics_path) as f:
                return jsonify(json.load(f))
        except FileNotFoundError:
            return jsonify({"error": "Metrics not found. Train the model first."}), 404

    return app

if __name__ == "__main__":
    from src.config import DATA_PATH, MODEL_PATH, METRICS_PATH
    app = create_app()
    app.run(host="0.0.0.0", port=5000)
