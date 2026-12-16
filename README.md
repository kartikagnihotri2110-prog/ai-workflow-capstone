# AAVAIL Revenue Prediction System

## 1. Objective
Predict daily revenue for an individual country and estimate combined revenue across all countries. The API accepts a target date and (for a country-specific request) a country name.

## 2. Important dataset note
The included `data/revenue.csv` is **synthetic demonstration data**, generated reproducibly by `src/generate_demo_data.py`. It is included so the repository runs immediately. It is not the original AAVAIL course dataset and its scores must not be represented as real business findings. For the assessed submission, replace it with the course-provided AAVAIL data after transforming it to columns `date,country,revenue`, or adapt `src/data_ingestion.py` to your source schema.

Generate demo data:
```bash
python -m src.generate_demo_data
```

Ingest a CSV containing `date,country,revenue`:
```bash
python -m src.data_ingestion --input path/to/source.csv --output data/revenue.csv
```

## 3. Setup and run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_demo_data
python train.py
python -m src.eda
python -m src.app
```
API base URL: `http://localhost:5000`

## 4. API examples
- Health: `GET /health`
- Country prediction: `GET /predict?date=2025-12-31&country=India`
- All countries: `GET /predict/all?date=2025-12-31`
- Model comparison metrics: `GET /metrics`

The all-country endpoint returns each country's estimate and the sum as `combined_predicted_revenue`.

## 5. Models and evaluation
The training script compares Linear Regression, Random Forest Regressor, and Gradient Boosting Regressor against a training-mean baseline. It uses a chronological 80/20 split and reports MAE, RMSE, and R-squared. The best of the three ML models by test MAE is saved. Review `artifacts/metrics.json` after training.

## 6. EDA
`python -m src.eda` generates:
- `reports/figures/revenue_over_time.png`
- `reports/figures/revenue_by_country.png`
- `reports/figures/revenue_by_weekday.png`

## 7. Tests
Run the full suite with one command:
```bash
sh run_tests.sh
```
Tests use an injected deterministic test model and temporary test data. Test logs and artifact paths are separated from the production paths.

## 8. Performance monitoring
Each prediction response includes `latency_ms`. The logger records prediction country/date and execution latency. `/metrics` exposes offline model evaluation metrics. This is lightweight request/performance monitoring, not a full production observability stack.

## 9. Docker
```bash
docker compose up --build
```
Then visit `http://localhost:5000/health`.

## 10. Suggested peer-review walkthrough
1. Show EDA figures in `reports/figures/`.
2. Run `python train.py` and show `artifacts/metrics.json`.
3. Start the API and demonstrate both `/predict` and `/predict/all`.
4. Run `sh run_tests.sh` and show all tests passing.
5. Build and run using Docker Compose.

## 11. Before submitting
- Replace the synthetic demo CSV with the actual course dataset.
- Confirm source columns and aggregation logic match the course case study.
- Run ingestion, training, EDA, tests, and Docker build again.
- Include the generated charts and actual metrics in your submission.
- Do not claim that demo-data metrics are results from the course dataset.
