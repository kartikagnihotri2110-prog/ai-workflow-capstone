def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"

def test_country_prediction(client):
    response = client.get("/predict?date=2024-01-03&country=India")
    assert response.status_code == 200
    assert response.json["country"] == "India"
    assert response.json["predicted_revenue"] == 100.0

def test_all_country_prediction(client):
    response = client.get("/predict/all?date=2024-01-03")
    assert response.status_code == 200
    assert set(response.json["predictions"]) == {"India", "Canada"}
    assert response.json["combined_predicted_revenue"] == 200.0

def test_missing_parameters(client):
    assert client.get("/predict").status_code == 400
    assert client.get("/predict/all").status_code == 400
