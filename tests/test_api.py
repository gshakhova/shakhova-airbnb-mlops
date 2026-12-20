import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
from airbnb_common import MODEL_VERSION, to_frame
from app import app

@pytest.fixture

def client(model_file, monkeypatch):

    # подставляем путь к маленькой модели из tmp_path
    monkeypatch.setattr(app_module, "MODEL_PATH", model_file)
    
    with TestClient(app) as test_client:

        yield test_client

def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}

def test_predict(client, listing_json, trained_pipeline):

    '''Тест API - правильный и неправильный запрос.'''

    response = client.post("/predict", json=listing_json)

    assert response.status_code == 200
    
    body = response.json()

    assert set(body) == {"price", "model_version"}
    assert type(body["price"]) is float
    assert body["price"] >= 0
    assert body["model_version"] == MODEL_VERSION

    # API отдаёт то же, что Pipeline напрямую (с округлением до копеек)
    expected = trained_pipeline.predict(to_frame([listing_json]))[0]

    assert body["price"] == pytest.approx(round(float(expected), 2))

def test_predict_with_missing_optional_fields(client, listing_json):

    listing_json["bathrooms"] = None
    listing_json["beds"] = None

    response = client.post("/predict", json=listing_json)

    assert response.status_code == 200

@pytest.mark.parametrize("bad_change", [{"latitude": 10.0},          
                                        {"accommodates": 0},
                                        {"snapshot_date": "вчера"},
                                        {"extra_field": 1}])

def test_predict_invalid_request(client, listing_json, bad_change):

    response = client.post("/predict", json={**listing_json, **bad_change})

    assert response.status_code == 422

def test_predict_empty_body(client):

    '''Проверяет, что на {} приходит 422.'''

    assert client.post("/predict", json={}).status_code == 422

class ModelStub:

    def predict(self, X):
        return np.full(len(X), 123.456)

def test_predict_with_stub(client, listing_json, monkeypatch):

    '''Подмена зависимости в тесте.'''

    monkeypatch.setattr(app.state, "model", ModelStub())

    response = client.post("/predict", json=listing_json)

    assert response.status_code == 200
    assert response.json() == {"price": 123.46, "model_version": MODEL_VERSION}
