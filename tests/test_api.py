import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

fake_model = Mock()

with patch("mlflow.pyfunc.load_model", return_value=fake_model):
    from app.main import app, MODEL_URI

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model"] == MODEL_URI


def test_predict():
    fake_model.predict.return_value = [0, 1]

    response = client.post("/predict", json=[
        {"features": [1.0] * 30},
        {"features": [2.0] * 30}
    ])

    assert response.status_code == 200
    assert response.json()["pred"] == ["malignant", "benign"]


@pytest.mark.parametrize("size", [29, 31])
def test_invalid_features(size):
    response = client.post("/predict", json=[
        {"features": [1.0] * size}
    ])

    assert response.status_code == 422


def test_sample_json():
    path = Path(__file__).resolve().parents[1] / "sample.json"
    items = json.loads(path.read_text(encoding="utf-8"))

    assert isinstance(items, list)
    assert len(items) > 0

    fake_model.predict.return_value = [1] * len(items)

    response = client.post("/predict", json=items)

    assert response.status_code == 200
    assert response.json()["pred"] == ["benign"] * len(items)
