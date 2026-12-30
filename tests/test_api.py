import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
from src import recommender as rec


@pytest.fixture
def client(monkeypatch):
    """A test client that uses tiny made-up data instead of the big CSV."""
    matrix = pd.DataFrame(
        [[1, 1], [1, 1], [1, 0]], index=["1", "2", "3"], columns=["A", "B"]
    )
    data = {
        "matrix": matrix,
        "names": pd.Series({"A": "item a", "B": "item b"}),
        "sim": rec.build_similarity(matrix),
        "svd": rec.build_svd_scores(matrix, n_components=1),
    }
    monkeypatch.setattr(api, "get_model", lambda: data)
    return TestClient(api.app)


def test_recommendations_skip_bought_items(client):
    response = client.get("/customers/3/recommendations")
    assert response.status_code == 200
    assert [item["code"] for item in response.json()] == ["B"]


def test_unknown_customer(client):
    assert client.get("/customers/999/recommendations").status_code == 404


def test_unknown_product(client):
    assert client.get("/similar/ZZZ").status_code == 404


def test_invalid_n(client):
    assert client.get("/popular?n=0").status_code == 422