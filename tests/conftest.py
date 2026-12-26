import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture()
def client():
    app = create_app(Settings(database_path=":memory:"))
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def seeded_client(client):
    response = client.post("/seed")
    assert response.status_code == 200
    return client
