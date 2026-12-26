import pytest

from app.config import Settings


def test_defaults_are_valid():
    Settings().validate()


def test_from_env(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("SEED_ON_STARTUP", "true")
    monkeypatch.setenv("RRF_K", "30")
    settings = Settings.from_env()
    assert settings.chunk_size == 500
    assert settings.seed_on_startup is True
    assert settings.rrf_k == 30


def test_invalid_settings_raise():
    with pytest.raises(ValueError):
        Settings(chunk_size=100, chunk_overlap=100).validate()
    with pytest.raises(ValueError):
        Settings(embedding_dim=0).validate()
    with pytest.raises(ValueError):
        Settings(bm25_weight=-1).validate()
