import os
import pytest


@pytest.fixture(autouse=True)
def _skip_webapp_init_system(monkeypatch):
    """Ensure importing web_app doesn't start camera threads or load heavy models."""
    monkeypatch.setenv("SKIP_INIT_SYSTEM", "1")
    yield

