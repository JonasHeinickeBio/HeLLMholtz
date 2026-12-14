import pytest


@pytest.fixture(autouse=True)
def _no_request_pacing(monkeypatch):
    """Tests must not wait for Blablador's per-model rate-limit spacing."""
    monkeypatch.setenv("HELLM_NO_PACING", "1")
