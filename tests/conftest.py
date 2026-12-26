import pytest


@pytest.fixture(autouse=True)
def _no_request_pacing(monkeypatch):
    """Tests must not wait for Blablador's per-model rate-limit spacing."""
    monkeypatch.setenv("HELLM_NO_PACING", "1")


@pytest.fixture(autouse=True)
def _no_usage_log(monkeypatch):
    """A developer's HELLM_USAGE_LOG must not collect records from test calls."""
    monkeypatch.delenv("HELLM_USAGE_LOG", raising=False)


@pytest.fixture(autouse=True)
def _response_cache_off(monkeypatch, tmp_path):
    """A developer's HELLM_CACHE settings must not affect tests or be written to."""
    for name in ("HELLM_CACHE", "HELLM_CACHE_TTL", "HELLM_CACHE_MAX_ENTRIES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HELLM_CACHE_DIR", str(tmp_path / "response-cache"))


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    """Unit tests never reach the internet; a test that needs HTTP patches it itself.

    Several lookups (Hugging Face model info, provider limits) used to make real requests
    and hung the suite whenever the network was slow.
    """
    import urllib.error
    import urllib.request

    import requests

    def refuse_urlopen(*args, **kwargs):
        raise urllib.error.URLError("network disabled in unit tests")

    def refuse_send(*args, **kwargs):
        raise requests.ConnectionError("network disabled in unit tests")

    monkeypatch.setattr(urllib.request, "urlopen", refuse_urlopen)
    monkeypatch.setattr(requests.Session, "send", refuse_send)
