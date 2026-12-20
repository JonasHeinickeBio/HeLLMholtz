import pytest


@pytest.fixture(autouse=True)
def _no_request_pacing(monkeypatch):
    """Tests must not wait for Blablador's per-model rate-limit spacing."""
    monkeypatch.setenv("HELLM_NO_PACING", "1")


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
