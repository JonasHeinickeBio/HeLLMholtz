"""Tests for local Ollama discovery helpers (no network)."""

from __future__ import annotations

from http.client import IncompleteRead
import io
import json
import urllib.error
from unittest.mock import MagicMock, patch

import pytest

from hellmholtz.providers import ollama


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OLLAMA_API_URL", "HELLM_OLLAMA_MODEL", "HELLM_FALLBACK_MODELS"):
        monkeypatch.delenv(var, raising=False)


def _response(body: str) -> MagicMock:
    resp = MagicMock()
    resp.read.return_value = body.encode("utf-8")
    resp.__enter__.return_value = resp
    return resp


def _tags(*names: str) -> str:
    return json.dumps({"models": [{"name": n} for n in names]})


class TestBaseUrl:
    def test_default(self) -> None:
        assert ollama.get_base_url() == "http://localhost:11434"

    def test_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OLLAMA_API_URL", "http://gpu-box:11434/")
        assert ollama.get_base_url() == "http://gpu-box:11434"

    def test_strips_v1_suffix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OLLAMA_API_URL", "http://gpu-box:11434/v1")
        assert ollama.get_base_url() == "http://gpu-box:11434"


class TestQualify:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("llama3.2", "ollama:llama3.2"),
            ("llama3.2:3b", "ollama:llama3.2:3b"),
            ("ollama:llama3.2:3b", "ollama:llama3.2:3b"),
        ],
    )
    def test_qualify(self, name: str, expected: str) -> None:
        assert ollama.qualify(name) == expected


class TestListModels:
    def test_lists_names(self) -> None:
        with patch("urllib.request.urlopen", return_value=_response(_tags("a:1b", "b"))) as m:
            assert ollama.list_models() == ["a:1b", "b"]
        assert m.call_args.args[0] == "http://localhost:11434/api/tags"

    def test_empty(self) -> None:
        with patch("urllib.request.urlopen", return_value=_response(_tags())):
            assert ollama.list_models() == []

    def test_unreachable(self) -> None:
        with (
            patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")),
            pytest.raises(ollama.OllamaUnavailableError, match="not reachable"),
        ):
            ollama.list_models()

    def test_timeout(self) -> None:
        with (
            patch("urllib.request.urlopen", side_effect=TimeoutError("slow")),
            pytest.raises(ollama.OllamaUnavailableError),
        ):
            ollama.list_models()

    @pytest.mark.parametrize("body", ["not json", "[]", '{"models": [{"id": "x"}]}'])
    def test_unexpected_payload(self, body: str) -> None:
        with (
            patch("urllib.request.urlopen", return_value=_response(body)),
            pytest.raises(ollama.OllamaUnavailableError, match="Unexpected response"),
        ):
            ollama.list_models()

    def test_http_error_is_unavailable(self) -> None:
        err = urllib.error.HTTPError("u", 500, "boom", {}, io.BytesIO(b""))  # type: ignore[arg-type]
        with (
            patch("urllib.request.urlopen", side_effect=err),
            pytest.raises(ollama.OllamaUnavailableError),
        ):
            ollama.list_models()


class TestIsAvailable:
    def test_true(self) -> None:
        with patch("urllib.request.urlopen", return_value=_response(_tags())):
            assert ollama.is_available() is True

    def test_false(self) -> None:
        with patch("urllib.request.urlopen", side_effect=OSError("down")):
            assert ollama.is_available() is False


class TestResolveModel:
    def test_preferred_wins_without_probing(self) -> None:
        with patch("urllib.request.urlopen") as m:
            assert ollama.resolve_model("mistral") == "ollama:mistral"
        m.assert_not_called()

    def test_env_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HELLM_OLLAMA_MODEL", "qwen3:8b")
        with patch("urllib.request.urlopen") as m:
            assert ollama.resolve_model() == "ollama:qwen3:8b"
        m.assert_not_called()

    def test_preferred_beats_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("HELLM_OLLAMA_MODEL", "qwen3:8b")
        assert ollama.resolve_model("phi4") == "ollama:phi4"

    def test_first_installed(self) -> None:
        with patch("urllib.request.urlopen", return_value=_response(_tags("llama3.2:3b", "x"))):
            assert ollama.resolve_model() == "ollama:llama3.2:3b"

    def test_no_models_installed(self) -> None:
        with (
            patch("urllib.request.urlopen", return_value=_response(_tags())),
            pytest.raises(ollama.OllamaUnavailableError, match="no models installed"),
        ):
            ollama.resolve_model()

    def test_server_down(self) -> None:
        with (
            patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")),
            pytest.raises(ollama.OllamaUnavailableError),
        ):
            ollama.resolve_model()


def _stream(*updates: dict) -> io.BytesIO:
    return io.BytesIO(b"".join(json.dumps(u).encode() + b"\n" for u in updates))


def _http_error(code: int, body: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "reason", {}, io.BytesIO(body.encode()))  # type: ignore[arg-type]


class TestPullModel:
    def test_reports_progress_until_success(self) -> None:
        stream = _stream(
            {"status": "pulling manifest"},
            {"status": "pulling abc", "total": 10, "completed": 4},
            {"status": "success"},
        )
        seen: list[tuple] = []
        with patch("urllib.request.urlopen", return_value=stream) as m:
            ollama.pull_model("llama3.2:3b", on_progress=lambda *a: seen.append(a))
        request = m.call_args.args[0]
        assert request.full_url == "http://localhost:11434/api/pull"
        assert request.get_method() == "POST"
        assert json.loads(request.data) == {"model": "llama3.2:3b", "stream": True}
        assert m.call_args.kwargs["timeout"] == ollama.PULL_TIMEOUT
        assert seen == [
            ("pulling manifest", None, None),
            ("pulling abc", 4, 10),
            ("success", None, None),
        ]

    def test_error_line(self) -> None:
        stream = _stream({"status": "pulling manifest"}, {"error": "file does not exist"})
        with patch("urllib.request.urlopen", return_value=stream):
            with pytest.raises(ollama.OllamaUnavailableError, match="file does not exist"):
                ollama.pull_model("nope")

    @pytest.mark.parametrize("updates", [(), ({"status": "pulling abc"},)])
    def test_stream_ends_without_success(self, updates: tuple) -> None:
        with patch("urllib.request.urlopen", return_value=_stream(*updates)):
            with pytest.raises(ollama.OllamaUnavailableError, match="cut off"):
                ollama.pull_model("llama3.2")

    def test_connection_drops_mid_stream(self) -> None:
        resp = _response("")
        resp.__iter__.side_effect = IncompleteRead(b"")
        with patch("urllib.request.urlopen", return_value=resp):
            with pytest.raises(ollama.OllamaUnavailableError, match="failed"):
                ollama.pull_model("llama3.2")

    def test_torn_line(self) -> None:
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"status": "pul')):
            with pytest.raises(ollama.OllamaUnavailableError, match="Unexpected response"):
                ollama.pull_model("llama3.2")

    def test_server_unreachable(self) -> None:
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
            with pytest.raises(ollama.OllamaUnavailableError, match="not reachable"):
                ollama.pull_model("llama3.2")


class TestDeleteModel:
    def test_success(self) -> None:
        with patch("urllib.request.urlopen", return_value=_response("")) as m:
            ollama.delete_model("a:1b")
        request = m.call_args.args[0]
        assert request.full_url == "http://localhost:11434/api/delete"
        assert request.get_method() == "DELETE"
        assert json.loads(request.data) == {"model": "a:1b"}

    def test_not_installed(self) -> None:
        error = _http_error(404, '{"error": "model not found"}')
        with patch("urllib.request.urlopen", side_effect=error):
            with pytest.raises(ollama.OllamaUnavailableError, match="'a' is not installed"):
                ollama.delete_model("a")

    def test_other_http_error_carries_detail(self) -> None:
        error = _http_error(500, '{"error": "disk is read-only"}')
        with patch("urllib.request.urlopen", side_effect=error):
            with pytest.raises(ollama.OllamaUnavailableError, match="500.*disk is read-only"):
                ollama.delete_model("a")


class TestShowModel:
    def test_full(self) -> None:
        body = {
            "details": {"family": "llama", "parameter_size": "3.2B", "quantization_level": "Q4_K_M"},
            "model_info": {"general.architecture": "llama", "llama.context_length": 131072},
        }
        with patch("urllib.request.urlopen", return_value=_response(json.dumps(body))):
            assert ollama.show_model("llama3.2") == {
                "family": "llama",
                "parameter_size": "3.2B",
                "quantization_level": "Q4_K_M",
                "context_length": 131072,
            }

    def test_missing_fields(self) -> None:
        with patch("urllib.request.urlopen", return_value=_response("{}")):
            assert set(ollama.show_model("a").values()) == {None}
