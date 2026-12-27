"""Tests for the response cache (no network)."""

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from hellmholtz.cli import app
from hellmholtz.client import ClientManager, chat, chat_with_fallback, check_model_availability
from hellmholtz.core import cache as cache_module
from hellmholtz.core.cache import ResponseCache
from hellmholtz.core.config import get_settings

MSGS = [{"role": "user", "content": "hi"}]


def _response(text: str | None) -> MagicMock:
    response = MagicMock()
    response.choices[0].message.content = text
    return response


@pytest.fixture
def create() -> Iterator[MagicMock]:
    """The provider's completion call."""
    provider = MagicMock()
    provider.chat.completions.create.return_value = _response("answer")
    with patch.object(ClientManager, "_default_instance", provider):
        yield provider.chat.completions.create


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HELLM_CACHE", "1")


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Settable time seen by the cache."""
    now = [1000.0]
    monkeypatch.setattr(cache_module.time, "time", lambda: now[0])
    return now


def _store() -> ResponseCache:
    settings = get_settings()
    return ResponseCache(settings.cache_dir, settings.cache_ttl, settings.cache_max_entries)


class TestChatCaching:
    def test_off_by_default(self, create: MagicMock) -> None:
        chat("a:b", MSGS)
        chat("a:b", MSGS)
        assert create.call_count == 2
        assert not _store().path.exists()

    def test_identical_call_is_a_hit(self, create: MagicMock, enabled: None) -> None:
        assert chat("a:b", MSGS, temperature=0.2) == "answer"
        assert chat("a:b", MSGS, temperature=0.2) == "answer"
        assert create.call_count == 1

    @pytest.mark.parametrize(
        ("model", "messages", "kwargs"),
        [
            ("a:other", MSGS, {}),
            ("a:b", [{"role": "user", "content": "bye"}], {}),
            ("a:b", MSGS, {"temperature": 0.9}),
            ("a:b", MSGS, {"max_tokens": 5}),
            ("a:b", MSGS, {"top_p": 0.5}),
        ],
    )
    def test_different_request_is_a_miss(
        self, create: MagicMock, enabled: None, model: str, messages: list, kwargs: dict
    ) -> None:
        chat("a:b", MSGS)
        chat(model, messages, **kwargs)
        assert create.call_count == 2

    def test_timeout_is_not_part_of_the_key(self, create: MagicMock, enabled: None) -> None:
        chat("a:b", MSGS, timeout=1)
        chat("a:b", MSGS, timeout=60)
        assert create.call_count == 1

    def test_cache_false_bypasses(self, create: MagicMock, enabled: None) -> None:
        chat("a:b", MSGS)
        create.return_value = _response("fresh")
        assert chat("a:b", MSGS, cache=False) == "fresh"
        assert chat("a:b", MSGS) == "answer"

    def test_cache_true_without_setting(self, create: MagicMock) -> None:
        chat("a:b", MSGS, cache=True)
        chat("a:b", MSGS, cache=True)
        assert create.call_count == 1
        assert "cache" not in create.call_args.kwargs

    def test_errors_are_not_cached(self, create: MagicMock, enabled: None) -> None:
        create.side_effect = [RuntimeError("down"), _response("answer")]
        with pytest.raises(RuntimeError):
            chat("a:b", MSGS)
        assert chat("a:b", MSGS) == "answer"

    @pytest.mark.parametrize("empty", ["", None])
    def test_empty_answers_are_not_cached(
        self, create: MagicMock, enabled: None, empty: str | None
    ) -> None:
        create.return_value = _response(empty)
        chat("a:b", MSGS)
        chat("a:b", MSGS)
        assert create.call_count == 2

    def test_unserialisable_argument_is_not_cached(
        self, create: MagicMock, enabled: None
    ) -> None:
        chat("a:b", MSGS, extra=object())
        chat("a:b", MSGS, extra=object())
        assert create.call_count == 2
        assert not _store().path.exists()

    def test_unusable_directory_warns_and_still_answers(
        self,
        create: MagicMock,
        enabled: None,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("")
        monkeypatch.setenv("HELLM_CACHE_DIR", str(blocker))
        assert chat("a:b", MSGS) == "answer"
        assert "Could not read the response cache" in caplog.text

    def test_fallback_answer_is_keyed_by_the_model_that_gave_it(
        self, create: MagicMock, enabled: None
    ) -> None:
        create.side_effect = [RuntimeError("down"), _response("from fallback")]
        assert chat_with_fallback("a:b", MSGS, fallbacks="openai:x") == "from fallback"
        assert chat("openai:x", MSGS) == "from fallback"
        create.side_effect = [_response("from primary")]
        assert chat("a:b", MSGS) == "from primary"

    def test_fallback_passes_cache_argument(self, create: MagicMock, enabled: None) -> None:
        chat_with_fallback("a:b", MSGS, cache=False)
        chat_with_fallback("a:b", MSGS, cache=False)
        assert create.call_count == 2
        assert "cache" not in create.call_args.kwargs

    def test_availability_check_ignores_the_cache(
        self, create: MagicMock, enabled: None
    ) -> None:
        chat("a:b", [{"role": "user", "content": "test"}], max_tokens=1, temperature=0)
        create.side_effect = RuntimeError("down")
        assert check_model_availability("a:b") is False


class TestResponseCache:
    def test_expired_entry_is_removed(self, tmp_path: Path, clock: list[float]) -> None:
        store = ResponseCache(tmp_path, ttl=10, max_entries=5)
        store.set("k", "v")
        clock[0] += 9
        assert store.get("k") == "v"
        clock[0] += 1
        assert store.get("k") is None
        assert store.stats().entries == 0

    def test_ttl_zero_never_expires(self, tmp_path: Path, clock: list[float]) -> None:
        store = ResponseCache(tmp_path, ttl=0, max_entries=5)
        store.set("k", "v")
        clock[0] += 10**9
        assert store.get("k") == "v"

    def test_oldest_entries_are_evicted(self, tmp_path: Path, clock: list[float]) -> None:
        store = ResponseCache(tmp_path, ttl=0, max_entries=2)
        for key in ("first", "second", "third"):
            store.set(key, key)
            clock[0] += 1
        assert store.get("first") is None
        assert store.get("second") == "second"
        assert store.get("third") == "third"

    def test_concurrent_set(self, tmp_path: Path) -> None:
        store = ResponseCache(tmp_path, ttl=0, max_entries=100)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda i: store.set(str(i), "v"), range(40)))
        assert store.stats().entries == 40


class TestSettings:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.delenv("HELLM_CACHE_DIR")
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        settings = get_settings()
        assert settings.cache_enabled is False
        assert settings.cache_ttl == 86400
        assert settings.cache_max_entries == 10000
        assert settings.cache_dir == tmp_path / "hellmholtz"

    @pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
    def test_enable_values(self, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
        monkeypatch.setenv("HELLM_CACHE", value)
        assert get_settings().cache_enabled is True

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("HELLM_CACHE_TTL", "soon"),
            ("HELLM_CACHE_TTL", "-1"),
            ("HELLM_CACHE_MAX_ENTRIES", "1.5"),
            ("HELLM_CACHE_MAX_ENTRIES", "0"),
        ],
    )
    def test_invalid_number_raises(
        self, monkeypatch: pytest.MonkeyPatch, name: str, value: str
    ) -> None:
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=name):
            get_settings()


class TestCacheCli:
    def test_stats_and_clear(self) -> None:
        runner = CliRunner()
        result = runner.invoke(app, ["cache", "stats"])
        assert "Entries: 0" in result.output
        assert not _store().path.exists()

        _store().set("k", "v")
        assert "Entries: 1" in runner.invoke(app, ["cache", "stats"]).output
        result = runner.invoke(app, ["cache", "clear"])
        assert result.exit_code == 0
        assert "Removed 1" in result.output
        assert _store().stats().entries == 0

    def test_no_cache_flag(self, create: MagicMock, enabled: None) -> None:
        runner = CliRunner()
        for _ in range(2):
            result = runner.invoke(app, ["chat", "--model", "a:b", "--no-cache", "hi"])
            assert result.exit_code == 0
        assert create.call_count == 2
