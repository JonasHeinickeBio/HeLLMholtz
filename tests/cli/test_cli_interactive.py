"""Tests for the interactive chat command."""

import json
from pathlib import Path
import stat
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from hellmholtz.cli import app, interactive
from hellmholtz.cli.interactive import ChatSession, chat_dir, read_message, run_chat


@pytest.fixture(autouse=True)
def chats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "chats"
    monkeypatch.setenv("HELLM_CHAT_DIR", str(directory))
    monkeypatch.chdir(tmp_path)
    return directory


@pytest.fixture
def mock_chat(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    sent: list[list[dict[str, str]]] = []

    def answer(**kwargs: object) -> str:
        sent.append([dict(m) for m in kwargs["messages"]])  # type: ignore[attr-defined]
        return f"answer {len(sent)}"

    mock = MagicMock(side_effect=answer)
    mock.sent = sent
    monkeypatch.setattr(interactive, "chat", mock)
    return mock


def scripted(*items: object):
    """A read_line that returns or raises the items in order, then EOF."""
    queue = list(items)

    def read_line(prompt: str) -> str:
        if not queue:
            raise EOFError
        item = queue.pop(0)
        if isinstance(item, type) and issubclass(item, BaseException):
            raise item
        return str(item)

    return read_line


def stored(chats: Path, name: str) -> dict:
    return json.loads((chats / f"{name}.json").read_text())


def test_chat_dir_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HELLM_CHAT_DIR")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert chat_dir() == tmp_path / "xdg" / "hellmholtz" / "chats"
    monkeypatch.delenv("XDG_DATA_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert chat_dir() == tmp_path / ".local/share/hellmholtz/chats"


def test_new_session_file(chats: Path, mock_chat: MagicMock) -> None:
    session = ChatSession("work", "m:one", temperature=0.2, max_tokens=50)
    run_chat(session, scripted("hello"), plain=True)

    path = chats / "work.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    data = stored(chats, "work")
    assert data["model"] == "m:one"
    assert data["created"] and data["updated"]
    assert data["messages"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "answer 1"},
    ]
    assert mock_chat.call_args.kwargs["temperature"] == 0.2
    assert mock_chat.call_args.kwargs["max_tokens"] == 50
    assert [p.name for p in chats.iterdir()] == ["work.json"]


def test_resume_sends_earlier_messages(mock_chat: MagicMock) -> None:
    run_chat(ChatSession("work", "m", system="be brief"), scripted("first"), plain=True)
    run_chat(ChatSession("work", "m"), scripted("second"), plain=True)

    assert [m["content"] for m in mock_chat.sent[1]] == [
        "be brief",
        "first",
        "answer 1",
        "second",
    ]


@pytest.mark.parametrize("name", ["", "../x", "a/b", "a\\b", "a b", "ä"])
def test_invalid_session_name(name: str) -> None:
    with pytest.raises(ValueError, match="Invalid session name"):
        ChatSession(name, "m")


@pytest.mark.parametrize(
    "content",
    ["{", "[]", '{"created": "x", "messages": {}}', '{"created": "x", "messages": [1]}'],
)
def test_corrupt_file_is_reported_and_kept(chats: Path, content: str) -> None:
    chats.mkdir()
    path = chats / "bad.json"
    path.write_text(content)

    with pytest.raises(ValueError, match="bad.json"):
        ChatSession("bad", "m")
    assert path.read_text() == content


def test_failed_save_leaves_old_file_and_no_temp(
    chats: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = ChatSession("work", "m")
    session.save()
    before = (chats / "work.json").read_text()

    def fail(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(interactive.os, "replace", fail)
    session.model = "other"
    with pytest.raises(OSError, match="disk full"):
        session.save()

    assert [p.name for p in chats.iterdir()] == ["work.json"]
    assert (chats / "work.json").read_text() == before


def test_help_exit_and_unknown(mock_chat: MagicMock) -> None:
    session = ChatSession("s", "m")
    assert "/save" in (session.handle_command("/help") or "")
    assert session.handle_command("/exit") is None
    assert "/help" in (session.handle_command("/nope x") or "")
    mock_chat.assert_not_called()


def test_clear_keeps_system(chats: Path, mock_chat: MagicMock) -> None:
    session = ChatSession("s", "m", system="sys")
    session.send("hi")
    session.handle_command("/clear")
    assert stored(chats, "s")["messages"] == [{"role": "system", "content": "sys"}]


def test_model_system_and_config(chats: Path, mock_chat: MagicMock) -> None:
    session = ChatSession("s", "m", system="old")
    assert session.handle_command("/model") == "Usage: /model NAME"
    assert session.handle_command("/system") == "Usage: /system TEXT"
    session.handle_command("/model other")
    session.handle_command("/system new text")
    session.send("hi")

    assert mock_chat.call_args.kwargs["model"] == "other"
    assert mock_chat.sent[0][0] == {"role": "system", "content": "new text"}
    assert len(mock_chat.sent[0]) == 2
    config = session.handle_command("/config") or ""
    assert "model: other" in config
    assert str(chats / "s.json") in config
    assert "messages: 3" in config


def test_history_and_sessions(mock_chat: MagicMock) -> None:
    session = ChatSession("s", "m")
    assert session.handle_command("/history") == "No messages yet."
    assert session.handle_command("/sessions") == "No stored sessions."
    session.send("x" * 200 + "\nmore")
    session.save()

    history = (session.handle_command("/history") or "").splitlines()
    assert history == [f"1. user: {'x' * 80}...", "2. assistant: answer 1"]
    listing = session.handle_command("/sessions") or ""
    assert listing.startswith("s  ")
    assert f"{session.path.stat().st_size} bytes" in listing


def test_save_does_not_overwrite_without_force(tmp_path: Path, mock_chat: MagicMock) -> None:
    session = ChatSession("s", "m")
    session.send("hi")
    session.handle_command("/save")
    exported = tmp_path / "s.md"
    assert stat.S_IMODE(exported.stat().st_mode) == 0o600
    assert "## user\n\nhi" in exported.read_text()
    assert "## assistant\n\nanswer 1" in exported.read_text()

    target = tmp_path / "my notes.md"
    target.write_text("keep")
    assert "--force" in (session.handle_command(f"/save {target}") or "")
    assert target.read_text() == "keep"
    session.handle_command(f"/save {target} --force")
    assert target.read_text().startswith("# Chat s")


def test_double_slash_is_sent_as_text(mock_chat: MagicMock) -> None:
    run_chat(ChatSession("s", "m"), scripted("//clear", "/nope"), plain=True)
    assert mock_chat.call_count == 1
    assert mock_chat.sent[0][-1]["content"] == "/clear"


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
def test_failed_request_keeps_session_usable(
    chats: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: BaseException,
) -> None:
    mock = MagicMock(side_effect=["one", error, "three"])
    monkeypatch.setattr(interactive, "chat", mock)
    session = ChatSession("s", "m")
    run_chat(session, scripted("a", "b", "c"), plain=True)

    assert [m["content"] for m in stored(chats, "s")["messages"]] == ["a", "one", "c", "three"]
    captured = capsys.readouterr()
    if isinstance(error, KeyboardInterrupt):
        assert "Request cancelled." in captured.out
    else:
        assert "Error: boom" in captured.err


def test_failed_save_still_shows_answer(
    monkeypatch: pytest.MonkeyPatch,
    mock_chat: MagicMock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    session = ChatSession("s", "m")
    monkeypatch.setattr(session, "save", MagicMock(side_effect=OSError("read-only")))
    run_chat(session, scripted("a", "b"), plain=True)

    captured = capsys.readouterr()
    assert "answer 2" in captured.out
    assert "read-only" in captured.err


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (["one \\", "two\\", "three"], "one \ntwo\nthree"),
        (['"""', "a \\", "", "/exit", '"""'], "a \\\n\n/exit"),
        (["plain"], "plain"),
    ],
)
def test_read_message(lines: list[str], message: str) -> None:
    assert read_message(scripted(*lines)) == message


@pytest.mark.parametrize("lines", [['"""', "a"], ["a \\"]])
def test_eof_inside_a_message_cancels_it(lines: list[str]) -> None:
    with pytest.raises(KeyboardInterrupt):
        read_message(scripted(*lines))


def test_ctrl_c_during_input_keeps_session(mock_chat: MagicMock) -> None:
    run_chat(ChatSession("s", "m"), scripted(KeyboardInterrupt, "", "hi"), plain=True)
    assert mock_chat.call_count == 1


def test_exit_ends_the_loop(mock_chat: MagicMock) -> None:
    run_chat(ChatSession("s", "m"), scripted("/exit", "never"), plain=True)
    mock_chat.assert_not_called()


def test_command_end_to_end(chats: Path, mock_chat: MagicMock) -> None:
    result = CliRunner().invoke(
        app,
        ["chat-interactive", "--model", "m", "--session", "cli"],
        input="hi \\\nthere\n/config\n/exit\nignored\n",
    )

    assert result.exit_code == 0, result.output
    assert "answer 1" in result.output
    assert "temperature: 0.7" in result.output
    assert mock_chat.sent == [[{"role": "user", "content": "hi \nthere"}]]
    assert len(stored(chats, "cli")["messages"]) == 2


def test_command_ends_on_eof_with_new_session(chats: Path, mock_chat: MagicMock) -> None:
    result = CliRunner().invoke(app, ["chat-interactive", "--model", "m"], input="hi\n")

    assert result.exit_code == 0, result.output
    assert len(list(chats.glob("*.json"))) == 1


def test_command_rejects_bad_session() -> None:
    result = CliRunner().invoke(app, ["chat-interactive", "--model", "m", "--session", "a/b"])
    assert result.exit_code == 1
    assert "Invalid session name" in result.output


@pytest.mark.parametrize(
    ("tty", "args", "rendered"),
    [(False, [], False), (True, [], True), (True, ["--plain"], False)],
)
def test_output_mode(
    monkeypatch: pytest.MonkeyPatch, tty: bool, args: list[str], rendered: bool
) -> None:
    monkeypatch.setattr(interactive, "chat", MagicMock(return_value="**bold**"))
    fake_sys = MagicMock(platform="win32")
    fake_sys.stdout.isatty.return_value = tty
    monkeypatch.setattr(interactive, "sys", fake_sys)

    result = CliRunner().invoke(app, ["chat-interactive", "--model", "m", *args], input="hi\n")

    assert result.exit_code == 0, result.output
    assert ("**bold**" not in result.output) is rendered
    assert "bold" in result.output


@pytest.mark.parametrize(("options", "cache"), [([], None), (["--no-cache"], False)])
def test_cache_option(mock_chat: MagicMock, options: list[str], cache: bool | None) -> None:
    result = CliRunner().invoke(
        app, ["chat-interactive", "--model", "m", *options], input="hello\n"
    )
    assert result.exit_code == 0, result.output
    assert mock_chat.call_args.kwargs["cache"] is cache
