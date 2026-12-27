"""Interactive chat command with stored sessions and slash commands."""

from collections.abc import Callable
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from rich.console import Console
from rich.markdown import Markdown
import typer

from hellmholtz.client import chat

_HELP = """\
/help                  show this help
/clear                 drop the conversation, keep the system message
/save [PATH] [--force] export as Markdown (default: <session>.md)
/config                show model, settings and session file
/model NAME            use another model for the next turns
/system TEXT           set or replace the system message
/history               list the turns
/sessions              list stored sessions
/exit                  leave (also Ctrl-D)

End a line with \\ to continue it, or wrap several lines in two lines of \"\"\".
Start a message with // to send text that begins with /."""

_BLOCK = '"""'
_PREVIEW_CHARS = 80


def chat_dir() -> Path:
    """Directory that holds the session files."""
    override = os.environ.get("HELLM_CHAT_DIR")
    if override:
        return Path(override).expanduser()
    data_home = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(data_home).expanduser() / "hellmholtz" / "chats"


class ChatSession:
    """A conversation, its settings and the JSON file it is stored in."""

    def __init__(
        self,
        name: str,
        model: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cache: bool | None = None,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise ValueError(
                f"Invalid session name {name!r}: use only letters, digits, '-', '_' and '.'"
            )
        self.name = name
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cache = cache
        self.path = chat_dir() / f"{name}.json"
        self.created = datetime.now().astimezone().isoformat()
        self.messages: list[dict[str, str]] = []
        self._load()
        if system is not None:
            self.set_system(system)

    def _load(self) -> None:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return
        try:
            data = json.loads(raw)
            created, messages = data["created"], data["messages"]
            if not isinstance(messages, list) or not all(
                isinstance(m["role"], str) and isinstance(m["content"], str) for m in messages
            ):
                raise ValueError("messages must be a list of role/content strings")
        except (ValueError, KeyError, TypeError) as e:
            raise ValueError(f"Corrupt session file {self.path}: {e!r}") from e
        self.created, self.messages = created, messages

    def save(self) -> None:
        """Write the session file atomically, readable by the owner only."""
        data = {
            "model": self.model,
            "created": self.created,
            "updated": datetime.now().astimezone().isoformat(),
            "messages": self.messages,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # mkstemp creates the file with mode 0600
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, self.path)
        finally:
            Path(tmp).unlink(missing_ok=True)

    def set_system(self, text: str) -> None:
        others = [m for m in self.messages if m["role"] != "system"]
        self.messages = [{"role": "system", "content": text}, *others]

    def send(self, text: str) -> str:
        """Ask the model. The turn is kept only if the request succeeds."""
        self.messages.append({"role": "user", "content": text})
        try:
            reply = chat(
                model=self.model,
                messages=self.messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                cache=self.cache,
            )
        except BaseException:  # includes Ctrl-C; re-raised
            self.messages.pop()
            raise
        self.messages.append({"role": "assistant", "content": reply})
        return reply

    def handle_command(self, line: str) -> str | None:
        """Run a slash command. Returns the text to show, or None to leave."""
        name, _, arg = line.partition(" ")
        arg = arg.strip()
        if name == "/exit":
            return None
        handlers: dict[str, Callable[[str], str]] = {
            "/help": lambda _: _HELP,
            "/clear": self._clear,
            "/save": self._export,
            "/config": self._config,
            "/model": self._set_model,
            "/system": self._system,
            "/history": self._history,
            "/sessions": self._sessions,
        }
        if name not in handlers:
            return f"Unknown command: {name}. Type /help for the list of commands."
        return handlers[name](arg)

    def _clear(self, _: str) -> str:
        self.messages = [m for m in self.messages if m["role"] == "system"]
        self.save()
        return "Conversation cleared."

    def _export(self, arg: str) -> str:
        force = arg == "--force" or arg.endswith(" --force")
        if force:
            arg = arg.removesuffix("--force").strip()
        path = Path(arg or f"{self.name}.md").expanduser()
        parts = [f"# Chat {self.name}", f"Model: {self.model}"]
        parts += [f"## {m['role']}\n\n{m['content']}" for m in self.messages]
        flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if force else os.O_EXCL)
        try:
            fd = os.open(path, flags, 0o600)
        except FileExistsError:
            return f"{path} exists. Use /save {path} --force to overwrite it."
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("\n\n".join(parts) + "\n")
        return f"Saved to {path}"

    def _config(self, _: str) -> str:
        return (
            f"model: {self.model}\n"
            f"temperature: {self.temperature}\n"
            f"max tokens: {self.max_tokens}\n"
            f"session file: {self.path}\n"
            f"messages: {len(self.messages)}"
        )

    def _set_model(self, arg: str) -> str:
        if not arg:
            return "Usage: /model NAME"
        self.model = arg
        self.save()
        return f"Model set to {arg}."

    def _system(self, arg: str) -> str:
        if not arg:
            return "Usage: /system TEXT"
        self.set_system(arg)
        self.save()
        return "System message set."

    def _history(self, _: str) -> str:
        lines = []
        for number, message in enumerate(self.messages, 1):
            text = " ".join(message["content"].split())
            if len(text) > _PREVIEW_CHARS:
                text = text[:_PREVIEW_CHARS] + "..."
            lines.append(f"{number}. {message['role']}: {text}")
        return "\n".join(lines) or "No messages yet."

    def _sessions(self, _: str) -> str:
        lines = []
        for path in sorted(self.path.parent.glob("*.json")):
            stat = path.stat()
            date = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
            lines.append(f"{path.stem}  {date}  {stat.st_size} bytes")
        return "\n".join(lines) or "No stored sessions."


def read_message(read_line: Callable[[str], str]) -> str:
    """Read one message, which may span several lines.

    Raises:
        EOFError: At the end of input on an empty prompt.
        KeyboardInterrupt: If the input was cancelled.
    """
    line = read_line("you> ")
    try:
        if line == _BLOCK:
            lines: list[str] = []
            while (line := read_line("... ")) != _BLOCK:
                lines.append(line)
            return "\n".join(lines)
        lines = []
        while line.endswith("\\"):
            lines.append(line[:-1])
            line = read_line("... ")
        return "\n".join([*lines, line])
    except EOFError:
        # Ctrl-D in the middle of a message drops it without leaving the chat
        raise KeyboardInterrupt from None


def _respond(session: ChatSession, message: str, console: Console, plain: bool) -> bool:
    """Run a command or send a message. Returns False to leave the chat."""
    if message.startswith("//"):
        message = message[1:]
    elif message.startswith("/"):
        output = session.handle_command(message)
        if output is not None:
            typer.echo(output)
        return output is not None
    reply = session.send(message)
    if plain:
        typer.echo(reply)
    else:
        console.print(Markdown(reply))
    session.save()
    return True


def run_chat(session: ChatSession, read_line: Callable[[str], str], *, plain: bool) -> None:
    """Read messages and print answers until /exit or end of input."""
    console = Console()
    typer.echo(
        f"Session {session.name}, model {session.model}, "
        f"{len(session.messages)} messages. /help lists the commands."
    )
    while True:
        try:
            message = read_message(read_line)
        except EOFError:
            typer.echo()
            return
        except KeyboardInterrupt:
            typer.echo("\nInput cancelled.")
            continue
        if not message.strip():
            continue
        try:
            if not _respond(session, message, console, plain):
                return
        except KeyboardInterrupt:
            typer.echo("\nRequest cancelled.")
        except Exception as e:
            # handle_error() would exit; the chat has to go on
            typer.echo(f"Error: {e}", err=True)


def register_interactive_commands(app: typer.Typer) -> None:
    """Register the interactive chat command to the app."""

    @app.command(name="chat-interactive")
    def chat_interactive_cmd(
        model: str = typer.Option(..., help="Model name (e.g., openai:gpt-4o)"),
        session: str | None = typer.Option(
            None, help="Session to resume or create (default: a new one named by time)"
        ),
        system: str | None = typer.Option(None, help="System message"),
        temperature: float = typer.Option(0.7, help="Temperature"),
        max_tokens: int | None = typer.Option(None, help="Max tokens"),
        plain: bool = typer.Option(False, help="Print answers as raw text"),
        no_cache: bool = typer.Option(
            False, "--no-cache", help="Do not read or write the response cache"
        ),
    ) -> None:
        """Chat with an LLM in a loop, keeping the history."""
        from hellmholtz.cli.common import handle_error

        try:
            chat_session = ChatSession(
                session or datetime.now().strftime("%Y%m%d-%H%M%S-%f"),
                model,
                system=system,
                temperature=temperature,
                max_tokens=max_tokens,
                cache=False if no_cache else None,
            )
        except (ValueError, OSError) as e:
            handle_error(e, "Chat session error")
        if sys.stdin.isatty() and sys.platform != "win32":
            import readline  # noqa: F401  # gives input() line editing and arrow keys
        run_chat(chat_session, input, plain=plain or not sys.stdout.isatty())
