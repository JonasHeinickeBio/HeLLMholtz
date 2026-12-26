from dataclasses import dataclass, field
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

from hellmholtz.providers.blablador_api import DEFAULT_API_BASE

# Configuration directories
USER_CONFIG_DIR = Path.home() / ".config" / "hellmholtz"
USER_CONFIG_FILE = USER_CONFIG_DIR / ".env"

# The project search does not go above a directory that holds one of these.
_PROJECT_MARKERS = (".git", "pyproject.toml")

logger = logging.getLogger(__name__)
_loaded_env_files: list[Path] = []


def find_project_env(start: Path | None = None) -> Path | None:
    """Return the ``.env`` in *start* (default: working directory) or a parent.

    The search ends at the home directory and at the first directory that has
    ``.git`` or ``pyproject.toml``.
    """
    directory = (start or Path.cwd()).resolve()
    home = Path.home().resolve()
    for current in (directory, *directory.parents):
        candidate = current / ".env"
        if candidate.is_file():
            return candidate
        if current == home or any((current / marker).exists() for marker in _PROJECT_MARKERS):
            break
    return None


def loaded_env_files() -> list[Path]:
    """Return the ``.env`` files that were read, in the order they were read."""
    return list(_loaded_env_files)


def _project_env_path() -> Path | None:
    """Return the project file: ``HELLM_ENV_FILE`` if set, else the search result."""
    explicit = os.environ.get("HELLM_ENV_FILE")
    try:
        if not explicit:
            return find_project_env()
        path = Path(explicit).expanduser().absolute()
        if path.is_file():
            return path
        logger.warning("HELLM_ENV_FILE: no file at %s", path)
    except OSError as exc:
        logger.warning("Could not look for the project .env (%s)", type(exc).__name__)
    return None


def _read_env_file(path: Path, *, override: bool) -> None:
    try:
        load_dotenv(path, override=override)
    except (OSError, UnicodeDecodeError) as exc:
        # The exception text can quote file content, so only its type is logged.
        logger.warning("Could not read %s (%s)", path, type(exc).__name__)
    else:
        _loaded_env_files.append(path)


def _load_user_config() -> None:
    """Load the user and project ``.env`` files into the environment.

    A value in the project file wins over the environment, which wins over the
    user file.
    """
    _loaded_env_files.clear()
    # The project file must not replace a set variable with an empty one, so
    # remember the real values first.
    preexisting = {k: v for k, v in os.environ.items() if v}

    # First, try to load from user config directory
    if USER_CONFIG_FILE.exists():
        _read_env_file(USER_CONFIG_FILE, override=False)

    # Then load project-local .env with override=True so it replaces user config
    project_env = _project_env_path()
    if project_env:
        _read_env_file(project_env, override=True)

    # Restore real environment values that a .env file replaced with an empty
    # one (e.g. a placeholder ``OPENAI_API_KEY=""`` must not wipe out a key
    # exported in the shell - this matters for ``hellm proxy``, where the
    # litellm subprocess inherits the resolved environment).
    for key, value in preexisting.items():
        if not os.environ.get(key):
            os.environ[key] = value


# Load configuration with user-level support
_load_user_config()


@dataclass
class Settings:
    """Centralized configuration for Helmholtz LLM Suite."""

    default_models: list[str] = field(default_factory=list)
    blablador_api_key: str | None = None
    blablador_base_url: str | None = None
    systemone_endpoint: str | None = None
    timeout_seconds: float = 30.0

    # Local Ollama server and chat fallback chain
    ollama_base_url: str | None = None
    ollama_model: str | None = None
    fallback_models: list[str] = field(default_factory=list)

    # Provider keys (read directly from env, but can be accessed here if needed)
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    anthropic_api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    google_api_key: str | None = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY"))


def get_settings() -> Settings:
    """Load settings from environment variables."""

    # Parse default models
    models_str = os.getenv("AISUITE_DEFAULT_MODELS", "")
    default_models = [m.strip() for m in models_str.split(",") if m.strip()]

    # Blablador config
    blablador_key = os.getenv("BLABLADOR_API_KEY")
    blablador_url = os.getenv("BLABLADOR_API_BASE") or DEFAULT_API_BASE

    # System-One (Jev-compatible) endpoint override; when unset, the client
    # defaults to the dedicated Laya host (see providers.systemone).
    systemone_endpoint = os.getenv("SYSTEMONE_ENDPOINT")

    # Ollama: server URL (also read by aisuite) and preferred local model
    ollama_base_url = os.getenv("OLLAMA_API_URL") or None
    ollama_model = os.getenv("HELLM_OLLAMA_MODEL") or None

    # Fallback chain tried in order when the primary model fails
    fallback_str = os.getenv("HELLM_FALLBACK_MODELS", "")
    fallback_models = [m.strip() for m in fallback_str.split(",") if m.strip()]

    # Timeout
    try:
        timeout = float(os.getenv("HELMHOLTZ_TIMEOUT_SECONDS", "30.0"))
    except ValueError:
        timeout = 30.0

    return Settings(
        default_models=default_models,
        blablador_api_key=blablador_key,
        blablador_base_url=blablador_url,
        systemone_endpoint=systemone_endpoint,
        timeout_seconds=timeout,
        ollama_base_url=ollama_base_url,
        ollama_model=ollama_model,
        fallback_models=fallback_models,
    )
