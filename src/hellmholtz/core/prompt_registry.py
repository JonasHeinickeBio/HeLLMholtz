"""Versioned Jinja2 prompt templates stored as one YAML file per prompt."""

from collections.abc import Hashable
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Annotated, Any

from jinja2 import StrictUndefined, TemplateError, meta
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
import yaml

from hellmholtz.core.prompts import Message, Prompt

PROMPTS_DIR_ENV = "HELLM_PROMPTS_DIR"
DEFAULT_PROMPTS_DIR = "prompts"
_NAME_RE = re.compile(r"[a-z0-9_-]+")

_ENV = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)


class PromptRegistryError(ValueError):
    """An invalid prompt file, an unknown reference or a failed render."""


def _template_variables(source: str) -> set[str]:
    return set(meta.find_undeclared_variables(_ENV.parse(source))) - set(_ENV.globals)


class _TemplateMessage(Message):
    model_config = ConfigDict(extra="forbid")

    @field_validator("content")
    @classmethod
    def validate_template(cls, v: str) -> str:
        try:
            _template_variables(v)
        except TemplateError as e:
            raise ValueError(f"Invalid Jinja2 template: {e}") from e
        return v


class _Version(BaseModel):
    model_config = ConfigDict(extra="forbid")

    notes: str | None = None
    messages: list[_TemplateMessage] = Field(min_length=1)


class _PromptFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = Field(min_length=1)
    category: str = Field(default="registry", min_length=1)
    versions: dict[Annotated[int, Field(strict=True, gt=0)], _Version] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        if not _NAME_RE.fullmatch(v):
            raise ValueError("Name may only contain lowercase letters, digits, '-' and '_'")
        return v


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader keeps the last of two equal keys, which would hide a version."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        keys = [key.value for key, _ in node.value]
        duplicates = sorted({str(k) for k in keys if isinstance(k, str) and keys.count(k) > 1})
        if duplicates:
            raise yaml.constructor.ConstructorError(
                None, None, f"duplicate keys: {', '.join(duplicates)}", node.start_mark
            )
        return super().construct_mapping(node, deep=deep)


class PromptVersion:
    """One version of a registry prompt."""

    def __init__(self, prompt: _PromptFile, version: int) -> None:
        data = prompt.versions[version]
        self.name = prompt.name
        self.version = version
        self.description = prompt.description
        self.category = prompt.category
        self.notes = data.notes
        self.messages: list[Message] = list(data.messages)

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def hash(self) -> str:
        """First 12 hex digits of the SHA-256 of the unrendered messages."""
        canonical = json.dumps(
            [m.model_dump(exclude_none=True) for m in self.messages],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]

    @property
    def variables(self) -> list[str]:
        return sorted(set().union(*(_template_variables(m.content) for m in self.messages)))

    def render(self, /, **variables: Any) -> list[dict[str, str]]:
        """Fill the templates and return messages in OpenAI format.

        Every template variable has to be given, and no others.
        """
        missing = sorted(set(self.variables) - set(variables))
        unknown = sorted(set(variables) - set(self.variables))
        problems = []
        if missing:
            problems.append(f"missing variables: {', '.join(missing)}")
        if unknown:
            problems.append(f"unknown variables: {', '.join(unknown)}")
        if problems:
            expected = ", ".join(self.variables) or "none"
            raise PromptRegistryError(
                f"{self.ref}: {'; '.join(problems)} (template variables: {expected})"
            )
        try:
            return [
                Message(
                    role=m.role,
                    content=_ENV.from_string(m.content).render(variables),
                    name=m.name,
                ).model_dump(exclude_none=True)
                for m in self.messages
            ]
        except (TemplateError, TypeError, ValueError, ArithmeticError) as e:
            raise PromptRegistryError(f"{self.ref}: rendering failed: {e}") from e


def to_benchmark_prompt(version: PromptVersion, variables: dict[str, Any]) -> Prompt:
    """Render a registry version into a benchmark prompt with id ``name@version``."""
    messages = version.render(**variables)
    try:
        return Prompt.from_dict(
            {
                "id": version.ref,
                "category": version.category,
                "description": f"{version.description} (hash {version.hash})",
                "messages": messages,
            }
        )
    except ValidationError as e:
        raise PromptRegistryError(f"{version.ref}: not usable as a benchmark prompt: {e}") from e


class PromptRegistry:
    """A directory of ``<name>.yaml`` prompt files."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self.directory = Path(directory or os.environ.get(PROMPTS_DIR_ENV) or DEFAULT_PROMPTS_DIR)

    def _names(self) -> list[str]:
        if not self.directory.is_dir():
            raise PromptRegistryError(f"Prompt directory not found: {self.directory}")
        return sorted(path.stem for path in self.directory.glob("*.yaml"))

    def _load(self, name: str) -> _PromptFile:
        path = self.directory / f"{name}.yaml"
        try:
            data = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)  # nosec B506 - SafeLoader subclass
            prompt = _PromptFile.model_validate(data)
        except (OSError, UnicodeDecodeError, yaml.YAMLError, ValidationError) as e:
            raise PromptRegistryError(f"Invalid prompt file {path}: {e}") from e
        if prompt.name != name:
            raise PromptRegistryError(
                f"Invalid prompt file {path}: name '{prompt.name}' differs from the file name"
            )
        return prompt

    def versions(self, name: str) -> list[PromptVersion]:
        """All versions of a prompt, oldest first."""
        names = self._names()
        if name not in names:
            raise PromptRegistryError(
                f"Unknown prompt '{name}' in {self.directory}. "
                f"Available: {', '.join(names) or 'none'}"
            )
        prompt = self._load(name)
        return [PromptVersion(prompt, number) for number in sorted(prompt.versions)]

    def get(self, ref: str) -> PromptVersion:
        """Resolve ``name`` (latest version) or ``name@<version>``."""
        name, separator, wanted = ref.partition("@")
        versions = self.versions(name)
        if not separator:
            return versions[-1]
        for version in versions:
            if str(version.version) == wanted:
                return version
        available = ", ".join(str(v.version) for v in versions)
        raise PromptRegistryError(
            f"Unknown version '{wanted}' of prompt '{name}'. Available: {available}"
        )

    def list(self) -> list[dict[str, Any]]:
        """Name, latest version, description and version count of every prompt."""
        rows = []
        for name in self._names():
            prompt = self._load(name)
            rows.append(
                {
                    "name": prompt.name,
                    "latest": max(prompt.versions),
                    "description": prompt.description,
                    "versions": len(prompt.versions),
                }
            )
        return rows
