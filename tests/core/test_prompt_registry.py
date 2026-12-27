"""Tests for hellmholtz.core.prompt_registry."""

from pathlib import Path

import pytest

from hellmholtz.core.prompt_registry import (
    PromptRegistry,
    PromptRegistryError,
    to_benchmark_prompt,
)

EXAMPLES = Path(__file__).parents[2] / "examples" / "prompts"

GREET = """
name: greet
description: Greet someone
versions:
  2:
    notes: Shorter
    messages:
      - role: user
        content: "Hi {{ who }}"
  1:
    messages:
      - role: system
        content: Be polite.
      - role: user
        content: "Say hello to {{ who }} {{ times }} times"
"""


def write(directory: Path, text: str, name: str = "greet") -> PromptRegistry:
    (directory / f"{name}.yaml").write_text(text)
    return PromptRegistry(directory)


def template(content: str) -> str:
    return (
        "name: greet\ndescription: d\nversions:\n  1:\n    messages:\n"
        f"      - role: user\n        content: {content!r}\n"
    )


def test_list_and_get(tmp_path):
    registry = write(tmp_path, GREET)
    assert registry.list() == [
        {"name": "greet", "latest": 2, "description": "Greet someone", "versions": 2}
    ]
    assert registry.get("greet").ref == "greet@2"
    pinned = registry.get("greet@1")
    assert pinned.version == 1
    assert pinned.category == "registry"
    assert pinned.variables == ["times", "who"]


def test_default_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("HELLM_PROMPTS_DIR", raising=False)
    assert PromptRegistry().directory == Path("prompts")
    monkeypatch.setenv("HELLM_PROMPTS_DIR", str(tmp_path))
    assert PromptRegistry().directory == tmp_path


def test_hash_stable_and_sensitive_to_edits(tmp_path):
    registry = write(tmp_path, GREET)
    first = registry.get("greet@1").hash
    assert len(first) == 12
    assert registry.get("greet@1").hash == first
    assert registry.get("greet@2").hash != first
    write(tmp_path, GREET.replace("Be polite.", "Be brief."))
    assert registry.get("greet@1").hash != first


def test_render(tmp_path):
    registry = write(tmp_path, GREET)
    assert registry.get("greet@1").render(who="<Ada>", times=2) == [
        {"role": "system", "content": "Be polite."},
        {"role": "user", "content": "Say hello to <Ada> 2 times"},
    ]


def test_render_missing_and_unknown_variables(tmp_path):
    version = write(tmp_path, GREET).get("greet@1")
    with pytest.raises(PromptRegistryError, match="missing variables: times"):
        version.render(who="Ada")
    with pytest.raises(PromptRegistryError, match="unknown variables: whom"):
        version.render(who="Ada", times=1, whom="Bob")


@pytest.mark.parametrize(
    "content",
    ["{{ ''.__class__ }}", "{{ ''.__class__.__mro__[1].__subclasses__() }}"],
)
def test_sandbox_blocks_attribute_access(tmp_path, content):
    version = write(tmp_path, template(content)).get("greet")
    with pytest.raises(PromptRegistryError, match="unsafe"):
        version.render()


def test_empty_rendered_message_is_an_error(tmp_path):
    version = write(tmp_path, template("{{ who }}")).get("greet")
    with pytest.raises(PromptRegistryError, match="rendering failed"):
        version.render(who="")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("name: greet", "name: other"),
        ("name: greet", "name: Greet!"),
        ("  2:\n", "  two:\n"),
        ("  2:\n", "  0:\n"),
        ("  2:\n", "  '2':\n"),
        ("  2:\n", "  1:\n"),
        ("role: system", "role: robot"),
        ("content: Be polite.", "content: '{{ broken'"),
        ("content: Be polite.", "content: '{{ x | nosuchfilter }}'"),
        ("notes: Shorter", "note: Shorter"),
    ],
)
def test_invalid_files_name_the_file(tmp_path, old, new):
    registry = write(tmp_path, GREET.replace(old, new))
    with pytest.raises(PromptRegistryError, match=r"greet\.yaml"):
        registry.get("greet")


@pytest.mark.parametrize("text", ["name: greet\ndescription: d\nversions: {}\n", "a: [", ""])
def test_empty_or_broken_files(tmp_path, text):
    registry = write(tmp_path, text)
    with pytest.raises(PromptRegistryError, match=r"greet\.yaml"):
        registry.list()


def test_unknown_prompt_and_version(tmp_path):
    registry = write(tmp_path, GREET)
    with pytest.raises(PromptRegistryError, match="Available: greet"):
        registry.get("nope")
    with pytest.raises(PromptRegistryError, match="Available: 1, 2"):
        registry.get("greet@3")
    with pytest.raises(PromptRegistryError, match="Unknown version ''"):
        registry.get("greet@")
    with pytest.raises(PromptRegistryError, match="not found"):
        PromptRegistry(tmp_path / "missing").list()


def test_to_benchmark_prompt(tmp_path):
    version = write(tmp_path, GREET).get("greet@1")
    prompt = to_benchmark_prompt(version, {"who": "Ada", "times": "2"})
    assert prompt.id == "greet@1"
    assert prompt.category == "registry"
    assert prompt.description == f"Greet someone (hash {version.hash})"
    assert prompt.to_openai_format() == version.render(who="Ada", times="2")


def test_benchmark_prompt_needs_a_user_message(tmp_path):
    registry = write(tmp_path, template("x").replace("role: user", "role: system"))
    with pytest.raises(PromptRegistryError, match="not usable"):
        to_benchmark_prompt(registry.get("greet"), {})


def test_shipped_examples_load():
    registry = PromptRegistry(EXAMPLES)
    assert [row["name"] for row in registry.list()] == ["explain-term", "summarize-abstract"]
