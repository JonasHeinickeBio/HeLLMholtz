"""Print GitHub annotations for checks whose tools do not do it themselves.

Usage:
    ci_annotations.py audit <pip-audit JSON report>   one annotation per vulnerable package
    ci_annotations.py parse <file>...                 check that YAML, JSON and TOML files parse

Both commands exit 1 when they annotate something.
"""

import json
from pathlib import Path
import re
import sys
import tomllib

import yaml

LOCK_FILE = "poetry.lock"


def error(message: str, file: str, line: int) -> None:
    message = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::error file={file},line={line}::{message}")


def locked_line(lock_text: str, package: str) -> int:
    for number, line in enumerate(lock_text.splitlines(), 1):
        if line.lower() == f'name = "{package.lower()}"':
            return number
    return 1


def audit(report: Path, lock: Path) -> int:
    lock_text = lock.read_text(encoding="utf-8")
    found = 0
    for dependency in json.loads(report.read_text(encoding="utf-8"))["dependencies"]:
        vulns = dependency.get("vulns")
        if not vulns:
            continue
        found += 1
        ids = sorted({v["id"] for v in vulns})
        fixes = sorted({f for v in vulns for f in v["fix_versions"]})
        error(
            f"{dependency['name']} {dependency['version']}: {len(ids)} advisories; "
            f"fixed in {', '.join(fixes) or 'no release'}; {', '.join(ids)}",
            lock.name,
            locked_line(lock_text, dependency["name"]),
        )
    return 1 if found else 0


def parse_error(path: str) -> tuple[int, str] | None:
    """Return (line, message) if the file does not parse."""
    try:
        text = Path(path).read_text(encoding="utf-8")
        if path.endswith(".json"):
            json.loads(text)
        elif path.endswith(".toml"):
            tomllib.loads(text)
        else:
            # Syntax only: compose does not build the custom tags mkdocs.yml may use.
            list(yaml.compose_all(text, Loader=yaml.SafeLoader))
    except json.JSONDecodeError as e:
        return e.lineno, str(e)
    except yaml.MarkedYAMLError as e:
        return (e.problem_mark.line + 1 if e.problem_mark else 1), str(e)
    except (tomllib.TOMLDecodeError, yaml.YAMLError, UnicodeDecodeError) as e:
        match = re.search(r"at line (\d+)", str(e))
        return (int(match.group(1)) if match else 1), str(e)
    return None


def main(argv: list[str]) -> int:
    command, *paths = argv
    if command == "audit":
        return audit(Path(paths[0]), Path(LOCK_FILE))
    if command != "parse" or not paths:
        sys.exit(__doc__)
    status = 0
    for path in paths:
        failure = parse_error(path)
        if failure:
            error(failure[1], path, failure[0])
            status = 1
    print(f"Parsed {len(paths)} files")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
