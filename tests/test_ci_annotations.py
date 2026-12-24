import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "ci_annotations", Path(__file__).parents[1] / "scripts" / "ci_annotations.py"
)
ci_annotations = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_annotations)


def test_audit_annotates_vulnerable_packages_at_their_lock_line(tmp_path, capsys):
    lock = tmp_path / "poetry.lock"
    lock.write_text('[[package]]\nname = "safe"\n\n[[package]]\nname = "Bad"\n')
    report = tmp_path / "audit.json"
    vuln = {"id": "PYSEC-1", "fix_versions": ["2.0"]}
    report.write_text(
        json.dumps(
            {
                "dependencies": [
                    {"name": "safe", "version": "1.0", "vulns": []},
                    {"name": "bad", "version": "1.0", "vulns": [vuln, vuln]},
                ]
            }
        )
    )

    assert ci_annotations.audit(report, lock) == 1
    assert capsys.readouterr().out == (
        "::error file=poetry.lock,line=5::bad 1.0: 1 advisories; fixed in 2.0; PYSEC-1\n"
    )


def test_audit_passes_without_findings(tmp_path, capsys):
    lock = tmp_path / "poetry.lock"
    lock.write_text("")
    report = tmp_path / "audit.json"
    report.write_text('{"dependencies": [{"name": "safe", "version": "1.0", "vulns": []}]}')

    assert ci_annotations.audit(report, lock) == 0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("name", "content", "line"),
    [
        ("bad.json", '{\n  "a": 1,\n}', 3),
        ("bad.yaml", "a: 1\nb: [1\n", 3),
        ("bad.toml", "a = 1\nb = \n", 2),
    ],
)
def test_parse_annotates_the_broken_line(tmp_path, capsys, name, content, line):
    path = tmp_path / name
    path.write_text(content)

    assert ci_annotations.main(["parse", str(path)]) == 1
    assert f"::error file={path},line={line}::" in capsys.readouterr().out


def test_parse_accepts_custom_yaml_tags(tmp_path):
    path = tmp_path / "mkdocs.yml"
    path.write_text("format: !!python/name:pymdownx.superfences.fence_code_format\n")

    assert ci_annotations.main(["parse", str(path)]) == 0
