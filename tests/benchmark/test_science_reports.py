"""Science scores from `write_results` in the dashboard, leaderboard and docs pages."""

import importlib.util
import json
from pathlib import Path

from hellmholtz.benchmark.prompts import get_all_prompts
from hellmholtz.integrations.lm_eval import write_results

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_dashboard = _load("build_dashboard")
build_docs = _load("build_docs")


def _science_file(tmp_path, model, scores):
    results = {
        task: {
            "exact_match,extract": score,
            "exact_match_stderr,extract": 0.0625,
            "sample_len": 50,
        }
        for task, score in scores.items()
    }
    output = tmp_path / f"science_{model.split(':')[-1]}"
    write_results({"results": results}, model, output, limit=50)
    return output.parent / f"{output.name}.json"


def _build(tmp_path, *science):
    prompt = get_all_prompts()[0]
    results = tmp_path / "results.json"
    results.write_text(
        json.dumps(
            [{"model": "blablador:a", "prompt_id": prompt.id, "success": True, "final_score": 80}]
        )
    )
    readme = tmp_path / "README.md"
    readme.write_text("# Project\n")
    argv = [str(results)]
    if science:
        argv += ["--science", *map(str, science)]
    for flag, name in (
        ("--out-dir", "site"),
        ("--reports-dir", "reports"),
        ("--readme", "README.md"),
        ("--store", "store.json"),
        ("--history", "history.json"),
        ("--status", "no-status.yaml"),
    ):
        argv += [flag, str(tmp_path / name)]
    assert build_dashboard.main(argv) == 0
    data = json.loads((tmp_path / "site" / "data.json").read_text())
    return data, (tmp_path / "reports" / "leaderboard.md").read_text()


def _scores(data):
    return {(r["model"], r["task"]): r["score"] for r in data["science"]}


def test_science_block_and_leaderboard_table(tmp_path):
    science = _science_file(tmp_path, "blablador:a", {"hellm_sciq": 0.5})
    data, markdown = _build(tmp_path, science)

    row = data["science"][0]
    assert row.pop("date") == json.loads(science.read_text())["date"]
    assert row == {
        "model": "a",
        "task": "hellm_sciq",
        "metric": "exact_match",
        "score": 0.5,
        "stderr": 0.0625,
        "questions": 50,
    }
    assert "## Scientific datasets" in markdown
    assert "| `a` | hellm_sciq | exact_match | 0.500 | 0.062 | 50 |" in markdown


def test_second_run_replaces_only_its_own_model_and_task(tmp_path):
    first = _science_file(tmp_path, "blablador:a", {"hellm_sciq": 0.5, "hellm_pubmedqa": 0.4})
    other = _science_file(tmp_path, "openai:b", {"hellm_sciq": 0.6})
    before, _ = _build(tmp_path, first, other)

    again = _science_file(tmp_path, "blablador:a", {"hellm_sciq": 0.9})
    data, _ = _build(tmp_path, again)

    assert _scores(data) == {
        ("a", "hellm_pubmedqa"): 0.4,
        ("a", "hellm_sciq"): 0.9,
        ("openai:b", "hellm_sciq"): 0.6,
    }
    assert [(r["model"], r["score"], r["rank"]) for r in data["rows"]] == [
        (r["model"], r["score"], r["rank"]) for r in before["rows"]
    ]


def test_build_without_science_files_keeps_stored_scores(tmp_path):
    data, markdown = _build(tmp_path)
    assert data["science"] == [] and "Scientific datasets" not in markdown

    _build(tmp_path, _science_file(tmp_path, "blablador:a", {"hellm_sciq": 0.5}))
    data, markdown = _build(tmp_path)
    assert _scores(data) == {("a", "hellm_sciq"): 0.5}
    assert "## Scientific datasets" in markdown


def test_performance_page_has_science_section_only_with_scores():
    data = {
        "generated": "2027-02-01",
        "n_prompts": 1,
        "judges": [],
        "categories": [],
        "rows": [
            {
                "rank": 1,
                "display": "a",
                "family": "Other",
                "score": 80.0,
                "categories": {},
                "reliability": 100.0,
            }
        ],
    }
    assert "Scientific datasets" not in build_docs.performance_page(data, "b.md", None)

    data["science"] = [
        {
            "model": "a",
            "task": "hellm_sciq",
            "metric": "exact_match",
            "score": 0.5,
            "stderr": None,
            "questions": 50,
            "date": "2027-02-01",
        }
    ]
    page = build_docs.performance_page(data, "b.md", None)
    assert "## Scientific datasets" in page
    assert "| `a` | hellm_sciq | exact_match | 0.500 | – | 50 | 2027-02-01 |" in page
