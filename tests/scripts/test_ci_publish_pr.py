"""scripts/ci_publish_pr.sh against a local bare repository and a stub `gh`."""

import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci_publish_pr.sh"
BRANCH = "automation/generated-updates"

# `gh pr list` prints $GH_OPEN_PR, `gh pr create` exits with $GH_CREATE_EXIT.
GH_STUB = """#!/bin/sh
echo "$*" >> "$GH_LOG"
case "$2" in
  list) printf '%s' "$GH_OPEN_PR" ;;
  create) exit "$GH_CREATE_EXIT" ;;
esac
"""


class Repo:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.origin = root / "origin.git"
        self.gh_log = root / "gh.log"
        stub = root / "bin" / "gh"
        stub.parent.mkdir()
        stub.write_text(GH_STUB)
        stub.chmod(0o755)
        # CI sets GITHUB_* variables that the script reads.
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT", "GH_"))}
        self.env.update(
            PATH=f"{stub.parent}{os.pathsep}{os.environ['PATH']}",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_AUTHOR_NAME="Test",
            GIT_AUTHOR_EMAIL="test@example.invalid",
            GIT_COMMITTER_NAME="Test",
            GIT_COMMITTER_EMAIL="test@example.invalid",
            GH_LOG=str(self.gh_log),
            GH_OPEN_PR="",
            GH_CREATE_EXIT="0",
        )
        self.git(root, "init", "--quiet", "--bare", "-b", "main", str(self.origin))
        seed = self.clone("seed")
        self.commit(seed, "status.txt", "initial\n")
        self.git(seed, "push", "--quiet", "origin", "HEAD:main")

    def git(self, cwd: Path, *args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, env=self.env, check=True, capture_output=True, text=True
        ).stdout

    def clone(self, name: str) -> Path:
        path = self.root / name
        self.git(self.root, "clone", "--quiet", str(self.origin), str(path))
        return path

    def commit(self, work: Path, name: str, content: str) -> None:
        (work / name).write_text(content)
        self.git(work, "add", name)
        self.git(work, "commit", "--quiet", "-m", f"change {name}")

    def run(self, work: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCRIPT), *args],
            cwd=work,
            env={**self.env, **env},
            capture_output=True,
            text=True,
        )

    def publish(self, work: Path, content: str, **env: str) -> subprocess.CompletedProcess[str]:
        (work / "status.txt").write_text(content)
        return self.run(work, "publish", "chore: update", "status.txt", **env)

    def branch_exists(self) -> bool:
        return bool(self.git(self.origin, "branch", "--list", BRANCH))

    def show(self, name: str) -> str:
        return self.git(self.origin, "show", f"{BRANCH}:{name}")

    def commits_ahead(self) -> int:
        return int(self.git(self.origin, "rev-list", "--count", f"main..{BRANCH}"))

    def gh_calls(self) -> list[str]:
        return self.gh_log.read_text().splitlines() if self.gh_log.exists() else []


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


def test_no_changes_commits_and_pushes_nothing(repo):
    work = repo.clone("work")
    result = repo.run(work, "publish", "chore: update", "status.txt")

    assert result.returncode == 0, result.stderr
    assert "No changes" in result.stdout
    assert not repo.branch_exists()
    assert repo.gh_calls() == []


def test_first_publish_creates_branch_and_pull_request(repo):
    result = repo.publish(repo.clone("work"), "first\n")

    assert result.returncode == 0, result.stderr
    assert repo.show("status.txt") == "first\n"
    assert any(c.startswith(f"pr create --head {BRANCH} --base main") for c in repo.gh_calls())


def test_second_publish_adds_a_commit_to_the_open_pull_request(repo):
    repo.publish(repo.clone("one"), "first\n")
    repo.gh_log.unlink()

    work = repo.clone("two")
    assert repo.run(work, "prepare").returncode == 0
    result = repo.publish(work, "second\n", GH_OPEN_PR="7")

    assert result.returncode == 0, result.stderr
    assert repo.commits_ahead() == 2
    assert [c.split()[1] for c in repo.gh_calls()] == ["list"]


def test_publish_rebases_when_the_branch_moved(repo):
    first, second = repo.clone("first"), repo.clone("second")
    repo.commit(first, "other.txt", "other\n")
    repo.publish(first, "from first\n")

    result = repo.publish(second, "from second\n")

    assert result.returncode == 0, result.stderr
    assert repo.show("status.txt") == "from second\n"
    assert repo.show("other.txt") == "other\n"


def test_failed_pull_request_creation_only_warns(repo):
    result = repo.publish(repo.clone("work"), "first\n", GH_CREATE_EXIT="1")

    assert result.returncode == 0, result.stderr
    assert "::warning::" in result.stdout
    assert "Allow GitHub Actions to create and approve pull requests" in result.stdout
    assert f"compare/main...{BRANCH}" in result.stdout
    assert repo.branch_exists()


def test_prepare_merges_the_automation_branch(repo):
    repo.publish(repo.clone("earlier"), "pending\n")
    moved = repo.clone("moved")
    repo.commit(moved, "code.txt", "new code\n")
    repo.git(moved, "push", "--quiet", "origin", "HEAD:main")

    work = repo.clone("work")
    result = repo.run(work, "prepare")

    assert result.returncode == 0, result.stderr
    assert (work / "status.txt").read_text() == "pending\n"
    assert (work / "code.txt").read_text() == "new code\n"


def test_prepare_fails_on_a_conflict(repo):
    repo.publish(repo.clone("earlier"), "pending\n")
    moved = repo.clone("moved")
    repo.commit(moved, "status.txt", "edited on main\n")
    repo.git(moved, "push", "--quiet", "origin", "HEAD:main")

    work = repo.clone("work")
    result = repo.run(work, "prepare")

    assert result.returncode == 1
    assert f"::error::{BRANCH} conflicts with main" in result.stdout
    assert repo.git(work, "status", "--porcelain") == ""


def test_runs_on_other_branches_publish_nothing(repo):
    result = repo.publish(repo.clone("work"), "first\n", GITHUB_REF_NAME="feature/x")

    assert result.returncode == 0, result.stderr
    assert "not published" in result.stdout
    assert not repo.branch_exists()
