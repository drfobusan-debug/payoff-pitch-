import subprocess
from pathlib import Path

import pytest

PULL = Path(__file__).resolve().parents[2] / "scripts" / "cbb" / "macos" / "_pull.sh"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _commit(cwd: Path, name: str, text: str) -> str:
    (cwd / name).write_text(text)
    _git(cwd, "add", name)
    _git(cwd, "commit", "-qm", name)
    return _git(cwd, "rev-parse", "HEAD")


def _pull(cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", f'set -uo pipefail; . "{PULL}"; pull_latest; echo rc=$?'],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "CBB_PULL_PIP": "true", "HOME": str(cwd)},
    )


@pytest.fixture
def repos(tmp_path: Path) -> tuple[Path, Path]:
    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    _commit(origin, "engine.py", "v1\n")
    _commit(origin, "ledger.csv", "a\n")
    _git(tmp_path, "clone", "-q", str(origin), "mac")
    return origin, tmp_path / "mac"


def test_fast_forwards_main_and_keeps_unrelated_uncommitted_files(repos: tuple[Path, Path]) -> None:
    origin, mac = repos
    (mac / "ledger.csv").write_text("local edit\n")
    new = _commit(origin, "engine.py", "v2\n")
    out = _pull(mac)
    assert "rc=0" in out.stdout and "pulled" in out.stdout
    assert _git(mac, "rev-parse", "HEAD") == new
    assert (mac / "ledger.csv").read_text() == "local edit\n"


def test_an_uncommitted_file_the_merge_touches_leaves_the_checkout_alone(
    repos: tuple[Path, Path],
) -> None:
    origin, mac = repos
    was = _git(mac, "rev-parse", "HEAD")
    (mac / "engine.py").write_text("local edit\n")
    _commit(origin, "engine.py", "v2\n")
    out = _pull(mac)
    assert "rc=0" in out.stdout and "git pull failed" in out.stderr
    assert _git(mac, "rev-parse", "HEAD") == was
    assert (mac / "engine.py").read_text() == "local edit\n"


def test_a_branch_is_never_moved(repos: tuple[Path, Path]) -> None:
    origin, mac = repos
    _git(mac, "checkout", "-q", "-b", "devin/x")
    was = _git(mac, "rev-parse", "HEAD")
    _commit(origin, "engine.py", "v2\n")
    out = _pull(mac)
    assert "rc=0" in out.stdout and "not pulling" in out.stderr
    assert _git(mac, "rev-parse", "HEAD") == was


@pytest.mark.parametrize("job", ["cbb_audit", "cbb_card", "cbb_daily"])
def test_the_daily_jobs_pull_before_they_run(job: str) -> None:
    text = (PULL.parent / f"{job}.command").read_text()
    assert (
        text.index("_env.sh")
        < text.index("_pull.sh")
        < text.index("pull_latest\n")
        < text.index("\ncbb-engine ")
    )
