"""Reuse of stored results whose configuration matches but whose code commit differs, and the code state of a checkout."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from efe_picbreeder.provenance import build_provenance, code_diff_sha256, config_matches_ignoring_code, git_commit


def _rec(cfg: dict, commit: str, diff: str = "d0", upstream: dict | None = None) -> dict:
    return {
        "sha256": f"{commit}-{diff}-{sorted(cfg.items())}",
        "config": cfg,
        "upstream": upstream or {},
        "git_commit": commit,
        "code_diff_sha256": diff,
        "commit_in_hash": True,
        "schema": 1,
    }


def test_same_config_different_commit_matches() -> None:
    assert config_matches_ignoring_code(_rec({"a": 1}, "c1"), _rec({"a": 1}, "c2", "d9"))


def test_config_difference_does_not_match() -> None:
    assert not config_matches_ignoring_code(_rec({"a": 1}, "c1"), _rec({"a": 2}, "c1"))


def test_upstream_difference_does_not_match() -> None:
    assert not config_matches_ignoring_code(
        _rec({"a": 1}, "c1", upstream={"x": "h1"}), _rec({"a": 1}, "c2", upstream={"x": "h2"})
    )


def test_missing_record_does_not_match() -> None:
    assert not config_matches_ignoring_code(None, _rec({"a": 1}, "c1"))


def _git(repo: Path, *args: str) -> bytes:
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "core.autocrlf=false", *args],
                          cwd=repo, capture_output=True, check=True)
    return done.stdout


def _dirty_checkout(repo: Path, line: bytes) -> bytes:
    """A checkout with one committed file and ``line`` added to it without a commit; returns the diff."""
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "note.py").write_bytes(b"x = 1\n")
    _git(repo, "add", "note.py")
    _git(repo, "commit", "-q", "-m", "first")
    assert code_diff_sha256(repo) is None
    (repo / "note.py").write_bytes(b"x = 1\n" + line + b"\n")
    return _git(repo, "diff", "HEAD", "--no-color")


@pytest.mark.parametrize("line", ["# \u03c1 = 0.5".encode(), "# \u201cquoted\u201d".encode(), b"# \x81", b"y = 2"])
def test_a_record_is_built_whatever_bytes_the_uncommitted_diff_holds(tmp_path: Path, line: bytes) -> None:
    """A Greek rho and a right curly quote hold bytes that cp1252 cannot decode, and a lone 0x81 is no UTF-8 either."""
    diff = _dirty_checkout(tmp_path / "repo", line)
    record = build_provenance({"a": 1}, repo_root=tmp_path / "repo")
    # The hash of the diff's bytes, so it depends neither on the locale nor on PYTHONUTF8.
    assert record["code_diff_sha256"] == hashlib.sha256(diff.strip()).hexdigest()
    assert record["git_dirty"] is True and len(record["git_commit"]) == 40


def test_without_git_the_code_state_is_unknown(tmp_path: Path) -> None:
    assert code_diff_sha256(tmp_path / "absent") == "unknown" and git_commit(tmp_path / "absent") == "unknown"
