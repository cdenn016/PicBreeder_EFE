"""Reuse of stored results whose configuration matches but whose code commit differs."""

from __future__ import annotations

from efe_picbreeder.provenance import config_matches_ignoring_code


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
