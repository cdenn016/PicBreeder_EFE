"""Run provenance: one definition of "this cached result was produced by this code and config".

Every experiment script that reuses results from disk should build a provenance record for the
run it is about to perform, store it beside the result, and reuse a cached result only when the
stored record matches. A record is a SHA-256 over the canonical JSON of the resolved configuration,
the upstream artifacts the run consumes, and (by default) the git commit together with a hash of any
uncommitted change to tracked code. The output trees are left out of that hash because runs rewrite
the tracked results inside them.

Typical use::

    prov = build_provenance({"cfg": cfg, "generations": generations}, repo_root=REPO_ROOT)
    reusable, reason = run_is_reusable(run_dir, prov)
    if not reusable:
        ...  # run
        write_provenance(run_dir, prov)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

PROVENANCE_SCHEMA = 1
PROVENANCE_FILENAME = "provenance.json"

STATUS_CURRENT = "current"
STATUS_STALE = "stale"
STATUS_LEGACY = "legacy"
STATUS_MISSING = "missing"


def _to_jsonable(obj: Any) -> Any:
    """Reduce ``obj`` to JSON types with a deterministic layout.

    Dataclasses become dicts, paths become POSIX strings, sets become sorted lists, tensors and
    numpy values go through ``tolist``/``item``. Dict keys are stringified so that sorting is total.
    """
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return "NaN"
        if math.isinf(obj):
            return "Infinity" if obj > 0 else "-Infinity"
        return obj
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_to_jsonable(v) for v in obj), key=lambda v: json.dumps(v, sort_keys=True))
    if isinstance(obj, Path):
        return obj.as_posix()
    if hasattr(obj, "__dict__") and type(obj).__name__ == "Namespace":
        return {str(k): _to_jsonable(v) for k, v in vars(obj).items()}
    if hasattr(obj, "tolist"):
        return _to_jsonable(obj.tolist())
    if hasattr(obj, "item"):
        return _to_jsonable(obj.item())
    return str(obj)


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text for ``obj`` (sorted keys, no whitespace)."""
    return json.dumps(_to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_hash(obj: Any) -> str:
    """SHA-256 hex digest of :func:`canonical_json` of ``obj``."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def json_sha256(obj: Any, *, compact: bool = False, default: Any = None) -> str:
    """SHA-256 of ``json.dumps(obj, sort_keys=True, ...)`` exactly as the per-script fingerprints compute it.

    ``compact=True`` uses separators ``(",", ":")``; ``default`` is passed through (the LLM scripts
    use ``default=str``). Unlike :func:`config_hash` this applies no canonicalization of its own, so
    fingerprints stored by earlier runs keep their value when a script delegates to it.
    """
    text = json.dumps(obj, sort_keys=True, separators=(",", ":") if compact else None, default=default)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path, *, chunk_bytes: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file's bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo_root: str | Path, *args: str) -> bytes | None:
    """Output of a git command without surrounding whitespace, or ``None`` if it failed.

    Bytes and not text, because a diff holds the bytes of the changed files: decoding them with the
    codec of the locale fails under cp1252 (a Greek rho, a curly quote) or gives a text that depends
    on the locale. Line ends are normalized to LF, as they were in the hashes stored so far.
    """
    try:
        r = subprocess.run(["git", *args], cwd=str(repo_root), capture_output=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout.replace(b"\r\n", b"\n").replace(b"\r", b"\n").strip()


def git_commit(repo_root: str | Path) -> str:
    """Full commit hash of ``HEAD``, or ``"unknown"`` outside a git checkout."""
    out = _git(repo_root, "rev-parse", "HEAD")
    return out.decode("ascii", errors="replace") if out and len(out) >= 7 else "unknown"


def git_is_dirty(repo_root: str | Path) -> bool | None:
    """Whether tracked files differ from ``HEAD``; ``None`` if git is unavailable."""
    out = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
    return None if out is None else bool(out)


# Tracked trees the runs rewrite; an uncommitted change there is a result, not a code change.
CODE_DIFF_EXCLUDED_TREES: tuple[str, ...] = ("outputs", "llm_efe_picbreeder/outputs")


def code_diff_sha256(repo_root: str | Path) -> str | None:
    """SHA-256 of ``git diff HEAD`` over tracked code (output trees excluded); ``None`` when clean.

    Returns ``"unknown"`` if git is unavailable.
    """
    excludes = [f":(exclude){t}" for t in CODE_DIFF_EXCLUDED_TREES]
    out = _git(repo_root, "diff", "HEAD", "--no-color", "--", ".", *excludes)
    if out is None:
        return "unknown"
    return hashlib.sha256(out).hexdigest() if out else None


def build_provenance(
    config: Any,
    *,
    repo_root: str | Path | None = None,
    upstream: dict[str, Any] | None = None,
    include_commit: bool = True,
    commit: str | None = None,
) -> dict[str, Any]:
    """Build the provenance record for a run.

    Args:
        config: Everything that determines the result: resolved config objects, CLI overrides,
            seeds, budgets. Dataclasses, ``argparse.Namespace`` and nested containers are accepted.
        repo_root: Checkout used to read the git commit. Required unless ``commit`` is given or
            ``include_commit`` is False.
        upstream: Identities of artifacts the run consumes (for example ``{"suite_a_ckpt": sha}``).
            A change upstream makes the record stale.
        include_commit: Hash the git commit and any uncommitted code change. With True, results from
            another commit, or from the same commit with different uncommitted code, are stale, which
            is what a single-commit set of tables requires. A clean checkout hashes exactly as before.
        commit: Override the commit (tests, or a commit recorded elsewhere).
    """
    commit_given = commit is not None
    if commit is None:
        commit = git_commit(repo_root) if repo_root is not None else "unknown"
    code_diff = code_diff_sha256(repo_root) if (repo_root is not None and not commit_given) else None
    cfg_json = _to_jsonable(config)
    up_json = _to_jsonable(upstream or {})
    body = {
        "schema": PROVENANCE_SCHEMA,
        "config": cfg_json,
        "upstream": up_json,
        "git_commit": commit if include_commit else None,
    }
    # Added only when code is dirty, so records from clean checkouts keep their existing hashes.
    if include_commit and code_diff is not None:
        body["code_diff_sha256"] = code_diff
    return {
        "schema": PROVENANCE_SCHEMA,
        "sha256": hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest(),
        "git_commit": commit,
        "commit_in_hash": bool(include_commit),
        "git_dirty": git_is_dirty(repo_root) if repo_root is not None else None,
        "code_diff_sha256": code_diff,
        "config": cfg_json,
        "upstream": up_json,
    }


def _diff_keys(a: Any, b: Any, prefix: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[str] = []
        for k in sorted(set(a) | set(b)):
            out.extend(_diff_keys(a.get(k), b.get(k), f"{prefix}{k}."))
        return out
    return [] if a == b else [prefix.rstrip(".") or "<root>"]


def provenance_status(stored: dict[str, Any] | None, current: dict[str, Any]) -> tuple[str, str]:
    """Compare a stored record with the current one.

    Returns ``(status, reason)`` with status ``"current"``, ``"stale"`` (hash mismatch) or
    ``"legacy"`` (no record). The reason names the differing config keys.
    """
    if not stored or "sha256" not in stored:
        return STATUS_LEGACY, "no provenance record (result predates provenance tracking)"
    if stored.get("sha256") == current.get("sha256"):
        return STATUS_CURRENT, "provenance match"
    diffs = _diff_keys(stored.get("config"), current.get("config"))
    diffs += [f"upstream.{k}" for k in _diff_keys(stored.get("upstream"), current.get("upstream"))]
    if current.get("commit_in_hash") and stored.get("code_diff_sha256") != current.get("code_diff_sha256"):
        diffs.append("uncommitted code changes")
    if current.get("commit_in_hash") and stored.get("git_commit") != current.get("git_commit"):
        diffs.append(f"git_commit({str(stored.get('git_commit'))[:8]}->{str(current.get('git_commit'))[:8]})")
    if stored.get("schema") != current.get("schema"):
        diffs.append("schema")
    return STATUS_STALE, "provenance mismatch in: " + (", ".join(diffs[:12]) if diffs else "unknown fields")


def config_matches_ignoring_code(stored: dict[str, Any] | None, current: dict[str, Any]) -> bool:
    """True when a stored record differs from ``current`` at most in its code identity.

    Configuration, upstream hashes and schema must be equal; the git commit and the
    uncommitted-diff hash may differ. Callers use this only behind an explicit opt-in and must
    record the stored commit, because the result was produced by different code.
    """
    if not stored or "config" not in stored:
        return False
    return (
        not _diff_keys(stored.get("config"), current.get("config"))
        and not _diff_keys(stored.get("upstream"), current.get("upstream"))
        and stored.get("schema") == current.get("schema")
    )


def _sidecar(target: str | Path, filename: str) -> Path:
    p = Path(target)
    return p / filename if p.is_dir() or p.suffix == "" else p.with_name(p.name + ".provenance.json")


def write_provenance(target: str | Path, provenance: dict[str, Any], *, filename: str = PROVENANCE_FILENAME) -> Path:
    """Write the record beside a result.

    For a run directory the record is ``<dir>/provenance.json``; for a result file ``x.pt`` it is
    ``x.pt.provenance.json``.
    """
    path = _sidecar(target, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    return path


def read_provenance(target: str | Path, *, filename: str = PROVENANCE_FILENAME) -> dict[str, Any] | None:
    """Read the record written by :func:`write_provenance`; ``None`` if absent or unreadable."""
    path = _sidecar(target, filename)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def run_is_reusable(
    target: str | Path, current: dict[str, Any], *, filename: str = PROVENANCE_FILENAME
) -> tuple[bool, str]:
    """True only when the record stored beside ``target`` matches ``current``."""
    status, reason = provenance_status(read_provenance(target, filename=filename), current)
    return status == STATUS_CURRENT, reason


def invalidate_provenance(target: str | Path, *, filename: str = PROVENANCE_FILENAME) -> None:
    """Remove the stored record so that a partially rewritten result cannot be reused."""
    path = _sidecar(target, filename)
    if path.exists():
        path.unlink()
