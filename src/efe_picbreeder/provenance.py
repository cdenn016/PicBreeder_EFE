"""Run provenance: one definition of "this cached result was produced by this code and config".

Every experiment script that reuses results from disk should build a provenance record for the
run it is about to perform, store it beside the result, and reuse a cached result only when the
stored record matches. A record is a SHA-256 over the canonical JSON of the resolved configuration,
the upstream artifacts the run consumes, and (by default) the git commit together with a hash of any
uncommitted code: changes to tracked files and new Python or YAML files. The output trees and Markdown
texts are left out of that hash, because runs rewrite the tracked results and no run reads a text.

The code state of a started script is read once, when the package is imported, so a record written
hours later names the code that ran. A script of one checkout that would run with the package of
another one is stopped (:func:`check_checkout`).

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
import importlib.util
import json
import math
import os
import subprocess
import sys
from collections.abc import Collection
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


# Tracked trees the runs rewrite; an uncommitted change there is a result, not a code change.
CODE_DIFF_EXCLUDED_TREES: tuple[str, ...] = ("outputs", "llm_efe_picbreeder/outputs")
# Texts; no run reads them.
CODE_DIFF_EXCLUDED_FILES: tuple[str, ...] = ("*.md",)
# New files of these kinds count as code before they are added to git.
UNTRACKED_CODE_FILES: tuple[str, ...] = ("*.py", "*.yaml", "*.yml")


def _code_excludes() -> list[str]:
    return [f":(exclude){t}" for t in (*CODE_DIFF_EXCLUDED_TREES, *CODE_DIFF_EXCLUDED_FILES)]


def git_is_dirty(repo_root: str | Path) -> bool | None:
    """Whether tracked files outside the output trees and texts differ from ``HEAD``; ``None`` if git is unavailable."""
    out = _git(repo_root, "status", "--porcelain", "--untracked-files=no", "--", ".", *_code_excludes())
    return None if out is None else bool(out)


def code_diff_sha256(repo_root: str | Path) -> str | None:
    """SHA-256 of the uncommitted code (output trees and texts excluded); ``None`` when clean.

    The hash covers ``git diff HEAD`` and, if there are any, the names and contents of the new
    Python and YAML files that git does not ignore. Without new files it is the hash of the diff
    alone. Returns ``"unknown"`` if git is unavailable.
    """
    diff = _git(repo_root, "diff", "HEAD", "--no-color", "--", ".", *_code_excludes())
    listed = _git(repo_root, "ls-files", "-z", "--others", "--exclude-standard", "--", *UNTRACKED_CODE_FILES, *_code_excludes())
    if diff is None or listed is None:
        return "unknown"
    new_files = sorted(name for name in listed.split(b"\0") if name)
    if not diff and not new_files:
        return None
    h = hashlib.sha256(diff)
    for name in new_files:
        try:
            content = (Path(repo_root) / os.fsdecode(name)).read_bytes().replace(b"\r\n", b"\n")
        except OSError:  # removed after it was listed
            continue
        h.update(b"\0" + name + b"\0" + content)
    return h.hexdigest()


# Folders of the two packages inside a checkout.
_PACKAGE_FOLDERS: dict[str, str] = {
    "efe_picbreeder": "src/efe_picbreeder",
    "llm_efe_picbreeder": "llm_efe_picbreeder/src/llm_efe_picbreeder",
}
# Checkout, "src" and package folder, for example "EFE_Picbreeder/src/efe_picbreeder"; names the checkout without its place on disk.
PACKAGE_FOLDER: str = "/".join(Path(__file__).resolve().parent.parts[-3:])
# ``_read_code_state`` of the checkout of the started script, read when the script started.
_STATE_AT_START: dict[Path, dict[str, Any]] = {}


def checkout_of(path: str | Path) -> Path | None:
    """Nearest parent folder of ``path`` that is a checkout of this repository; ``None`` if there is none."""
    for folder in Path(path).resolve().parents:
        if (folder / _PACKAGE_FOLDERS["efe_picbreeder"] / "__init__.py").is_file():
            return folder
    return None


def check_checkout(repo_root: str | Path, *, before_import: Collection[str] = ()) -> None:
    """Stop unless the packages in this process were loaded from the checkout ``repo_root``.

    A package that is not loaded yet is checked only if ``before_import`` names it; the folder is then
    the one an import would find now.

    An installed package points to one checkout. A script of another checkout that does not put its
    own ``src`` folders on the path would run that package's code, while its record names the commit
    of its own checkout. A folder that is no checkout is not checked.
    """
    root = Path(repo_root).resolve()
    for name, folder in _PACKAGE_FOLDERS.items():
        origin = getattr(sys.modules.get(name), "__file__", None)
        if name in before_import and name not in sys.modules:
            origin = getattr(importlib.util.find_spec(name), "origin", None)
        if origin is None or not (root / folder / "__init__.py").is_file():
            continue
        loaded = Path(origin).resolve().parent
        if not os.path.samefile(loaded, root / folder):
            raise SystemExit(
                f"{name} {'was' if name in sys.modules else 'would be'} loaded from {loaded}, but this script belongs to the checkout {root}. "
                f"Set PYTHONPATH to {root / 'src'}{os.pathsep}{root / 'llm_efe_picbreeder' / 'src'} "
                "(python -I ignores PYTHONPATH), or start the script of the checkout the package is installed from."
            )


def _read_code_state(repo_root: str | Path) -> dict[str, Any]:
    return {"git_commit": git_commit(repo_root), "git_dirty": git_is_dirty(repo_root), "code_diff_sha256": code_diff_sha256(repo_root)}


def code_state(repo_root: str | Path) -> dict[str, Any]:
    """``git_commit``, ``git_dirty`` and ``code_diff_sha256`` of a checkout.

    For the checkout of the started script the values are those of its start: the process keeps the
    modules it imported then, even if the checkout is updated while it runs. Otherwise they are read now.
    """
    at_start = _STATE_AT_START.get(Path(repo_root).resolve())
    return dict(at_start) if at_start is not None else _read_code_state(repo_root)


def note_started_script() -> None:
    """Check the checkout of the started script and keep its code state for the records.

    Called when the package is imported. Nothing happens in an interactive session, for ``-c`` and
    ``-m``, in a worker process, and for a script outside a checkout, such as a test runner. A script
    in the folder of the second package is also checked for that package before it imports it, because
    its record is often built only after the runs.
    """
    started = getattr(sys.modules.get("__main__"), "__file__", None)
    root = checkout_of(started) if started else None
    if root is None:
        return
    second = "llm_efe_picbreeder"
    check_checkout(root, before_import=(second,) if (root / second) in Path(started).resolve().parents else ())
    _STATE_AT_START[root] = _read_code_state(root)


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
            ``include_commit`` is False. The process stops if it is a checkout of this repository and the
            package was loaded from another one. The code state is that of :func:`code_state`.
        upstream: Identities of artifacts the run consumes (for example ``{"suite_a_ckpt": sha}``).
            A change upstream makes the record stale.
        include_commit: Hash the git commit and any uncommitted code change. With True, results from
            another commit, or from the same commit with different uncommitted code, are stale, which
            is what a single-commit set of tables requires. A clean checkout hashes exactly as before.
        commit: Override the commit (tests, or a commit recorded elsewhere).
    """
    state: dict[str, Any] = {"git_commit": "unknown", "git_dirty": None, "code_diff_sha256": None}
    if repo_root is not None:
        check_checkout(repo_root)
        state = code_state(repo_root)
    code_diff = state["code_diff_sha256"] if commit is None else None
    if commit is None:
        commit = state["git_commit"]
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
        "git_dirty": state["git_dirty"],
        "code_diff_sha256": code_diff,
        "package_folder": PACKAGE_FOLDER,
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
