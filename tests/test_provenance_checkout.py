"""Which code a record names: new files, the start of the script, and the checkout the package was loaded from."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import efe_picbreeder
from efe_picbreeder import provenance as pv

ROOT = Path(__file__).resolve().parents[1]


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "core.autocrlf=false", *args],
                   cwd=repo, capture_output=True, check=True)


def _checkout(repo: Path) -> Path:
    """A committed checkout with the package folder, a script, a text and a tracked result."""
    for name, text in (("src/efe_picbreeder/__init__.py", ""), ("scripts/run.py", "import efe_picbreeder\nprint('started')\n"),
                       ("notes.md", "a\n"), ("outputs/summary.json", "{}\n")):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "first")
    return repo


def test_a_new_module_changes_the_code_hash_and_its_content_counts(tmp_path: Path) -> None:
    repo = _checkout(tmp_path / "repo")
    assert pv.code_diff_sha256(repo) is None
    (repo / "src" / "new_module.py").write_text("x = 1\n", encoding="utf-8")
    first = pv.code_diff_sha256(repo)
    (repo / "src" / "new_module.py").write_text("x = 2\n", encoding="utf-8")
    second = pv.code_diff_sha256(repo)
    assert first is not None and second is not None and first != second
    (repo / "src" / "new_module.py").write_bytes(b"x = 2\r\n")
    assert pv.code_diff_sha256(repo) == second


def test_texts_and_rewritten_results_are_no_code_change(tmp_path: Path) -> None:
    repo = _checkout(tmp_path / "repo")
    (repo / "notes.md").write_text("b\n", encoding="utf-8")
    (repo / "outputs" / "summary.json").unlink()
    (repo / "outputs" / "copy.py").write_text("x = 1\n", encoding="utf-8")
    assert pv.code_diff_sha256(repo) is None and pv.git_is_dirty(repo) is False
    (repo / "scripts" / "run.py").write_text("y = 1\n", encoding="utf-8")
    assert pv.code_diff_sha256(repo) is not None and pv.git_is_dirty(repo) is True


def test_a_record_names_the_code_of_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _checkout(tmp_path / "repo")
    monkeypatch.setattr(pv, "_STATE_AT_START", {})
    monkeypatch.setattr(efe_picbreeder, "__file__", str(repo / "src" / "efe_picbreeder" / "__init__.py"))
    monkeypatch.setitem(sys.modules, "llm_efe_picbreeder", None)
    monkeypatch.setitem(sys.modules, "__main__", SimpleNamespace(__file__=str(repo / "scripts" / "run.py")))
    pv.note_started_script()
    started = pv.git_commit(repo)
    (repo / "scripts" / "run.py").write_text("y = 1\n", encoding="utf-8")
    _git(repo, "commit", "-q", "-a", "-m", "second")
    (repo / "scripts" / "run.py").write_text("y = 2\n", encoding="utf-8")
    record = pv.build_provenance({"a": 1}, repo_root=repo)
    assert pv.git_commit(repo) != started and record["git_commit"] == started
    assert record["code_diff_sha256"] is None and record["git_dirty"] is False


def test_the_hash_of_a_clean_checkout_is_the_one_stored_so_far(tmp_path: Path) -> None:
    repo = _checkout(tmp_path / "repo")
    commit = pv.git_commit(repo)
    body = {"schema": 1, "config": {"a": 1}, "upstream": {}, "git_commit": commit}
    expected = pv.config_hash(body)
    record = pv.build_provenance({"a": 1}, commit=commit)
    assert record["sha256"] == expected and record["package_folder"].endswith("src/efe_picbreeder")
    assert Path(record["package_folder"]).is_absolute() is False


def test_a_record_for_another_checkout_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="belongs to the checkout"):
        pv.build_provenance({"a": 1}, repo_root=_checkout(tmp_path / "repo"))
    assert pv.build_provenance({"a": 1}, repo_root=ROOT)["git_commit"] == pv.git_commit(ROOT)


@pytest.mark.parametrize("isolated", [False, True])
def test_a_script_of_another_checkout_stops_at_the_import(tmp_path: Path, isolated: bool) -> None:
    """The script of the second checkout finds this checkout's package on the path, as an installed package is found."""
    repo = _checkout(tmp_path / "repo")
    if isolated:  # -I ignores PYTHONPATH; the script sets the path itself
        (repo / "scripts" / "run.py").write_text(f"import sys\nsys.path.insert(0, {str(ROOT / 'src')!r})\nimport efe_picbreeder\nprint('started')\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    command = [sys.executable, *(["-I"] if isolated else []), str(repo / "scripts" / "run.py")]
    done = subprocess.run(command, env=env, capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 1 and "started" not in done.stdout
    assert "was loaded from" in done.stderr and "PYTHONPATH" in done.stderr
    own = {**os.environ, "PYTHONPATH": str(repo / "src")}
    if not isolated:
        assert subprocess.run(command, env=own, capture_output=True, text=True, cwd=tmp_path).stdout.strip() == "started"


def test_the_second_package_is_checked_before_it_is_imported(tmp_path: Path) -> None:
    """The first package comes from the script's checkout and the second from another one."""
    first, other = _checkout(tmp_path / "first"), tmp_path / "other" / "src"
    (first / "src/efe_picbreeder/provenance.py").write_bytes(Path(pv.__file__).read_bytes())
    (first / "src/efe_picbreeder/__init__.py").write_text("from efe_picbreeder.provenance import note_started_script\nnote_started_script()\n", encoding="utf-8")
    for package in (first / "llm_efe_picbreeder/src/llm_efe_picbreeder", other / "llm_efe_picbreeder"):
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
    script = first / "llm_efe_picbreeder/scripts/run.py"
    script.parent.mkdir()
    script.write_text("import efe_picbreeder\nprint('started')\n", encoding="utf-8")

    def _start(path: Path, second: Path) -> subprocess.CompletedProcess[str]:
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((str(first / "src"), str(second)))}
        return subprocess.run([sys.executable, str(path)], env=env, capture_output=True, text=True, cwd=tmp_path)

    stopped = _start(script, other)
    assert stopped.returncode == 1 and "started" not in stopped.stdout
    assert "llm_efe_picbreeder would be loaded from" in stopped.stderr and "PYTHONPATH" in stopped.stderr
    assert _start(script, first / "llm_efe_picbreeder/src").stdout.strip() == "started"
    assert _start(first / "scripts/run.py", other).stdout.strip() == "started"  # this script does not use the second package


def test_a_script_outside_a_checkout_is_not_checked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pv, "_STATE_AT_START", {})
    for main in (SimpleNamespace(__file__=str(tmp_path / "tool.py")), SimpleNamespace()):
        monkeypatch.setitem(sys.modules, "__main__", main)
        pv.note_started_script()
    assert pv._STATE_AT_START == {}
