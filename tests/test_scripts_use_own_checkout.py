"""Every script must import the packages of the checkout it lies in, not those of the installed checkout."""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("efe_picbreeder", "llm_efe_picbreeder")
SRC = {"efe_picbreeder": ROOT / "src", "llm_efe_picbreeder": ROOT / "llm_efe_picbreeder" / "src"}
SCRIPTS = sorted([*ROOT.glob("scripts/*.py"), *ROOT.glob("llm_efe_picbreeder/scripts/*.py")])
SCRIPT_MODULES = {p.stem for p in SCRIPTS}


def _imported(node: ast.AST) -> set[str]:
    if isinstance(node, ast.ImportFrom) and node.level == 0:
        return {(node.module or "").split(".")[0]} & set(PACKAGES)
    if isinstance(node, ast.Import):
        return {a.name.split(".")[0] for a in node.names} & set(PACKAGES)
    return set()


def _needed(tree: ast.Module) -> set[str]:
    return set().union(*[_imported(n) for n in ast.walk(tree)])


@pytest.fixture
def fresh_script_modules() -> Iterator[None]:
    """Run a case with no script in the module cache, as in a new process.

    A header may import a sibling script that puts the source folders on the path when it is executed.
    A sibling cached by an earlier case is not executed again, so the folders would stay off the path.
    """
    cached = {name: sys.modules.pop(name) for name in SCRIPT_MODULES & sys.modules.keys()}
    yield
    for name in SCRIPT_MODULES & sys.modules.keys():
        del sys.modules[name]
    sys.modules.update(cached)


@pytest.mark.usefixtures("fresh_script_modules")
@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_own_src_is_on_the_path_before_the_first_project_import(script: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tree = ast.parse(script.read_text(encoding="utf-8-sig"))
    needed = _needed(tree)
    if not needed:
        pytest.skip("imports no project package")
    head: list[ast.stmt] = []
    for node in tree.body:
        if any(_imported(n) for n in ast.walk(node)) and not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            break
        head.append(node)
    others = [p for p in sys.path if Path(p or ".").resolve() not in {s.resolve() for s in SRC.values()}]
    monkeypatch.setattr(sys, "path", others)
    module = ModuleType("header_of_script")  # dataclasses look their module up in sys.modules
    module.__file__ = str(script)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(ast.Module(body=head, type_ignores=[]), str(script), "exec"), module.__dict__)
    on_path = {Path(p).resolve() for p in sys.path if p}
    assert {SRC[p].resolve() for p in needed} <= on_path
