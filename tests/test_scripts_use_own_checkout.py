"""Every script must import the packages of the checkout it lies in, not those of the installed checkout."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("efe_picbreeder", "llm_efe_picbreeder")
SRC = {"efe_picbreeder": ROOT / "src", "llm_efe_picbreeder": ROOT / "llm_efe_picbreeder" / "src"}
SCRIPTS = sorted([*ROOT.glob("scripts/*.py"), *ROOT.glob("llm_efe_picbreeder/scripts/*.py")])


def _imported(node: ast.AST) -> set[str]:
    if isinstance(node, ast.ImportFrom) and node.level == 0:
        return {(node.module or "").split(".")[0]} & set(PACKAGES)
    if isinstance(node, ast.Import):
        return {a.name.split(".")[0] for a in node.names} & set(PACKAGES)
    return set()


def _needed(tree: ast.Module) -> set[str]:
    return set().union(*[_imported(n) for n in ast.walk(tree)])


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
