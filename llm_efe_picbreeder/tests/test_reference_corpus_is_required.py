"""The reference passages come from WikiText-2 or the script stops; it never goes on with made-up sentences."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script(stem: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"corpus_{stem}", SCRIPTS / f"{stem}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "stem,name,sizes",
    [
        ("run_phase0_sanity", "_load_reference_corpus", {"n_ref": 3, "n_val": 1}),
        ("run_phase3b_deepity_cure", "load_reference_corpus", {"n_ref": 3, "n_val": 1}),
        ("run_phase6_track2b_dsl", "load_reference_corpus", {"n_ref": 4}),
    ],
)
def test_too_few_passages_stop_the_script(stem: str, name: str, sizes: dict[str, int], monkeypatch: pytest.MonkeyPatch) -> None:
    load = getattr(_script(stem), name)
    rows = [{"text": f"Passage number {w} is long enough to be kept as a reference text, since it has more than ninety letters in all."}
            for w in ("one", "two", "three", "four")]

    def corpus(n: int) -> Any:
        return lambda *args, **kwargs: rows[:n]

    monkeypatch.setattr("datasets.load_dataset", corpus(4))
    out = load(seed=1, **sizes)
    assert sum(len(part) for part in out[:-1]) == 4 and "wikitext" in out[-1]
    monkeypatch.setattr("datasets.load_dataset", corpus(3))
    with pytest.raises(RuntimeError, match="gives 3 passages, but 4 are needed"):
        load(seed=1, **sizes)
