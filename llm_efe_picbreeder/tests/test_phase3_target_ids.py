"""Phase 3 Fixed Single-Concept targets are SAE feature ids, so a reordered concept bank keeps them."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_phase3_sae_eot_ablation.py"


@pytest.fixture(scope="module")
def p3():
    spec = importlib.util.spec_from_file_location("run_phase3_for_targets", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_target_follows_feature_id_after_reorder(p3) -> None:
    cfg = {"fixed_single_concept_target_sae_ids": {42: 731, "137": 3394}}
    bank_a = SimpleNamespace(pos_sae_indices=torch.tensor([5, 731, 3394, 9]))
    bank_b = SimpleNamespace(pos_sae_indices=torch.tensor([3394, 9, 5, 731]))
    for bank in (bank_a, bank_b):
        assert int(bank.pos_sae_indices[p3.fixed_target_bank_index(cfg, bank, 42)]) == 731
        assert int(bank.pos_sae_indices[p3.fixed_target_bank_index(cfg, bank, 137)]) == 3394


def test_missing_feature_raises(p3) -> None:
    cfg = {"fixed_single_concept_target_sae_ids": {42: 12345}}
    with pytest.raises(ValueError, match="12345"):
        p3.fixed_target_bank_index(cfg, SimpleNamespace(pos_sae_indices=torch.tensor([1, 2, 3])), 42)
