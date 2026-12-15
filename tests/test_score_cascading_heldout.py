"""Archive reconstruction and ranking identity for the held-out rescoring script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import random

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import InnovationTracker, create_initial_genome
from efe_picbreeder.engine.branching_archive import NicheEntry

_SPEC = importlib.util.spec_from_file_location(
    "score_cascading_heldout", Path(__file__).resolve().parents[1] / "scripts" / "score_cascading_heldout.py"
)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)  # type: ignore[union-attr]


def _entry(concept: str, gid: int) -> dict:
    cfg = CPPNConfig()
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    g = create_initial_genome(cfg, tracker, random.Random(gid))
    g.genome_id = gid
    return NicheEntry(genome=g, concept_label=concept, eot_margin=0.1, u_eot=0.0, bald_score=0.0, generation=0).to_dict()


def test_archive_from_checkpoint_and_ranking_identity() -> None:
    ckpt = {"archive": {"niches": {"fish": [_entry("fish", 7), _entry("fish", 8)], "crown": [_entry("crown", 3)], "empty": []}}}
    arch = mod.archive_from_checkpoint(ckpt)
    assert sorted(arch.niches) == ["crown", "fish"]
    rows = [{"concept_label": "fish", "genome_id": 7}, {"concept_label": "crown", "genome_id": 99}, {"concept_label": "gone", "genome_id": 1}]
    assert mod.ranking_identity(arch, rows) == {"rows": 3, "top_elite_genome_matches": 1}


def test_injection_arm_has_top8_only() -> None:
    summ = {"stage2_controls": {"flat_matched_injection": {"uniform_eval_top8_by_detail": [{"concept_label": "a", "genome_id": 1}]}}}
    assert list(mod.stored_rankings(summ, "flat_matched_injection")) == ["top8_by_detail"]


def test_burst_run_name_parsing() -> None:
    import importlib.util as iu

    spec = iu.spec_from_file_location("sbh", Path(__file__).resolve().parents[1] / "scripts" / "score_bursts_heldout.py")
    m = iu.module_from_spec(spec)
    spec.loader.exec_module(m)  # type: ignore[union-attr]
    assert m.parse_run_name("apple_scratch_matched_seed137") == ("apple", "scratch", 137)
    assert m.parse_run_name("skull_exapted_seed42") == ("skull_exapted", "burst", 42)
