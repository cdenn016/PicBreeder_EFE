"""Track 3: edits on learned channels, drift over learned channels, and the unit count of the trained twin."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import yaml

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import TRACK1_ACTIVATION_NAME_TO_ID
from llm_efe_picbreeder.substrates.track3_shared_bridge import (
    SharedDenseMLPTwin,
    Track3SeedDataset,
    build_behavioral_parity_twins,
    make_synthetic_bridge_dataset,
    run_shared_bridge_adaptation_sweep,
    run_shared_bridge_forgetting_suite,
    select_edit_slots,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge import shared_concept_router as scr

PKG_ROOT = Path(__file__).resolve().parents[1]
C = 6


@pytest.fixture(scope="module")
def phase7() -> ModuleType:
    name = "_track3_learned_phase7"
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / "run_phase7_shared_bridge.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _router(unlearned: set[int], *, skip: bool = False) -> Genome:
    """One hidden unit per concept; the output of an unlearned channel is almost constant.

    With ``skip`` input 0 also feeds output 5 directly, which gives the layered port a relay unit.
    """
    identity, relu = TRACK1_ACTIVATION_NAME_TO_ID["identity"], TRACK1_ACTIVATION_NAME_TO_ID["relu"]
    nodes = {i: NodeGene(i, NodeKind.INPUT, identity, 0.0) for i in range(C)}
    conns: list[ConnGene] = []
    for c in range(C):
        nodes[C + c] = NodeGene(C + c, NodeKind.OUTPUT, identity, -3.0)
        nodes[2 * C + c] = NodeGene(2 * C + c, NodeKind.HIDDEN, relu, -0.3)
        conns.append(ConnGene(c, 2 * C + c, 1.3, True, len(conns)))
        conns.append(ConnGene(2 * C + c, C + c, 1e-3 if c in unlearned else 4.0, True, len(conns)))
    if skip:
        conns.append(ConnGene(0, C + 5, 0.2, True, len(conns)))
    return Genome(genome_id=0, nodes=nodes, connections={c.innovation_id: c for c in conns})


def _dataset() -> Track3SeedDataset:
    return make_synthetic_bridge_dataset(n_train=96, n_val=32, num_concepts=C, d_epi=6, seed=3)  # concepts 0-2 burst-refined


def _suite(ds: Track3SeedDataset, **kwargs: Any) -> dict[str, Any]:
    efe, direct = _router({0, 4}), _router({1})
    lay = LayerizedDAG(efe, num_inputs=C, num_outputs=C, output_mode="sigmoid")
    lora = SharedDenseMLPTwin([C, 5, C], activation="tanh", output_mode="sigmoid", seed=0)
    return run_shared_bridge_forgetting_suite(
        efe, direct, lay, lay.clone_model(), lora, ds, steps_single=2, steps_seq3=2, lora_rank=2, seed=0, **kwargs
    )


def test_edits_are_made_on_channels_both_routers_have_learned() -> None:
    ds = _dataset()
    fixed = _suite(ds)
    assert fixed["learned_slots_both_arms"] == [2, 3, 5]
    assert fixed["seq3_slots"] == [2, 3, 5] and fixed["single_edit_slot"] == 2  # the burst-refined one first
    assert fixed["unlearned_edit_slots"] == []

    registered = _suite(ds, edit_learned_r2_min=None)
    assert registered["seq3_slots"] == [0, 1, 2]
    assert registered["unlearned_edit_slots"] == [0, 1]
    assert registered["learned_slots_both_arms"] == [2, 3, 5]  # reported in either case


def test_unlearned_slots_fill_up_only_when_too_few_are_learned() -> None:
    ds = _dataset()
    assert select_edit_slots(ds, [5]) == [5, 0, 1]
    assert select_edit_slots(ds, []) == [0, 1, 2]
    assert select_edit_slots(ds, None) == [0, 1, 2]


def test_sweep_edits_the_same_concept_as_the_suite() -> None:
    ds = _dataset()
    efe, direct = _router({0, 4}), _router({1})
    lay = LayerizedDAG(efe, num_inputs=C, num_outputs=C, output_mode="sigmoid")
    lora = SharedDenseMLPTwin([C, 5, C], activation="tanh", output_mode="sigmoid", seed=0)
    for kwargs in ({}, {"edit_learned_r2_min": None}):
        out = run_shared_bridge_adaptation_sweep(
            efe, direct, lay, lay.clone_model(), lora, ds, lrs_adam=[0.01], lrs_sgd=[], step_grid=[1], lora_rank=2, **kwargs
        )
        assert out["single_edit_slot"] == _suite(ds, **kwargs)["single_edit_slot"]


def test_learned_drift_is_the_mean_over_the_learned_channels() -> None:
    ds = _dataset()
    model = SharedDenseMLPTwin([C, 5, C], activation="tanh", output_mode="sigmoid", seed=0)
    with torch.no_grad():
        before = model(ds.x_train)
    res = scr._run_compat_single_edit(
        model, list(model.parameters()), ds.x_train, ds.x_val, 2, torch.ones(96), torch.full((96,), 0.9),
        model_kind="dense_lora_twin", optimizer_kind="adam", steps=3, lr=0.05, learned_slots=[2, 3, 5],
    ).to_dict()
    with torch.no_grad():
        per_channel = (model(ds.x_train) - before).pow(2).mean(dim=0)
    assert res["other_learned_forgetting_mse"] == pytest.approx(float(per_channel[[3, 5]].mean()), rel=1e-5)
    assert res["other_channels_forgetting_mse"] == pytest.approx(float(per_channel[[0, 1, 3, 4, 5]].mean()), rel=1e-5)


def test_learned_drift_is_undefined_without_another_learned_channel() -> None:
    ds = _dataset()
    model = SharedDenseMLPTwin([C, 5, C], activation="tanh", output_mode="sigmoid", seed=0)
    res = scr._run_compat_seq3_edit(
        model, list(model.parameters()), ds.x_train, ds.x_val, [2, 3], [torch.ones(96)] * 2, [torch.full((96,), 0.9)] * 2,
        model_kind="dense_lora_twin", optimizer_kind="sgd", steps_per_edit=1, lr=0.05, learned_slots=[2],
    )
    assert res.cumulative_untouched_learned_mse is None  # channel 2 is edited, no other one is learned
    assert res.other_learned_forgetting_mse is not None  # drift of channel 2 during the edit of channel 3


def test_every_unit_of_the_trained_twin_counts() -> None:
    ds = _dataset()
    genome = _router(set(), skip=True)

    def masks(**kwargs: Any) -> dict[str, torch.Tensor]:
        tw = build_behavioral_parity_twins(genome, ds, twin_steps=2, twin_polish_steps=0, max_restarts=1, lora_min_hidden_width=4, **kwargs)
        return {k: torch.cat(tw[k].hidden_is_novel_masks) for k in ("layerized_evolved", "dense_ufr_plus_x", "dense_sgd_twin")}

    fixed, registered = masks(), masks(count_all_twin_units=False)
    assert not bool(fixed["layerized_evolved"].all())  # the port has a relay unit
    assert bool(fixed["dense_sgd_twin"].all())
    assert torch.equal(fixed["dense_ufr_plus_x"], fixed["layerized_evolved"])  # the port and its copy keep their mask
    assert torch.equal(registered["dense_sgd_twin"], registered["layerized_evolved"])


def test_learned_channels_are_counted_for_old_and_new_runs(phase7: ModuleType) -> None:
    def run(efe: list[float], forgetting: dict[str, Any]) -> dict[str, Any]:
        return {
            "evolution": {
                "efe_modular_router": {"train_r2_per_concept": efe},
                "direct_multitask_neat": {"train_r2_per_concept": [0.5, 0.6, 0.7]},
            },
            "forgetting": forgetting,
        }

    out = phase7.summarize_learned_channels([run([0.4, -0.01, 0.0], {}), run([0.4, 0.15, 0.3], {"learned_r2_min": 0.2})])
    assert out["efe_modular_router"] == {"learned_per_seed": [1, 2], "learned_total": 3, "channels_total": 6}
    assert out["direct_multitask_neat"]["learned_total"] == 6


def test_configurations_select_the_edit_protocol() -> None:
    def load(name: str) -> dict[str, Any]:
        return yaml.safe_load((PKG_ROOT / "configs" / name).read_text(encoding="utf-8"))

    new, base = load("phase7_shared_bridge_learned_edits.yaml"), load("phase7_shared_bridge.yaml")
    assert new["audit"].pop("edit_learned_r2_min") == scr.LEARNED_R2_MIN
    assert new["audit"].pop("count_all_twin_units") is True
    assert new["audit"].pop("count_output_nodes_as_hidden") is False
    assert new["experiment"].pop("output_dir") != base["experiment"].pop("output_dir")
    for d in (new, base):
        for k in ("name", "num_threads"):
            d["experiment"].pop(k)
    assert new == base  # none of the three keys is in the registered configuration, and nothing else differs
