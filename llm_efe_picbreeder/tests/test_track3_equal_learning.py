"""Track 3: edits and drift on learned channels, outputs without an input, the gate table, and forgetting read at equal learning."""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import yaml
from test_paper2_track_corrections import phase7, seed_runs  # noqa: F401
from test_track3_learned_channels import C, _dataset, _router

from efe_picbreeder.cppn.genome import InnovationTracker
from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.substrates.track3_shared_bridge import (
    SharedDenseMLPTwin,
    outputs_without_input_path,
    run_shared_bridge_adaptation_sweep,
    run_shared_bridge_forgetting_suite,
)
from llm_efe_picbreeder.substrates.track3_shared_bridge import shared_concept_router as scr

PKG_ROOT = Path(__file__).resolve().parents[1]


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_equal_learning_{name}", PKG_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def runner() -> ModuleType:
    return _script("run_track3_equal_learning")


def _config(name: str) -> dict[str, Any]:
    return yaml.safe_load((PKG_ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def _networks(efe_unlearned: set[int], direct_unlearned: set[int]) -> tuple[Any, ...]:
    efe, direct = _router(efe_unlearned), _router(direct_unlearned)
    lay = LayerizedDAG(efe, num_inputs=C, num_outputs=C, output_mode="sigmoid")
    return efe, direct, lay, lay.clone_model(), SharedDenseMLPTwin([C, 5, C], activation="tanh", output_mode="sigmoid", seed=0)


# --- Edits --------------------------------------------------------------------------------------------------------------


def test_the_xor_edit_takes_learned_channels_only_with_its_key() -> None:
    ds, nets = _dataset(), _networks({0}, {1})

    def suite(**kwargs: Any) -> dict[str, Any]:
        return run_shared_bridge_forgetting_suite(*nets, ds, steps_single=1, steps_seq3=1, lora_rank=2, seed=0, **kwargs)

    stored, new = suite(), suite(xor_on_learned_channels=True)
    assert stored["learned_slots_both_arms"] == [2, 3, 4, 5]
    assert stored["incompat4_slots"] == [0, 1, 2, 3] and stored["unlearned_incompat4_slots"] == [0, 1]
    assert new["incompat4_slots"] == [2, 3, 4, 5] and new["unlearned_incompat4_slots"] == []
    for key, res in stored["results"].items():  # the other edits do not depend on the key
        assert (new["results"][key] == res) == (not key.startswith("incompat"))
    # With fewer than four learned channels the first of the others fill up.
    ed = scr.prepare_shared_bridge_edits(_router({1}), LayerizedDAG(_router({0, 4}), num_inputs=C, num_outputs=C, output_mode="sigmoid"), ds, seed=0, edit_learned_r2_min=0.05, xor_on_learned_channels=True)
    assert ed.learned == [2, 3, 5] and ed.edit4_slots == [2, 3, 5, 0]


def test_the_sweep_contains_the_edits_of_the_suite_and_their_drift_on_learned_channels() -> None:
    ds, nets = _dataset(), _networks({0}, {1})
    edits = {"compat_single": ["adam"], "compat_seq3": ["adam"], "incompat_entangled": ["adam"]}
    sweep = run_shared_bridge_adaptation_sweep(*nets, ds, lrs_adam=[0.005], lrs_sgd=[0.08], step_grid=[1, 2], lora_rank=2, seed=0, xor_on_learned_channels=True, edits=edits)
    suite = run_shared_bridge_forgetting_suite(*nets, ds, steps_single=2, steps_seq3=2, lr_adam=0.005, lora_rank=2, seed=0, xor_on_learned_channels=True)
    assert len(sweep["points"]) == 3 * 2 * 5 and sweep["incompat4_slots"] == [2, 3, 4, 5]
    fields = {
        "compat_single": ("other_channels_forgetting_mse", "other_learned_forgetting_mse"),
        "compat_seq3": ("cumulative_untouched5_mse", "cumulative_untouched_learned_mse"),
        "incompat_entangled": ("other_channels_forgetting_mse", "other_learned_forgetting_mse"),
    }
    for p in sweep["points"]:
        if p["steps"] != 2 or p["model_kind"] == "dense_lora_twin":  # the LoRA twin has a learning rate of its own in the suite
            continue
        res = suite["results"][f"{p['edit']}_adam_{p['model_kind']}"]
        every, learned = fields[p["edit"]]
        assert p["adaptation"] == pytest.approx(1.0 - res["target_adapt_ratio"], abs=1e-5)
        assert p["interference"] == pytest.approx(res[every], rel=1e-4, abs=1e-12)
        assert p["interference_learned"] == (None if res[learned] is None else pytest.approx(res[learned], rel=1e-4, abs=1e-12))
        assert (p["interference_learned"] is None) == (p["edit"] == "incompat_entangled")  # all four learned channels are edited
    default = run_shared_bridge_adaptation_sweep(*nets, ds, lrs_adam=[0.005], lrs_sgd=[], step_grid=[1], lora_rank=2, seed=0)
    assert {p["edit"] for p in default["points"]} == {"compat_single"} and default["incompat4_slots"] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="unknown edits"):
        run_shared_bridge_adaptation_sweep(*nets, ds, lrs_adam=[], lrs_sgd=[], step_grid=[], edits={"other": ["adam"]})


def test_an_output_without_an_input_is_found_and_joined_only_with_its_key() -> None:
    def cut() -> Any:
        g = _router(set())
        next(c for c in g.connections.values() if c.in_id == 2).enabled = False  # hidden unit of channel 2 loses its input
        return g

    order = cut().output_ids()
    assert outputs_without_input_path(cut()) == [order[2]] and outputs_without_input_path(_router(set())) == []
    for join in (False, True):
        g = cut()
        tracker = InnovationTracker()
        for c in g.connections.values():
            tracker.get_conn_innovation(c.in_id, c.out_id)
        scr._ensure_all_outputs_connected(g, tracker, random.Random(0), init_weight_std=1.0, require_input_path=join)
        assert outputs_without_input_path(g) == ([] if join else [order[2]])


# --- Report of the fixed-step run -------------------------------------------------------------------------------------------


def test_sweep_reading_drops_missing_channels_and_has_both_rules(runner: ModuleType) -> None:
    def run(seed: int) -> dict[str, Any]:
        points = [
            {"edit": "compat_seq3", "optimizer": "adam", "model_kind": m, "adaptation": a, "interference": f * a * a, "interference_learned": None if seed == 1 else f * a * a}
            for m, f in (("efe_sparse_dag", 1e-3), ("dense_sgd_twin", 2e-3)) for a in (0.2, 0.9)
        ]
        return {"seed": seed, "adaptation_sweep": {"points": points}}

    out = runner.phase7.track3_matched_adaptation([run(s) for s in (1, 2, 3)], [1, 2, 3], {"levels": [0.5]})
    cond = out["conditions"]["compat_seq3_adam:interference_learned"]
    assert "compat_seq3_adam:interference_learned_val" not in out["conditions"]  # not recorded in these points
    router = {rule: cond[rule]["levels"]["0.5"]["interference_per_seed"]["efe_modular_router"] for rule in ("comparison", "comparison_power")}
    assert all(v[0] != v[0] for v in router.values())  # seed 1 has no value, and none is made up
    assert router["comparison_power"][1] == pytest.approx(1e-3 * 0.25)  # exact for a square law
    assert router["comparison"][1] > 1.3e-3 * 0.25  # the straight line lies above the curve


def test_stored_configurations_keep_the_xor_edit_on_channels_0_to_3() -> None:
    new, base = _config("phase7_shared_bridge_equal_learning"), _config("phase7_shared_bridge_learned_edits")
    assert new["audit"].pop("xor_edit_on_learned_channels") is True and "xor_edit_on_learned_channels" not in base["audit"]
    assert "outputs_reach_inputs" not in base["evolution"]
    assert new["audit"].pop("matched_adaptation")["edits"].keys() == {"compat_single", "compat_seq3", "incompat_entangled"}
    assert base["audit"].pop("matched_adaptation")["enabled"] is False
    assert new.pop("inputs")["stored_run_dir"] == base["experiment"]["output_dir"] != new["experiment"]["output_dir"]
    for d in (new, base):
        for key in ("name", "output_dir"):
            d["experiment"].pop(key)
    assert new == base


# --- Reading at equal learning ------------------------------------------------------------------------------------------------


def _pair(cfg: dict[str, Any], seed: int, factor: dict[str, float], speed: dict[str, float]) -> tuple[dict[str, Any], dict[str, Any]]:
    """A repeated run and its stored one. A network of speed ``v`` learns ``1 - exp(-v lr steps)`` and changes the others by ``factor * share^2``."""
    audit = cfg["audit"]
    kinds = ("efe_sparse_dag", "dense_ufr_plus_x", "dense_sgd_twin", "dense_lora_twin", "direct_neat_sparse")
    lrs = {"adam": audit["matched_adaptation"]["lrs_adam"], "sgd": audit["matched_adaptation"]["lrs_sgd"]}

    def point(m: str, lr: float, steps: int) -> tuple[float, float]:
        share = 1.0 - float(torch.exp(torch.tensor(-speed.get(m, 1.0) * lr * steps, dtype=torch.float64)))
        return share, factor.get(m, 1e-3) * (1.0 + 0.1 * (seed % 3)) * share**2

    points = []
    for edit, opts in audit["matched_adaptation"]["edits"].items():
        for opt in opts:
            for m in kinds:
                for lr in lrs[opt]:
                    for steps in audit["matched_adaptation"]["steps"]:
                        a, k = point(m, lr, steps)
                        points.append({"edit": edit, "optimizer": opt, "model_kind": m, "lr": lr, "steps": steps, "adaptation": a, "interference": k, "interference_learned": k})
    results = {}
    for edit, steps in (("compat_single", audit["forgetting_steps_single"]), ("compat_seq3", audit["forgetting_steps_seq3"]), ("incompat_entangled", 1)):
        for opt in ("adam", "sgd"):
            for m in kinds:
                a, k = point(m, audit[f"forgetting_lr_{opt}"], steps)
                results[f"{edit}_{opt}_{m}"] = {"target_adapt_ratio": 1.0 - a, "other_channels_forgetting_mse": k, "other_learned_forgetting_mse": k, "cumulative_untouched5_mse": k}
    arms = ("efe_modular_router", "direct_multitask_neat")
    parity = {"mean_concept_r2": 0.999, "per_concept_r2": [0.999] * 8, "psnr": 45.0}
    stored = {
        "seed": seed,
        "evolution": {a: {"train_r2_per_concept": [0.5] * 8} for a in arms},
        "real_generalization": {a: {"train_r2_mean": 0.5, "val_r2_per_concept": [0.4] * 8} for a in arms},
        "ports_and_parity": {"sgd_twin_parity": parity, "lora_twin_parity": parity},
        "forgetting": {"learned_slots_both_arms": [3, 4, 5, 7], "single_edit_slot": 3, "seq3_slots": [3, 4, 5], "incompat4_slots": [0, 1, 2, 3], "results": results},
    }
    new = copy.deepcopy(stored)
    new["forgetting"].update(incompat4_slots=[3, 4, 5, 7], unlearned_incompat4_slots=[])
    new["adaptation_sweep"] = {"points": points}
    return new, stored


def _analyze(runner: ModuleType, factor: dict[str, float], speed: dict[str, float], **change: Any) -> tuple[dict[str, Any], str]:
    cfg = _config("phase7_shared_bridge_equal_learning")
    pairs = [_pair(cfg, s, factor, speed) for s in cfg["experiment"]["seeds"]]
    for path, value in change.items():
        pairs[0][0]["ports_and_parity"][path] = value
    res = json.loads(json.dumps(runner.analyze([p[0] for p in pairs], [p[1] for p in pairs], cfg)))
    return res, runner.report(res)


def test_a_slower_network_with_the_same_cost_per_share_shows_no_difference(runner: ModuleType) -> None:
    """The router learns less in the same steps and hence changes less, but not at the same share learned."""
    res, text = _analyze(runner, {}, {"efe_sparse_dag": 0.4, "direct_neat_sparse": 0.4})
    assert res["all_checks_hold"]
    fixed = res["xor_edit_on_learned_channels"]
    assert fixed["efe_modular_router"]["change_other"]["mean"] < 0.5 * fixed["dense_sgd_twin"]["change_other"]["mean"]
    p = res["primary"]
    assert p["condition"] == "compat_seq3_adam:interference_learned" and p["level"] == 0.5 and p["power"]["n"] == 5
    assert p["power"]["router"] == pytest.approx(p["power"]["control"], rel=1e-3)
    assert p["result"] == "no difference shown" and "**no difference shown**" in text
    # The XOR statement: at 240 steps this router learns more than a tenth, so it holds for the fixed steps only.
    xor = fixed["_router_hardly_learns"]
    assert xor["holds"] and xor["holds_for_the_fixed_steps_only"] and xor["seeds_with_new_channels"] == [42, 137, 256, 512, 1024]
    assert "This is a confirmation" in text and "limited to the fixed number of steps" in text


def test_a_network_that_changes_less_at_the_same_share_is_found(runner: ModuleType) -> None:
    res, _ = _analyze(runner, {"efe_sparse_dag": 1e-4}, {"efe_sparse_dag": 2.0})
    assert res["primary"]["result"] == "the router changes less" and res["primary"]["linear"]["router_lower"] == 5
    more, _ = _analyze(runner, {"efe_sparse_dag": 1e-2}, {})
    assert more["primary"]["result"] == "the router changes more"


def test_no_result_is_read_when_a_check_fails(runner: ModuleType) -> None:
    bad = {"mean_concept_r2": 0.9, "per_concept_r2": [0.9] * 8, "psnr": 45.0}
    res, text = _analyze(runner, {}, {}, sgd_twin_parity=bad)
    assert not res["all_checks_hold"] and "primary" not in res and "no result is read" in text
    # A twin that differs in the last digits but passes parity withholds nothing.
    near = {"mean_concept_r2": 0.998, "per_concept_r2": [0.998] * 8, "psnr": 44.0}
    res, text = _analyze(runner, {}, {}, sgd_twin_parity=near)
    assert res["all_checks_hold"] and "sgd 44.00 / 45.00 dB" in text


def test_stored_routers_are_reused_instead_of_evolved(runner: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("no evolution with a stored run")

    monkeypatch.setattr(runner.phase7, "run_shared_router_evolution", refuse)
    monkeypatch.setattr(runner.phase7, "build_seed_bridge_dataset", lambda *a, **kw: _dataset(), raising=True)
    cfg = runner.dry_run_config(_config("phase7_shared_bridge_equal_learning"))
    cfg["audit"]["matched_adaptation"].update(enabled=True, edits={"compat_single": ["adam"]})
    evolution = {a: {"train_r2_per_concept": [0.5] * C} for a in ("efe_modular_router", "direct_multitask_neat")}
    stored = {"seed": 42, "genomes": {"efe_modular_router": _router({0}).to_dict(), "direct_multitask_neat": _router({1}).to_dict()}, "evolution": evolution}
    with pytest.raises(ValueError, match="stored run of seed 42 given for seed 137"):
        runner.phase7.run_single_seed(137, {}, cfg, phase3b_runs_dir=PKG_ROOT, stored_run=stored)
    run = runner.phase7.run_single_seed(42, {}, cfg, phase3b_runs_dir=PKG_ROOT, stored_run=stored)
    assert run["genomes"] == stored["genomes"] and run["evolution"] is evolution
    assert run["forgetting"]["incompat4_slots"] == [2, 3, 4, 5]


# --- Gate table of the fixed-step report ----------------------------------------------------------------------------------------


def test_the_gate_table_gives_the_evidence_behind_every_gate(phase7: ModuleType, seed_runs: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    runs = json.loads(json.dumps(seed_runs))
    for i, run in enumerate(runs):
        run["evolution"]["efe_modular_router"]["train_r2_per_concept"] = [0.5] * 5 + [0.0]
        for twin in ("sgd", "lora"):  # on the third seed channel 5, never learned, costs the LoRA twin its parity
            r2 = [0.999] * 5 + [0.9 if (i, twin) == (2, "lora") else 0.999]
            run["ports_and_parity"][f"{twin}_twin_parity"].update(per_concept_r2=r2, mean_concept_r2=sum(r2) / 6, psnr=45.0)
        run["ports_and_parity"].pop("port_parity", None)
    agg = phase7.aggregate_5seed_results(runs)
    gates, verdict = dict(agg["gates"]), agg["verdict"]
    agg["stage2_controls"] = phase7.build_stage2_track3(runs, {})
    assert (agg["gates"], agg["verdict"]) == (gates, verdict)
    ports = agg["stage2_controls"]["port_parity"]
    assert [p["port_ok"] for p in ports] == [True, True, False] and [p["learned_channels"]["port_ok"] for p in ports] == [True] * 3

    monkeypatch.setattr(phase7, "REPO_ROOT", tmp_path)
    path = tmp_path / "report.md"
    phase7.write_markdown_report(path, agg, runs, total_wall_time_s=1.0, extraction_wall_time_s=0.0,
                                 leak_report={"passed": True, "leak_count": 0, "scanned_files": 0}, out_dir=tmp_path)
    text = path.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| `compat_adam_beats_dense_lora_twin` |"))
    st = agg["paired_stats"]["compat_adam_other7_efe_sparse_vs_dense_lora_twin"]
    left = agg["forgetting_summary"]["compat_single_adam_dense_lora_twin"]["target_adapt_ratio"]["mean"]
    assert f"`{st['a_wins']}/3` | `{st['p_two_sided']:.4f}`" in row and "/2` |" in row and f"/ `{left:.3f}` |" in row
    assert "strictly attributable" not in text and "match behavioral parity" not in text
    assert "not at equal learning" in text and "Second reading: the same comparisons on the seeds that pass over the learned channels" in text


def test_paths_outside_the_checkout_are_shortened(phase7: ModuleType, tmp_path: Path) -> None:  # noqa: F811
    assert phase7.to_repo_rel_posix(PKG_ROOT / "configs" / "a.yaml") == "llm_efe_picbreeder/configs/a.yaml"
    out = phase7.to_repo_rel_posix(tmp_path / "runs" / "seed1.json")
    assert out == f"{tmp_path.name}/runs/seed1.json"
