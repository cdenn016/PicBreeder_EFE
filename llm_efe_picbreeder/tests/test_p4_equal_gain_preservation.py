"""Experiment E3 (``docs/reading-rules_2026-12-29_e3.md``): edits trained with a preservation loss.

Tiny random-init models and synthetic curves only; no pretrained model is loaded and no outcome is computed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from test_p4_equal_gain import _load_script, _tiny_cfg, _trim, run
from test_stage2_p4_controls import _tiny_runner, _tiny_sae

from llm_efe_picbreeder.grafting.benchmark_suites import build_suite_a_dataset
from llm_efe_picbreeder.plasticity import p4_runner_core as core

PKG_ROOT = Path(__file__).resolve().parents[1]
pres = _load_script("analyze_p4_equal_gain_preservation")
ARMS_E3 = ["free_r4_pres", "span64_attr_pres"]


@pytest.fixture(scope="module")
def suite_a() -> Any:
    ds = build_suite_a_dataset(seed=42, n_whitening_ref=16, use_wikitext=False)
    ds.off_dormancy_train = ds.off_dormancy_train[:6]
    ds.off_test_wikitext = ds.off_test_wikitext[:4]
    ds.integrity_probe_32 = ds.integrity_probe_32[:4]
    return ds


def _cfg(weight: float) -> dict[str, Any]:
    cfg = _tiny_cfg()
    cfg["equal_gain"]["preservation_weight"] = weight
    return cfg


@pytest.fixture(scope="module")
def bench(suite_a: Any) -> Any:
    return run.Bench(_cfg(30.0), _tiny_runner(d_model=8, num_layers=4, hook_layer=1), _tiny_sae(8, 256, seed=19), suite_a)


def _graft_with_edit(bench: Any, arm: str, train: dict[str, Any], scale: float) -> Any:
    router = bench.new_router()
    router.register_task(core._gather_pred_h(train, 1), bench.bg)
    spec = run.ARMS[arm]
    graft = bench.new_graft(spec, "c1", router)
    mod = bench.add_module(spec, graft, bench.write_basis(spec, "c1", train), 77)
    gen = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if name != "V":
                p.copy_(scale * torch.randn(p.shape, generator=gen))
    return graft


def test_preservation_loss_is_the_kl_of_the_held_edit_on_off_topic_text(bench: Any, suite_a: Any) -> None:
    task = _trim(run.build_streams(suite_a, 42, 42)).c1.tasks[0]
    train = bench.prompt_pack(task.train, "c1", base_tail=False, tag="t")
    h = bench.holdout
    n = h["cache"].batch_size
    idx = torch.arange(n)
    assert n == 6 and h["log_p"].shape[:2] == h["pos"].shape and torch.allclose(h["log_p"].exp().sum(-1), torch.ones_like(h["mask"]))
    zero = _graft_with_edit(bench, "free_r4_pres", train, 0.0)
    assert float(bench.preservation_loss(zero, 0, idx)) == pytest.approx(0.0, abs=1e-6)
    graft = _graft_with_edit(bench, "free_r4_pres", train, 1.0)
    got = bench.preservation_loss(graft, 0, idx)
    assert got.requires_grad and float(got) > 1e-4
    with run.held_open(graft, 0) as held, torch.no_grad():  # the path that the measurements take, gate 1
        cache = h["cache"]
        edited = cache.hidden_at_hook + held.forward_delta(cache.hidden_at_hook, cache.content_mask).to(cache.hidden_at_hook.dtype)
        lg = bench.runner.forward_tail(edited, cache, position_indices=h["pos"]).logits.float()
    kl = (h["log_p"].exp() * (h["log_p"] - torch.log_softmax(lg, dim=-1))).sum(-1)
    assert float(got) == pytest.approx(float((kl * h["mask"]).sum() / h["mask"].sum()), rel=1e-4)


def test_the_preservation_arms_train_on_the_same_batches_and_change_off_topic_text_less(bench: Any, suite_a: Any, tmp_path: Path) -> None:
    streams = {137: _trim(run.build_streams(suite_a, 137, 42))}
    arms = ["free_r4", "free_r4_pres", "span64_attr", "span64_attr_pres"]
    units = [u for u in run.plan_units(arms, [137], 42, ["c1"]) if u.step == 1]
    run.run_campaign(bench, streams, units, tmp_path)
    rows = {u.arm: json.loads((tmp_path / f"{u.stem}.json").read_text(encoding="utf-8")) for u in units}
    train = bench.prompt_pack(streams[137].c1.tasks[0].train, "c1", base_tail=False, tag="t")
    for new in ARMS_E3:
        old = pres.STORED_OF[new]
        a, b = rows[new], rows[old]
        assert a["read_init_sha256"] == b["read_init_sha256"] and a["losses"][0] == b["losses"][0]
        assert "preservation_losses" not in b and len(a["preservation_losses"]) == len(a["losses"])
        assert a["preservation_losses"][0] == pytest.approx(0.0, abs=1e-6)  # the write is zero before the first step
        held: dict[str, float] = {}
        for arm in (new, old):
            u = run.Unit("train", "c1", 1, 137, arm)
            router = bench.new_router()
            router.register_task(core._gather_pred_h(train, 1), bench.bg)
            graft = bench.new_graft(run.ARMS[arm], "c1", router)
            run._restore_module(bench, u, graft, tmp_path)
            held[arm] = float(bench.preservation_loss(graft, 0, torch.arange(6)))
        assert held[new] < held[old]
    assert rows["free_r4_pres"]["read_init_sha256"] == rows["span64_attr_pres"]["read_init_sha256"]
    summary = pres.preservation_summary([rows["free_r4_pres"]])
    assert summary["units"] == 1 and summary["median_first"] == pytest.approx(0.0, abs=1e-6)


def test_the_added_arms_leave_the_stored_units_as_they_were() -> None:
    assert len([u for u in run.plan_units(ARMS_E3, [42, 137], 42) if u.kind == "train"]) == 88
    # fingerprints of two stored units, read from the result folders before the field ``preservation`` was added
    for name, arm, want in (
        ("p4_equal_gain", "free_r4", "1e598a0f025669799c44d1c17cd26715b380605c2f1a5636ed398dc7e3e65f5e"),
        ("p4_equal_gain_attribution", "span64_attr", "01985868b21afe2643a0813788b35a345209fe9bc2729a3893b953636dd3ad5c"),
    ):
        cfg = run.load_config(PKG_ROOT / "configs" / f"{name}_gemma3_1b.yaml")
        assert run.unit_header(cfg, run.Unit("train", "c1", 1, 42, arm))["fingerprint"] == want


@pytest.mark.parametrize("model", ["gemma3_1b", "gemma2_2b"])
def test_configs_differ_from_the_stored_runs_in_the_arms_and_the_weight_only(model: str) -> None:
    new = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_preservation_{model}.yaml")
    old = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_{model}.yaml")
    attributed = run.load_config(PKG_ROOT / "configs" / f"p4_equal_gain_attribution_{model}.yaml")
    pres.check_same_settings(new, old)
    pres.check_same_settings(new, attributed)
    run.check_config(new)
    assert new["experiment"]["arms"] == ARMS_E3 and new["equal_gain"]["preservation_weight"] == 1.0
    assert pres.model_of(new) == model == pres.model_of(old) == pres.model_of(attributed)
    assert len({c["experiment"]["output_root"] for c in (new, old, attributed)}) == 3
    without = {**new, "equal_gain": {k: v for k, v in new["equal_gain"].items() if k != "preservation_weight"}}
    with pytest.raises(SystemExit):
        run.check_config(without)
    with pytest.raises(SystemExit):
        pres.check_same_settings({**new, "routing": {**new["routing"], "lambda_bg": 0.0}}, old)


def _fake_runs(root: Path, *, ratio: float) -> dict[str, list[Path]]:
    """Unit files of all five sources with known curves ``K = c l^2``; ``c`` is ``ratio`` times larger unconfined."""
    paths: dict[str, list[Path]] = {"new": [], "free": [], "span": []}
    names = {"new": "p4_equal_gain_preservation", "free": "p4_equal_gain", "span": "p4_equal_gain_attribution"}
    for model in pres.MODELS:
        for key, name in names.items():
            cfg = run.load_config(PKG_ROOT / "configs" / f"{name}_{model}.yaml")
            cfg["experiment"]["output_root"] = str(root / key / model)
            path = root / f"{name}_{model}.yaml"
            root.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            paths[key].append(path)
            arms = {"new": ARMS_E3, "free": ["free_r4"], "span": ["span64_attr"]}[key]
            targets = [(root / key / model, run.plan_units(arms, [42, 137], 42))]
            if key != "new":
                targets.append((root / "check" / model, run.plan_units(arms, [42], 42, ["c1"])))
            for out, units in targets:
                for u in units:
                    head = run.unit_header(cfg, u)
                    if u.kind == "routed":
                        summ = {"final_forget_kl_t0_t5": 0.1, "t6_wiki_kl": 0.01, "t0_final_top1": 0.1, "t0_top1": 0.1}
                        core.atomic_write_json(out / f"{u.stem}.json", {**head, "routed": {"summary": summ}})
                        continue
                    span = u.arm.startswith("span")
                    c = (0.5 if u.arm.endswith("_pres") else 1.0) * (1.0 if span else ratio)
                    snaps = [
                        {"step": s, "lift_matching": x, "lift_test": x, "kl_t0": c * x * x, "relative_edit_norm": 0.1}
                        for s, x in zip(run.snapshot_steps(cfg, u.suite), (0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 0.9, 0.8))
                    ]
                    row = {**head, "read_init_sha256": "x", "losses": [2.0, 1.0, 0.5], "snapshots": snaps}
                    if u.arm.endswith("_pres"):
                        row["preservation_losses"] = [0.0, 0.2, 0.1]
                    core.atomic_write_json(out / f"{u.stem}.json", row)
    return paths


def _analyze(paths: dict[str, list[Path]], root: Path, out: Path) -> dict[str, Any]:
    pres.main(
        ["--configs", *map(str, paths["new"]), "--free-configs", *map(str, paths["free"]), "--span-configs", *map(str, paths["span"])]
        + ["--check-root", str(root / "check"), "--out", str(out)]
    )
    return json.loads((out / "analysis.json").read_text(encoding="utf-8"))


def test_analysis_runs_from_the_unit_files_and_prints_the_checks_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = _fake_runs(tmp_path / "u", ratio=4.0)
    res = _analyze(paths, tmp_path / "u", tmp_path / "a")
    text = capsys.readouterr().out
    assert text.index("Check 1") < text.index("Check 2") < text.index("Check 3") < text.index("Check 4") < text.index("Check 5") < text.index("PRIMARY")
    assert res["failed_checks"] == [] and res["primary"]["verdict"] == "supported" and res["primary"]["ratio"] == pytest.approx(4.0)
    assert res["second_reading"]["free_r4/free_r4_pres"]["equal_gain"]["ratio"] == pytest.approx(2.0)
    assert res["second_reading"]["span64_attr/free_r4_pres"]["equal_gain"]["ratio"] == pytest.approx(0.5)
    assert res["preservation_loss"]["gemma2_2b free_r4_pres"]["units"] == 44 and len(res["routed"]) == 8
    assert (tmp_path / "a" / "P4_PRESERVATION_REPORT.md").stat().st_size > 0
    with pytest.raises(SystemExit, match="already holds an analysis"):
        _analyze(paths, tmp_path / "u", tmp_path / "a")
    unit = tmp_path / "u" / "check" / "gemma3_1b" / "units" / "seed_42" / "c1_t01_free_r4.json"
    unit.write_text(unit.read_text(encoding="utf-8").replace('"lift_test": 0.3', '"lift_test": 0.31'), encoding="utf-8")
    res = _analyze(paths, tmp_path / "u", tmp_path / "b")
    verdict = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("PRIMARY"))
    assert "NOT TO BE READ" in verdict and res["failed_checks"] == ["stored units are not reproduced"]


def test_primary_ratio_and_its_cases() -> None:
    steps = [1, 2, 3]

    def curves(factor: float, n_tasks: int = 16) -> dict[str, dict[Any, Any]]:
        out: dict[str, dict[Any, Any]] = {a: {} for a in ARMS_E3}
        for m in pres.MODELS:
            keys = [(m, 42, "c1", s) for s in range(1, 7)] + [(m, 42, "c2", s) for s in range(1, n_tasks + 1)]
            for i, k in enumerate(keys):
                wobble = 1.0 + 0.01 * (i % 3)
                for arm, scale in ((ARMS_E3[0], factor * wobble), (ARMS_E3[1], 1.0)):
                    lift = [0.2, 0.4, 0.8]
                    out[arm][k] = {"step": steps, "lift": lift, "kl": [scale * x * x for x in lift], "test": lift, "norm": lift}
        return out

    assert pres.ratio(curves(1.0), *ARMS_E3, pres.MODELS)["verdict"] == "refuted"
    assert pres.ratio(curves(5.0), *ARMS_E3, pres.MODELS)["verdict"] == "supported"
    few = curves(1.0)
    for arm in few:
        few[arm] = {k: v for k, v in few[arm].items() if k[2] == "c1"}
    out = pres.ratio(few, *ARMS_E3, pres.MODELS)
    assert out["n_clusters"] == 6 and out["verdict"] == "undecided" and out["too_few_groups"]
