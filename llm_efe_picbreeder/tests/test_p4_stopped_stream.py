"""Experiment 11 (``docs/hypotheses_2026-12-21_protocols.md``): edits stopped on validation data and carried through a stream.

Tiny random-init models and synthetic unit files only; no pretrained model is loaded and no outcome is computed.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import json
import math
import shutil
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from test_p4_equal_gain import _load_script, _tiny_cfg, _tiny_runner, _tiny_sae, _trim, suite_a  # noqa: F401

from llm_efe_picbreeder.grafting.tail_runner import CachedTailRunner
from llm_efe_picbreeder.plasticity import p4_runner_core as core

st = _load_script("run_p4_stopped_stream")
eg = st.eg
torch.set_num_threads(2)
PKG_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [PKG_ROOT / "configs" / f"p4_stopped_stream_{m}.yaml" for m in ("gemma3_1b", "gemma2_2b")]
SPAN, FREE, LORA = "span64", "free_r4", "routed_lora_r4"


def _cfg() -> dict[str, Any]:
    """The tiny settings of the equal-gain tests under this experiment's own blocks."""
    cfg, tiny = eg.load_config(CONFIGS[0]), _tiny_cfg()
    cfg.update({k: tiny[k] for k in ("model", "routing", "suite_c1", "suite_c2")})
    cfg["suite_c1"]["steps_per_task"] = 5
    return cfg


def _bench(cls: Any, suite: Any, dtype: torch.dtype = torch.float32) -> Any:
    runner = _tiny_runner(d_model=8, num_layers=4, hook_layer=1)
    if dtype != torch.float32:
        runner = CachedTailRunner(runner.model, runner.tokenizer, hook_layer=1, hook_site="resid_post", dtype=dtype)
    return cls(_cfg(), runner, _tiny_sae(8, 256, seed=19), suite)


@pytest.fixture(scope="module")
def bench(suite_a: Any) -> Any:  # noqa: F811
    return _bench(st.StreamBench, suite_a)


@pytest.fixture(scope="module")
def streams(suite_a: Any) -> dict[int, Any]:  # noqa: F811
    return {s: _trim(eg.build_streams(suite_a, s, 42)) for s in (42, 137)}


def _units(split: int) -> list[Any]:
    """The plan of a split with all kinds of streams, also at the registered split."""
    return [u for u in st.plan_units(st.ARM_NAMES, [split]) if u.kind == "train"] + [st.Unit(split, a, 0, k) for a in st.ARM_NAMES for k in st.KINDS]


def _read(root: Path, u: Any) -> dict[str, Any]:
    return json.loads((root / f"{u.stem}.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def campaign(bench: Any, streams: dict[int, Any], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("campaign")
    st.run_campaign(bench, streams, _units(42), out)
    return out


# ---------------------------------------------------------------------------
# Plan, settings, choice of the steps
# ---------------------------------------------------------------------------


def test_plan_has_one_unit_per_run_and_per_stream() -> None:
    units = st.plan_units(st.ARM_NAMES, (st.CHECK_SPLIT, *st.SPLITS))
    assert not {42, 137} & set(st.SPLITS)  # these two gave the hypothesis
    assert sum(u.kind == "train" for u in units) == 162 and sum(u.kind != "train" for u in units) == 75
    assert [u.kind for u in units if u.seed == 42 and u.kind != "train"] == ["fixed"] * 3
    assert len({u.stem for u in units}) == len(units)
    first = [u for u in units if u.seed == 42]
    assert units[: len(first)] == first  # one split after the other
    assert [(u.step, u.arm) for u in first[:4]] == [(1, SPAN), (1, FREE), (1, LORA), (2, SPAN)]


@pytest.mark.parametrize("path", CONFIGS)
def test_configs_hold_the_registered_settings(path: Path) -> None:
    cfg = eg.load_config(path)
    assert st.departures(cfg) == []
    assert cfg["experiment"]["splits"] == [42, *st.SPLITS] and cfg["experiment"]["arms"] == list(st.ARM_NAMES)
    assert cfg["suite_c1"]["steps_per_task"] == (35 if "gemma3" in path.name else 24)
    cfg["suite_c1"]["lr_modular"] = 0.02
    cfg["equal_gain"]["span_atoms"] = 16
    cfg["experiment"].update(cpu_bf16=False, use_wikitext=False)
    assert st.departures(cfg) == ["suite_c1.lr_modular", "equal_gain.span_atoms", "experiment.cpu_bf16", "experiment.use_wikitext"]


@pytest.mark.parametrize(
    "path, stored",
    zip(
        CONFIGS,
        (
            "4456b5286a0f7fac88f784f1779bb95619c4a8606b18bb9b8d23f8be5eaeff25",
            "4f1821f31eff7787d988869d8cac9adb5a0724a0d165795100da953216c4d4a6",
        ),
    ),
)
def test_the_guard_of_the_stored_units_is_kept_and_another_one_is_a_setting(path: Path, stored: str) -> None:
    """``stored`` is the fingerprint of the fixed stream of the unconfined edit at split 1024 of the campaign."""
    cfg, unit = eg.load_config(path), st.Unit(seed=1024, arm=FREE, step=0, kind="fixed")
    assert st.unit_header(cfg, unit)["fingerprint"] == stored
    cfg["evaluation"] = {"keep_reproduced_outliers": True}
    assert st.unit_header(cfg, unit)["fingerprint"] != stored


def test_chosen_steps() -> None:
    assert st.chosen_steps([0.1, 0.5, 0.5, 0.4]) == {"fixed": 4, "stopped": 2, "patience": 2}  # the earlier of two equal ones
    # Three steps without a new best end the search for 'patience'; a later and higher value counts for 'stopped' only.
    assert st.chosen_steps([0.1, 0.5, 0.4, 0.4, 0.4, 0.9]) == {"fixed": 6, "stopped": 6, "patience": 2}
    assert st.chosen_steps([0.1, 0.5, 0.4, 0.4, 0.9]) == {"fixed": 5, "stopped": 5, "patience": 5}
    assert st.chosen_steps([-0.2]) == {"fixed": 1, "stopped": 1, "patience": 1}
    with pytest.raises(ValueError):
        st.chosen_steps([0.1, math.nan])


def test_validation_cases_occur_in_no_other_part_of_any_split(suite_a: Any) -> None:  # noqa: F811
    for seed in (42, *st.SPLITS):
        for task in eg.build_streams(suite_a, seed, 42).tasks("c1"):
            assert st.validation_overlap(task) == 0 and len(task.val) == 16
            assert len({it.continuation for it in task.train + task.val + task.test}) == 40  # one continuation per case
    leaky = copy.copy(task)
    leaky.train = list(task.train) + [task.val[0]]
    assert st.validation_overlap(leaky) == 1


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _equal_gain_run(suite: Any, streams: dict[int, Any], out: Path, snapshots: list[int]) -> tuple[Any, list[Any]]:
    """The equal-gain campaign itself on Suite C1 at the registered split, with ``snapshots`` and the last step kept."""
    ref = _bench(eg.Bench, suite)
    ref.cfg["equal_gain"].update(snapshot_steps=snapshots, kl_float32_below=0.01)
    units = [u for u in eg.plan_units(list(st.ARM_NAMES), [42], 42) if u.suite == "c1"]
    eg.run_campaign(ref, streams, units, out)
    return ref, units


def test_training_and_fixed_streams_are_those_of_the_equal_gain_runner(
    suite_a: Any, streams: dict[int, Any], campaign: Path, tmp_path: Path  # noqa: F811
) -> None:
    ref, units = _equal_gain_run(suite_a, streams, tmp_path, [1, 2, 3, 4])
    kept_early = 0
    for u in (u for u in units if u.kind == "train"):
        want, mine = _read(tmp_path, u), _read(campaign, st.Unit(42, u.arm, u.step, "train"))
        assert mine["losses"] == want["losses"] and mine["read_init_sha256"] == want["read_init_sha256"]
        assert mine["lift_val"] == [s["lift_matching"] for s in want["snapshots"]]
        assert mine["steps"] == st.chosen_steps(mine["lift_val"])
        saved = torch.load(campaign / f"{st.Unit(42, u.arm, u.step, 'train').stem}.pt", weights_only=True)
        states = torch.load(tmp_path / f"{u.stem}.pt", weights_only=True)["snapshots"]
        assert set(saved["snapshots"]) == set(mine["steps"].values()) and mine["steps"]["fixed"] == 5
        for step, state in saved["snapshots"].items():  # bitwise the modules of that runner at the same step
            assert state.keys() == states[step].keys() and all(torch.equal(state[n], states[step][n]) for n in state)
            assert mine["lift_test"][str(step)] == want["snapshots"][step - 1]["lift_test"]
        kept_early += mine["steps"]["stopped"] < 5
        # The equal-gain runner restores the module of the largest snapshot: give it the stopped one.
        stop = mine["steps"]["stopped"]
        path = tmp_path / "stopped" / f"{u.stem}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({**saved, "snapshots": {stop: saved["snapshots"][stop]}}, path)
    assert kept_early > 0

    routed = [u for u in units if u.kind == "routed"]
    tasks = streams[42].tasks("c1")
    for kind, folder in (("fixed", tmp_path), ("stopped", tmp_path / "stopped")):
        for u, res in eg._run_routed_units(ref, routed, tasks, folder):
            want, mine = res["routed"], _read(campaign, st.Unit(42, u.arm, 0, kind))["final"]
            assert mine["kl_t0_bf16"] == want["kl_matrix"][6][0] > 0
            assert mine["kl_t1_to_t5"] == want["kl_matrix"][6][1:6]
            assert mine["lift"] == want["lift_matrix"][6][1:] and mine["top1"] == want["acc_matrix"][6][1:]
            assert mine["t0_top1"] == want["acc_matrix"][6][0] and mine["wiki_kl"] == want["summary"]["t6_wiki_kl"]
            assert mine["mean_lift"] == pytest.approx(want["summary"]["final_avg_lift_t1_t6"])
            assert mine["kl_t0_t5"] == pytest.approx(want["summary"]["final_forget_kl_t0_t5"])


def test_measuring_after_every_step_does_not_change_the_training(suite_a: Any, streams: dict[int, Any], campaign: Path, tmp_path: Path) -> None:  # noqa: F811
    """The stored equal-gain runs measured after a few steps only, and check 1 compares with them."""
    _, units = _equal_gain_run(suite_a, streams, tmp_path, [2])
    for u in (u for u in units if u.kind == "train"):
        mine = st.Unit(42, u.arm, u.step, "train")
        assert _read(campaign, mine)["losses"] == _read(tmp_path, u)["losses"]
        last = torch.load(campaign / f"{mine.stem}.pt", weights_only=True)["snapshots"][5]
        want = torch.load(tmp_path / f"{u.stem}.pt", weights_only=True)["snapshots"]
        assert sorted(want) == [2, 5] and all(torch.equal(last[n], want[5][n]) for n in last)


def test_training_measures_validation_after_every_step_and_nothing_on_t0(
    bench: Any, streams: dict[int, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    task = streams[42].tasks("c1")[0]
    packs = {p: bench.prompt_pack(getattr(task, p), "c1", base_tail=p != "train", tag=p) for p in ("train", "val", "test")}
    router = bench.new_router()
    router.register_task(core._gather_pred_h(packs["train"], 1), bench.bg)
    graft = bench.new_graft(eg.ARMS[FREE], "c1", router)
    seen: list[str] = []
    real = core.eval_continuation_split

    def _spy(safe_eval: Any, pack: Any, **kw: Any) -> Any:
        seen.append(next(k for k, p in packs.items() if p is pack))
        return real(safe_eval, pack, **kw)

    monkeypatch.setattr(core, "eval_continuation_split", _spy)
    result, _ = st.train_unit(bench, st.Unit(42, FREE, 1, "train"), graft, packs)
    assert seen == ["val"] * 5 + ["test"] * len(set(result["steps"].values()))
    assert all(p.grad is None for p in bench.runner.model.parameters())


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------


def _stream_graft(bench: Any, streams: dict[int, Any], campaign: Path, arm: str) -> Any:
    router = bench.new_router()
    graft = bench.new_graft(eg.ARMS[arm], "c1", router)
    with eg.attached(graft):
        for i, task in enumerate(streams[42].tasks("c1"), start=1):
            pack = bench.prompt_pack(task.train, "c1", base_tail=False, tag="t")
            router.register_task(core._gather_pred_h(pack, 1), bench.bg)
            st.restore_module(bench, st.Unit(42, arm, i, "train"), graft, campaign, "fixed")
    return graft


def test_a_task_alone_acts_on_its_own_tokens_and_the_routing_is_unchanged(bench: Any, streams: dict[int, Any], campaign: Path) -> None:
    graft = _stream_graft(bench, streams, campaign, FREE)
    router, cache = graft.router, bench.t0_snapshot["cache"]
    full = router.route(cache.hidden_at_hook)
    whole = graft.forward_delta(cache.hidden_at_hook, cache.content_mask)  # (B, S, d)
    parts = []
    for slot in range(6):
        with st.only_task(graft, slot):
            out = graft.router.route(cache.hidden_at_hook)
            parts.append(graft.forward_delta(cache.hidden_at_hook, cache.content_mask))
        mine = full.best_task_idx == slot
        assert torch.equal(out.active_mask, mine) and torch.equal(out.best_task_gate[mine], full.best_task_gate[mine])
        assert not bool(parts[-1][~mine].any())
    assert graft.router is router and torch.equal(sum(parts), whole)


def test_open_tokens_and_contributions(bench: Any, streams: dict[int, Any], campaign: Path) -> None:
    rows = {(a, k): _read(campaign, st.Unit(42, a, 0, k)) for a in st.ARM_NAMES for k in st.KINDS}
    assert len({json.dumps(r["router"], sort_keys=True) for r in rows.values()}) == 1  # the router reads no edit
    t0 = rows[FREE, "fixed"]["router"]["t0"]
    assert set(rows[FREE, "fixed"]["router"]) == {"t0", "t1", "t2", "t3", "t4", "t5", "t6"}
    assert 0 < t0["acting_tokens"] <= t0["open_tokens"] <= t0["content_tokens"] and sum(t0["acting_by_task"]) == t0["acting_tokens"]
    for r in rows.values():
        by_task = r["final"]["kl_t0_by_task"]
        assert [x > 0 for x in by_task] == [n > 0 for n in t0["acting_by_task"]]
    graft = _stream_graft(bench, streams, campaign, LORA)
    pack = bench.t0_snapshot
    slot = int(np.argmax(t0["acting_by_task"]))
    with st.only_task(graft, slot):
        kl = st.t0_change(bench, graft)["kl_t0"]
    assert kl == pytest.approx(rows[LORA, "fixed"]["final"]["kl_t0_by_task"][slot])
    # A token after the last scored position cannot change a scored prediction.
    late = {**pack, "pp": torch.zeros_like(pack["pp"])}
    first = st.open_tokens(graft.router, late)
    assert first["open_tokens"] == t0["open_tokens"] and first["acting_tokens"] <= pack["cache"].batch_size


def test_equal_choices_are_evaluated_once(campaign: Path) -> None:
    for arm in st.ARM_NAMES:
        rows = {k: _read(campaign, st.Unit(42, arm, 0, k)) for k in st.KINDS}
        for i, kind in enumerate(st.KINDS):
            same = next((k for k in st.KINDS[:i] if rows[k]["steps"] == rows[kind]["steps"]), None)
            assert rows[kind]["same_as"] == same and (same is None or rows[kind]["final"] == rows[same]["final"])


@pytest.mark.parametrize("arm", [FREE, LORA])
def test_changes_on_t0_are_read_in_float32_behind_the_router(suite_a: Any, streams: dict[int, Any], campaign: Path, arm: str) -> None:  # noqa: F811
    b = _bench(st.StreamBench, suite_a, torch.bfloat16)
    graft = _stream_graft(b, streams, campaign, arm)
    write = [p for m in graft.modules_list for n, p in m.named_parameters() if n == "W_val" or n.startswith("B.")]
    with torch.no_grad():
        for p in write:
            p.mul_(0.5)
    rows = []
    for _ in range(2):
        rows.append(st.t0_change(b, graft))
        with torch.no_grad():
            for p in write:
                p.mul_(0.5)
    assert all(0 < r["kl_t0"] < 0.01 and r["kl_t0"] != r["kl_t0_bf16"] for r in rows)
    assert rows[0]["kl_t0"] / rows[1]["kl_t0"] == pytest.approx(4.0, rel=0.1)  # quadratic in the edit
    assert all(type(m).__name__ != "_RoutedLoRALinear" for blk in b.runner.tail_layers for m in blk.modules())
    if arm == LORA:
        assert graft._runner == [b.runner]


# ---------------------------------------------------------------------------
# Campaign
# ---------------------------------------------------------------------------


def test_other_splits_share_one_read_matrix_and_resume_gives_the_same_units(
    bench: Any, streams: dict[int, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    units = st.plan_units([SPAN, FREE], [137])
    eg.write_provenance(tmp_path, st.provenance(bench.cfg))
    st.run_campaign(bench, streams, units, tmp_path)
    before = {u: _read(tmp_path, u) for u in units}
    for step in range(1, 7):
        assert len({before[st.Unit(137, a, step, "train")]["read_init_sha256"] for a in (SPAN, FREE)}) == 1
    with pytest.raises(SystemExit, match="--resume"):
        st.check_output(bench.cfg, units, tmp_path, resume=False)
    lost, kept = st.Unit(137, FREE, 4, "train"), st.Unit(137, SPAN, 4, "train")
    stream = st.Unit(137, FREE, 0, "stopped")
    for u in (lost, stream):
        (tmp_path / f"{u.stem}.json").unlink()
    time_kept = (tmp_path / f"{kept.stem}.json").stat().st_mtime_ns
    st.run_campaign(bench, streams, units, tmp_path)
    assert (tmp_path / f"{kept.stem}.json").stat().st_mtime_ns == time_kept
    assert _read(tmp_path, lost)["lift_val"] == before[lost]["lift_val"] and _read(tmp_path, stream)["final"] == before[stream]["final"]
    monkeypatch.setattr(bench, "new_router", lambda: pytest.fail("a finished campaign must not compute anything"))
    st.run_campaign(bench, streams, units, tmp_path)


def test_a_campaign_can_be_resumed_at_a_lora_stream(bench: Any, streams: dict[int, Any], campaign: Path, tmp_path: Path) -> None:
    """All training units are on disk, so that no prompt is cached yet when the LoRA is attached for its stream."""
    out = tmp_path / "copy"
    shutil.copytree(campaign, out)
    lost = st.Unit(42, LORA, 0, "fixed")
    want = _read(campaign, lost)
    (out / f"{lost.stem}.json").unlink()
    st.run_campaign(bench, streams, _units(42), out)
    got = _read(out, lost)
    assert got["final"] == want["final"] and got["steps"] == want["steps"] and got["router"] == want["router"]
    assert got["guard"] == want["guard"]


def test_settings_are_not_mixed_and_foreign_folders_are_refused(tmp_path: Path) -> None:
    cfg = eg.load_config(CONFIGS[0])
    units = st.plan_units(st.ARM_NAMES, st.SPLITS)
    st.check_output(cfg, units, tmp_path / "new", resume=False)
    (tmp_path / "foreign" / "runs").mkdir(parents=True)
    with pytest.raises(SystemExit, match="something else"):
        st.check_output(cfg, units, tmp_path / "foreign", resume=True)
    own = tmp_path / "own"
    eg.write_provenance(own, st.provenance(cfg))
    core.atomic_write_json(own / f"{units[0].stem}.json", st.unit_header(cfg, units[0]))
    (own / f"{units[0].stem}.pt").write_bytes(b"")
    st.check_output(cfg, units, own, resume=True)
    with pytest.raises(SystemExit, match="something else"):
        st.check_output(eg.load_config(CONFIGS[1]), units, own, resume=True)
    changed = copy.deepcopy(cfg)
    changed["suite_c1"]["lr_modular"] = 0.02
    with pytest.raises(SystemExit, match="other settings"):
        st.check_output(changed, units, own, resume=True)
    for block, key, value in (("equal_gain", "span_atoms", 16), ("routing", "beta_soft", 1.0), ("controls", "routed_lr_lora", 0.01)):
        other = copy.deepcopy(cfg)
        other[block][key] = value
        assert st.unit_header(other, units[0])["fingerprint"] != st.unit_header(cfg, units[0])["fingerprint"]


def test_grafts_and_packs_of_a_split_are_released_before_the_next(
    suite_a: Any, streams: dict[int, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    b = _bench(st.StreamBench, suite_a)
    alive: list[weakref.ref[Any]] = []
    left: list[int] = []
    new_graft, prompt_pack, run_split = b.new_graft, b.prompt_pack, st.run_split

    def _graft(*a: Any, **k: Any) -> Any:
        g = new_graft(*a, **k)
        alive.append(weakref.ref(g))
        return g

    def _pack(*a: Any, **k: Any) -> Any:
        p = prompt_pack(*a, **k)
        alive.append(weakref.ref(p["cache"]))
        return p

    def _split(*a: Any, **k: Any) -> None:
        left.append(sum(r() is not None for r in alive))
        run_split(*a, **k)

    monkeypatch.setattr(b, "new_graft", _graft)
    monkeypatch.setattr(b, "prompt_pack", _pack)
    monkeypatch.setattr(st, "run_split", _split)
    gc.disable()  # the runner has to collect by itself
    try:
        st.run_campaign(b, streams, st.plan_units([FREE, LORA], [42, 137]), tmp_path)
        assert len(alive) > 40 and left == [0, 0] and sum(r() is not None for r in alive) == 0
    finally:
        gc.enable()


def test_threads_are_limited_and_the_dry_run_loads_no_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit, match="between 1 and 8"):
        st.main(["--config", str(CONFIGS[0]), "--num-threads", "9", "--dry-run"])
    cfg = eg.load_config(CONFIGS[0])
    cfg["experiment"].update(output_root=str(tmp_path / "out"), equal_gain_run=str(tmp_path / "eg"), use_wikitext=False)
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(eg, "_cached_weights", lambda repo: repo)
    monkeypatch.setattr(st.CachedTailRunner, "from_pretrained", lambda *a, **k: pytest.fail("the dry run must load no model"))
    st.main(["--config", str(path), "--dry-run"])
    text = capsys.readouterr().out
    assert "162 training runs" in text and "75 streams" in text and "no estimate" in text and "0.9095" in text
    for arm in st.ARM_NAMES:
        for name in ("c1_t01", "c1_routed"):
            row = {"wall_time_s": 36.0, "routed": {"summary": {"final_forget_kl_t0": 0.25}}}
            core.atomic_write_json(tmp_path / "eg" / "units" / "seed_42" / f"{name}_{arm}.json", row)
    core.atomic_write_json(tmp_path / "eg" / "units" / "seed_42" / f"c1_t01_{FREE}_slow.json", {"wall_time_s": 1e9})
    st.main(["--config", str(path), "--dry-run"])
    text = capsys.readouterr().out
    assert "about 2.4 h" in text and "stored 0.2500" in text  # 237 units of 36 s
    assert not (tmp_path / "out").exists()


def _campaign_with(kl_over_stored: float, monkeypatch: pytest.MonkeyPatch, out: Path, **options: Any) -> list[int]:
    """The campaign's own loop over splits 42 and 256, with splits that only store a KL; returns the splits that were computed."""
    registered, computed = st.REGISTERED_KL["gemma3_1b"], []

    def _split(_bench: Any, _tasks: Any, units: list[Any], current: set[Any], out_dir: Path, store: Any) -> None:
        todo = [u for u in units if u not in current]
        computed.extend([todo[0].seed] if todo else [])
        for u in todo:
            (out_dir / u.stem).parent.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{u.stem}.pt").write_bytes(b"")
            store(u, {"final": {"kl_t0_bf16": registered[u.arm] * kl_over_stored}})

    monkeypatch.setattr(st, "run_split", _split)
    bench = SimpleNamespace(cfg=eg.load_config(CONFIGS[0]), safe_eval=SimpleNamespace(snapshot_stats=dict))
    streams = {s: SimpleNamespace(tasks=lambda _suite: []) for s in (42, 256)}
    st.run_campaign(bench, streams, st.plan_units(st.ARM_NAMES, (42, 256)), out, registered=registered, **options)
    return computed


def test_the_registered_split_is_compared_before_the_others_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _campaign_with(1.009, monkeypatch, tmp_path / "good") == [42, 256]
    text = capsys.readouterr().out
    assert "check 1, free_r4: pass (stored 0.9095, now 0.9177)" in text
    assert text.index("check 1") < text.index("units/seed_256")
    for _ in range(2):  # also when the finished split is only read again
        with pytest.raises(SystemExit, match="span64, free_r4, routed_lora_r4.*--go-on"):
            _campaign_with(1.02, monkeypatch, tmp_path / "bad")
        assert not (tmp_path / "bad" / "units" / "seed_256").exists()
        assert "check 1, span64: FAIL (stored 0.1864, now 0.1901)" in capsys.readouterr().out
    assert _campaign_with(1.02, monkeypatch, tmp_path / "bad", go_on=True) == [256]


@pytest.mark.parametrize("options, go_on", [([], False), (["--go-on"], True)])
def test_a_campaign_gets_the_registered_values_of_its_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str], go_on: bool) -> None:
    cfg = eg.load_config(CONFIGS[1])
    cfg["experiment"].update(output_root=str(tmp_path / "out"), equal_gain_run=str(tmp_path / "eg"), use_wikitext=False, splits=[42])
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(eg, "_cached_weights", lambda repo: repo)
    monkeypatch.setattr(st.CachedTailRunner, "from_pretrained", lambda *a, **k: SimpleNamespace(final_logit_softcapping=cfg["model"]["final_logit_softcapping"]))
    monkeypatch.setattr(core, "load_model_saes_from_cfg", lambda *a, **k: ({int(cfg["model"]["hook_layer"]): None}, None))
    monkeypatch.setattr(st, "StreamBench", lambda *a: None)
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(st, "run_campaign", lambda *a, **k: seen.append(k))
    st.main(["--config", str(path), "--num-threads", "2", *options])
    assert seen == [{"registered": st.REGISTERED_KL["gemma2_2b"], "go_on": go_on}]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def test_decision_rule() -> None:
    assert st.decide([0.3, 0.9], [0.2, 0.1], 0) == "supported" and st.decide([1.1, 2.0], [0.2, 0.3], 0) == "refuted"
    assert st.decide([0.5, 1.2], [0.0], 0) == "undecided" and st.decide(None, [], 0) == "undecided"
    assert st.decide([0.3, 0.9], [0.2, -0.11], 0) == "undecided" and st.decide([0.3, 0.9], [0.0, -0.09], 4) == "supported"
    assert st.decide([0.3, 0.9], [0.2], 5) == "no verdict"
    none, some = "confinement brings no protection", "confinement protects"
    assert st.unmet([0.5, 1.4], [0.0], "undecided")[none] == [] and "1.5" in st.unmet([0.5, 1.6], [0.0], "undecided")[none][0]
    for verdict in ("supported", "refuted", "no verdict"):
        assert st.unmet([0.5, 1.4], [0.0], verdict)[none] == ["the verdict is not undecided"]
    assert st.unmet([0.5, 0.9], [0.0, -0.2], "undecided")[none] == ["the unconfined edit gains less by 0.200 nats"]
    assert st.unmet([1.1, 2.0], [0.05], "refuted")[some] == [] and st.unmet([1.1, 2.0], [0.0, 0.3], "refuted")[some] == ["the span gains less by 0.300 nats"]


def test_the_lift_of_the_tasks_that_carry_the_change() -> None:
    x = {"kl_t0_by_task": [0.0, 0.01, 0.03], "lift": [1.0, 0.5, 0.2]}
    y = {"kl_t0_by_task": [0.0, 0.04, 0.04], "lift": [0.0, 0.7, 0.6]}
    assert st.carrying_lift_difference(x, y) == pytest.approx(0.375 * -0.2 + 0.625 * -0.4)  # the first task carries nothing
    assert st.carrying_lift_difference(y, x) == pytest.approx(-st.carrying_lift_difference(x, y))


def _fake(root: Path, *, ratio: float = 0.5, closed: int = 0, reproduce: float = 1.0, lift_free: float = 0.9, last: bool = False) -> list[Path]:
    """Unit files of both models. Stopped span 0.02 nats, stopped unconfined ``ratio`` times that, LoRA a quarter."""
    rng = np.random.default_rng(3)
    paths = []
    for path, model in zip(CONFIGS, st.MODELS):
        cfg = eg.load_config(path)
        cfg["experiment"]["output_root"] = str(root / model)
        root.mkdir(parents=True, exist_ok=True)
        new = root / f"{path.stem}.yaml"
        new.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        paths.append(new)
        n = int(cfg["suite_c1"]["steps_per_task"])
        for u in st.plan_units(st.ARM_NAMES, (42, *st.SPLITS)):
            head = st.unit_header(cfg, u)
            if u.kind == "train":
                steps = {"fixed": n, "stopped": n if last and u.arm == FREE else 6, "patience": 6}
                row = {"steps": steps, "validation_overlap": 0, "read_init_sha256": "x", "lift_val": [0.1] * n}
            else:
                kl = {"fixed": {SPAN: 0.1, FREE: 0.5, LORA: 0.2}, "stopped": {SPAN: 0.02, FREE: 0.02 * ratio, LORA: 0.005}}
                kl["patience"] = kl["stopped"]
                value = kl[u.kind][u.arm] * math.exp(0.1 * rng.normal())
                if u.kind == "fixed" and u.seed == 42:
                    value = st.REGISTERED_KL[model][u.arm] * reproduce
                shut = u.seed in st.SPLITS[:closed] and model == st.MODELS[0]
                value = 0.0 if shut else value
                tokens = {"content_tokens": 100, "open_tokens": 0 if shut else 7, "acting_tokens": 0 if shut else 5, "acting_by_task": [0] * 6, "sha256": f"{u.seed}"}
                lift = {SPAN: 0.8, FREE: lift_free, LORA: 0.8}[u.arm]
                final = {
                    "kl_t0": value, "kl_t0_by_task": [0.0] * 5 + [value], "kl_t0_t5": value / 6, "kl_t1_to_t5": [0.0] * 5, "lift": [lift] * 6,
                    "mean_lift": lift, "top1": [0.5] * 6, "t0_top1": 0.4, "wiki_kl": 1e-4, "kl_t0_bf16": value,
                }  # fmt: skip
                row = {"router": {"t0": tokens}, "final": final, "steps": [6] * 6, "same_as": None}
            core.atomic_write_json(root / model / f"{u.stem}.json", {**head, **row})
    return paths


def _analyze(paths: list[Path]) -> dict[str, Any]:
    st.main(["--analyze", "--config", *map(str, paths)])
    return json.loads((paths[0].parent / "analysis.json").read_text(encoding="utf-8"))


def _line(text: str, start: str) -> str:
    return next(x for x in text.splitlines() if x.strip().startswith(start))


def test_analysis_recovers_known_ratios_with_the_checks_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res = _analyze(_fake(tmp_path))
    text = capsys.readouterr().out
    order = [text.index(f"Check {i}") for i in range(6)] + [text.index("PRIMARY"), text.index("VERDICT"), text.index("Second family"), text.index("Described")]
    assert order == sorted(order)
    prim = res["primary"]
    assert prim["n_splits"] == 8 and prim["ratio"] == pytest.approx(0.5, rel=0.15) and prim["p_two_sided"] == pytest.approx(2 / 256)
    assert prim["lift_difference"] == pytest.approx(0.1) and "lift" in _line(text, "PRIMARY")
    assert res["verdict"] == "supported" and res["faults"] == {} and "FAILED" not in text
    ratios = {k: v["ratio"] for k, v in res["second_family"].items()}
    assert ratios["1) fixed over stopped, free_r4"] > 20 and ratios["3) stopped routed_lora_r4 over stopped span64"] == pytest.approx(0.25, rel=0.15)
    assert len(ratios) == 4 and all(v["p_holm"] == pytest.approx(4 * 2 / 256) for v in res["second_family"].values())
    assert all(res["sentences_unmet_conditions"].values())  # neither sentence may be written
    assert (tmp_path / "P4_STOPPED_STREAM_REPORT.md").stat().st_size > 0
    row = next(r for r in res["described"]["streams"] if (r["model"], r["arm"], r["kind"]) == ("gemma3_1b", SPAN, "stopped"))
    assert row["olora_over_edit"] == pytest.approx(0.772 / row["kl_t0_t5"])


def test_split_value_is_the_mean_over_the_models(tmp_path: Path) -> None:
    res = _analyze(_fake(tmp_path))
    rows = {m: {a: json.loads((tmp_path / m / f"{st.Unit(512, a, 0, 'stopped').stem}.json").read_text())["final"]["kl_t0"] for a in (FREE, SPAN)} for m in st.MODELS}
    want = np.mean([math.log(r[FREE] / r[SPAN]) for r in rows.values()])
    assert res["primary"]["ln_ratio_by_split"]["512"] == pytest.approx(want)


def test_closed_pairs_leave_and_more_than_four_give_no_verdict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res = _analyze(_fake(tmp_path / "four", closed=4))
    text = capsys.readouterr().out
    assert res["verdict"] == "supported" and len(res["checks"]["router_closed"]["pairs"]) == 4 and res["primary"]["n_splits"] == 8
    assert "gemma3_1b split 256" in _line(text, "Check 4")
    assert _analyze(_fake(tmp_path / "five", closed=5))["verdict"] == "no verdict"


def test_verdict_names_failed_checks_and_a_reduced_design(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = _fake(tmp_path / "a", reproduce=1.02, last=True)
    _analyze(paths)
    text = capsys.readouterr().out
    verdict = _line(text, "VERDICT")
    assert "reproduction of span64 on gemma3_1b" in verdict and "stopping had nothing to do for free_r4" in verdict
    lora = _line(text, "3) stopped routed_lora_r4")
    assert "reproduction of routed_lora_r4" in lora and "nothing to do" not in lora
    _analyze(paths[:1])
    assert "both models" in _line(capsys.readouterr().out, "VERDICT")
    # A changed setting is named.
    cfg = eg.load_config(paths[0])
    cfg["experiment"]["use_wikitext"] = False
    for u in st.plan_units(st.ARM_NAMES, (42, *st.SPLITS)):
        path = tmp_path / "a" / st.MODELS[0] / f"{u.stem}.json"
        core.atomic_write_json(path, {**json.loads(path.read_text(encoding="utf-8")), **st.unit_header(cfg, u)})
    paths[0].write_text(yaml.safe_dump(cfg), encoding="utf-8")
    _analyze(paths)
    assert "experiment.use_wikitext" in _line(capsys.readouterr().out, "VERDICT")


def test_an_unfinished_campaign_shows_its_checks_and_no_outcome(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def _checks_only(paths: list[Path], words: str) -> str:
        with pytest.raises(SystemExit, match=words):
            st.main(["--analyze", "--config", *map(str, paths)])
        text = capsys.readouterr().out
        assert not any(w in text for w in ("Outcome", "PRIMARY", "VERDICT", "ratio", "Described"))
        assert not list(paths[0].parent.glob("analysis.json")) and not list(paths[0].parent.glob("*.md"))
        return text

    paths = _fake(tmp_path / "a")
    (tmp_path / "a" / st.MODELS[0] / f"{st.Unit(256, FREE, 2, 'train').stem}.json").unlink()
    text = _checks_only(paths, "no outcome: campaign not complete, 1 units absent")
    # What was not compared does not pass.
    assert "FAIL (95 of 96 tasks compared" in _line(text, "Check 0b") and "FAIL (323 of 324 runs" in _line(text, "Check 3")
    assert ": pass (" in _line(text, "Check 1") and ": pass (" in _line(text, "Check 2")
    # A shorter plan in the configuration does not shorten the analysis, and a changed setting is named.
    paths = _fake(tmp_path / "b")
    cfg = eg.load_config(paths[0])
    cfg["experiment"].update(splits=[42], arms=[SPAN, FREE])
    cfg["suite_c1"]["lr_modular"] = 0.02
    paths[0].write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert "237 absent" in _line(_checks_only(paths, "237 units absent.*suite_c1.lr_modular"), "Check 0,")


def test_failed_router_overlap_and_read_checks_are_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    paths = _fake(tmp_path)
    for unit, change in (
        (st.Unit(256, FREE, 0, "stopped"), lambda r: r["router"]["t0"].update(sha256="other")),
        (st.Unit(512, SPAN, 3, "train"), lambda r: r.update(validation_overlap=2)),
        (st.Unit(1024, SPAN, 3, "train"), lambda r: r.update(read_init_sha256="y")),
    ):
        path = tmp_path / st.MODELS[1] / f"{unit.stem}.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        change(row)
        core.atomic_write_json(path, row)
    res = _analyze(paths)
    verdict = _line(capsys.readouterr().out, "VERDICT")
    for words in ("router differs between arms", "validation cases", "read matrices differ"):
        assert words in verdict
    assert res["verdict"] == "supported"  # the verdict stands beside the names of what failed


def test_a_lower_change_with_a_lower_lift_is_no_advantage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res = _analyze(_fake(tmp_path, lift_free=0.6))
    text = capsys.readouterr().out
    assert res["verdict"] == "undecided" and res["primary"]["ci95"][1] < 1
    assert "no advantage" in _line(text, "PRIMARY") and "the unconfined edit gains less by 0.200" in _line(text, "'confinement brings no protection'")


def test_a_refuted_claim_does_not_allow_the_sentence_if_the_span_gains_less(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    res = _analyze(_fake(tmp_path / "less", ratio=2.0, lift_free=1.0))
    text = capsys.readouterr().out
    assert res["verdict"] == "refuted" and "the span gains less by 0.200" in _line(text, "'confinement protects'")
    res = _analyze(_fake(tmp_path / "equal", ratio=2.0, lift_free=0.8))
    assert res["verdict"] == "refuted" and res["sentences_unmet_conditions"]["confinement protects"] == []


def test_equal_changes_allow_the_sentence_and_zero_is_an_error(tmp_path: Path) -> None:
    res = _analyze(_fake(tmp_path / "a", ratio=1.0))
    assert res["verdict"] == "undecided" and res["sentences_unmet_conditions"]["confinement brings no protection"] == []
    paths = _fake(tmp_path / "b")
    path = tmp_path / "b" / st.MODELS[0] / f"{st.Unit(256, FREE, 0, 'stopped').stem}.json"
    row = json.loads(path.read_text(encoding="utf-8"))
    row["final"]["kl_t0"] = 0.0
    core.atomic_write_json(path, row)
    with pytest.raises(SystemExit, match="zero"):
        _analyze(paths)


def test_unit_is_hashable_and_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        st.Unit(42, SPAN, 1, "train").seed = 1
