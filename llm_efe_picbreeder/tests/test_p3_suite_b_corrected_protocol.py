"""Suite B with the corrected protocol: LoRA T0 start, sweep points, Gemma-3 float32 Suite B1, kept arms. No model loads."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import yaml

from llm_efe_picbreeder.grafting import p3_suite_b_protocol as P

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("run_p3_suite_b_gemma2", "run_p3_suite_b_gemma3")
VOCAB = 5


def _load_script(name: str) -> ModuleType:
    mod_name = f"_p3b_corrected_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    torch.set_num_threads(2)
    return mod


# ---------------------------------------------------------------------------
# Toy LoRA stream: one parameter theta, whose training answer keeps improving while the held-out answer peaks early
# ---------------------------------------------------------------------------


class _ToyLoRA:
    """Stands in for ``ContinualTailLoRA``: ``lora_A[0]`` is theta, ``lora_B`` is unused."""

    def __init__(self, runner: "_ToyRunner", **_: Any) -> None:
        self.runner = runner
        self.ad = SimpleNamespace(lora_A=nn.Parameter(torch.zeros(1)), lora_B=nn.Parameter(torch.zeros(1)))
        self.adapters = [("layer", self.ad)]
        self.is_attached = False

    def attach(self) -> "_ToyLoRA":
        self.runner.theta, self.is_attached = self.ad.lora_A, True
        return self

    def detach(self) -> None:
        self.runner.theta, self.is_attached = torch.zeros(1), False

    __enter__ = attach

    def __exit__(self, *_: Any) -> None:
        self.detach()

    def parameters(self) -> list[nn.Parameter]:
        return [self.ad.lora_A, self.ad.lora_B]

    def num_trainable_parameters(self) -> int:
        return 2


class _ToyCache:
    def __init__(self, seq_len: int, n: int = 4) -> None:
        self.batch_size, self.seq_len = n, seq_len
        self.hidden_at_hook = torch.zeros(n, seq_len, 2)
        self.content_mask = torch.ones(n, seq_len, dtype=torch.bool)
        self.h_norm = torch.ones(n, seq_len, 1)
        self.base_logits = torch.zeros(n, 2, VOCAB)
        self.base_log_probs = torch.full((n, 2, VOCAB), -math.log(VOCAB))
        self.valid_last_k_mask = torch.ones(n, 2, dtype=torch.bool)
        self.valid_last_k_indices = torch.zeros(n, 2, dtype=torch.long)

    def slice_batch(self, idx: torch.Tensor) -> "_ToyCache":
        return _ToyCache(self.seq_len, len(idx))


class _ToyRunner:
    dtype, final_logit_softcapping, d_model = torch.bfloat16, None, 2

    def __init__(self) -> None:
        self.theta: torch.Tensor = torch.zeros(1)

    def forward_tail(self, h: torch.Tensor, cache: Any, **kw: Any) -> SimpleNamespace:
        th, zero = self.theta[0], 0.0 * self.theta[0]
        # token 0 (training answer) 3 theta, token 1 (held-out answer) 2 theta - theta^2; off-topic logits stay at the base
        on = torch.stack([3.0 * th, 2.0 * th - th**2, zero, zero, zero])
        row = torch.stack([zero] * VOCAB) if kw.get("last_k") else on
        return SimpleNamespace(logits=row.expand(h.shape[0], 2, VOCAB))


def _toy_pack(token: int, seq_len: int = 3) -> dict[str, Any]:
    """One pack that carries the keys of both scripts; every answer is ``token``."""
    c = _ToyCache(seq_len)
    pos, valid, tgt = torch.zeros(4, 2, dtype=torch.long), torch.ones(4, 2, dtype=torch.bool), torch.full((4, 2), token)
    return {
        "cache": c, "pred_pos": pos, "pp": pos, "pred_valid": valid, "pv": valid, "target_ids": tgt, "tgt": tgt, "u_coords": None, "u": None,
        "base_logits": c.base_logits, "base_metrics": {"base_top1_acc": 0.2},
    }


def _toy_packs() -> dict[str, dict[str, Any]]:
    packs = {k: _toy_pack(0) for k in ("a_train", "t0_evo_pad")}
    packs.update({k: _toy_pack(1) for k in ("a_val", "a_test", "t0_val", "t0_test")})
    packs.update({k: _toy_pack(1, seq_len=2) for k in ("off_dorm", "off_dorm_pad", "off_wiki", "off_test_wiki", "integrity", "integrity_32")})
    for i in range(1, 7):
        packs.update({f"t{i}_train": _toy_pack(0), f"t{i}_train_pad": _toy_pack(0), f"t{i}_val": _toy_pack(1), f"t{i}_test": _toy_pack(1)})
    return packs


def _toy_metrics(runner: _ToyRunner, pack: dict[str, Any]) -> dict[str, Any]:
    with torch.no_grad():
        lg = runner.forward_tail(pack["cache"].hidden_at_hook, pack["cache"]).logits.float()
    lift = float((torch.log_softmax(lg, -1)[..., 1] + math.log(VOCAB)).mean())
    return {"mean_logprob_lift": lift, "top1_acc": 0.5, "top5_acc": 0.5, "logits": lg}


def _run_lora_stream(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **kw: Any) -> tuple[dict[str, Any], float, list[float]]:
    """Run the plain LoRA arm of Suite B2 on the toy stream: (result, held-out T0 lift, T0 learning rates used)."""
    mod = _load_script(name)
    runner, packs = _ToyRunner(), _toy_packs()
    tasks = [SimpleNamespace(task_id=f"T{i}", primary_skills=(0,), test=[SimpleNamespace(prompt="p")]) for i in range(1, 7)]
    monkeypatch.setattr(mod, "ContinualTailLoRA", _ToyLoRA)
    t0_lrs: list[float] = []
    common = {"t0_lora_steps": 60, "steps_per_task": 2, "lr_lora": 0.05, "do_generate": False, **kw}
    if name.endswith("gemma2"):
        real_train = mod.train_tail_lora_task

        def train(lora: Any, rn: Any, pack: dict[str, Any], *a: Any, **k: Any) -> dict[str, Any]:
            if pack is packs["a_train"]:
                t0_lrs.append(float(k["lr"]))
            return real_train(lora, rn, pack, *a, **k)

        def pair(rn: Any, pack: dict[str, Any], *_: Any, **__: Any) -> dict[str, Any]:
            return {
                **_toy_metrics(rn, pack), "ppl_ratio": 1.0, "steering_win_rate": 0.5, "anti_steering_rate": 0.0, "forgetting_kl": 0.0,
                "sae_span_orth_leak": None, "sae_span_orth_leak_bf16_realized": None, "sae_span_orth_leak_fp32_design": None, "orth_leak_status": "n/a",
            }

        monkeypatch.setattr(mod, "train_tail_lora_task", train)
        monkeypatch.setattr(mod, "guarded_val_logits", lambda rn, g, h, vp, label: rn.forward_tail(h, vp["cache"]).logits.float())
        monkeypatch.setattr(mod, "eval_pair_pack_guarded", pair)
        monkeypatch.setattr(mod, "eval_off_wikitext_guarded", lambda *a, **k: {"wikitext_kl": 0.0, "wikitext_ppl_ratio": 1.0, "wikitext_exact_zero_frac": 1.0})
        monkeypatch.setattr(mod, "eval_integrity_32_guarded", lambda *a, **k: {"integrity_overall_acc": 1.0, "integrity_delta_vs_base": 0.0})
        monkeypatch.setattr(mod, "audit_lora_intruder_dims", lambda *a, **k: {"intruder_frac": 0.0, "mean_top_k_cos": 1.0, "rel_frobenius_delta": 0.0})
        res, _ = mod.run_suite_b2_for_seed(
            42, runner, None, None, {"hyperparams": {}}, SimpleNamespace(tasks=tasks), packs, torch.eye(2), {}, {"base": {}},
            mod.SanityGuardStats(), only_arms=("continual_lora_qv",), batch_size=4, **common,
        )
    else:
        real_train = mod.train_kl_reg_adapter_steps

        def train(rn: Any, m: Any, params: Any, opt: Any, pack: dict[str, Any], *a: Any, **k: Any) -> dict[str, Any]:
            if pack is packs["t0_evo_pad"]:
                t0_lrs.append(float(opt.param_groups[0]["lr"]))
            return real_train(rn, m, params, opt, pack, *a, **k)

        def split(se: Any, m: Any, pack: dict[str, Any], **_: Any) -> tuple[dict[str, Any], torch.Tensor]:
            r = _toy_metrics(se.runner, pack)
            return r, r["logits"]

        torch.save({"rho_cal": 0.02, "rho_cap": 0.03, "ufr_efe_graft": {"genome": {}, "layerized_state_dict": {}}, "direct_goal_neat": {"genome": {}}}, tmp_path / "seed_42.pt")
        monkeypatch.setattr(mod, "SUITE_A_CKPT_DIR", tmp_path)
        monkeypatch.setattr(mod, "check_suite_a_ckpt_version", lambda *a, **k: {})
        monkeypatch.setattr(mod, "deserialize_genome", lambda d: None)
        monkeypatch.setattr(mod, "LayerizedDAG", lambda *a, **k: SimpleNamespace(load_state_dict=lambda sd: None))
        monkeypatch.setattr(mod, "train_kl_reg_adapter_steps", train)
        monkeypatch.setattr(mod, "eval_continuation_split", split)
        monkeypatch.setattr(mod, "eval_wiki_off_topic", lambda *a, **k: {"mean_kl": 0.0, "ppl_ratio": 1.0, "abs_delta_ppl_pct": 0.0, "exact_zero_frac": 1.0})
        monkeypatch.setattr(mod, "eval_integrity_probe", lambda *a, **k: {"overall_acc": 1.0, "reasoning_acc": 1.0, "benign_refusal_acc": 1.0, "delta_vs_base": 0.0})
        svd = {k: None for k in ("mean_intruder_count", "total_intruder_count", "mean_intruder_frac", "mean_top_k_cos", "subspace_orth_leak_rel")}
        monkeypatch.setattr(mod, "audit_intruder_dimensions_arm", lambda *a, **k: dict(svd))
        ds = SimpleNamespace(test_std={s: tasks[0].test for s in mod.SKILL_NAMES}, test_para={s: [] for s in mod.SKILL_NAMES})
        res = mod.run_suite_b2_seed(
            42, 0, runner, mod.SafeTailEvaluator(runner), SimpleNamespace(decoder_atoms=torch.eye(2)), None, ds,
            SimpleNamespace(tasks=tasks, off_test_texts=["o"]), packs, {}, arms=("continual_lora_qv",), **common,
        )
    return res, float(res["arms"]["continual_lora_qv"]["summary"]["t0_lift"]), t0_lrs


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("lr_grid", [True, False])
def test_lora_t0_start_is_selected_on_suite_a_val(name: str, lr_grid: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _, fixed, _ = _run_lora_stream(name, monkeypatch, tmp_path, t0_lora_selection="fixed_budget", lr_grid=lr_grid)
    res, chosen, lrs = _run_lora_stream(name, monkeypatch, tmp_path, lr_grid=lr_grid)
    assert fixed < -1.0  # the registered fixed budget overfits: worse than the frozen base on held-out prompts
    assert chosen > 0.0
    assert lrs == pytest.approx([0.05 / 3, 0.05, 0.15] if lr_grid else [0.05])
    info = res.get("lora_t0_warmstart") or res["t0_lora_warmstart_stats"]
    assert info["selection"] == "val" and 0 < info["val_early_stop"]["chosen_step"] < 60 and ("lr_grid" in info) is lr_grid


@pytest.mark.parametrize("name", NAMES)
def test_sweep_points_share_the_main_runs_lora_t0_start(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    main: dict[str, Any] = {"steps_per_task": 2, "lr_lora": 0.05, "lr_lora_t0": 0.05, "lora_t0_cache": {}}
    _, main_lift, main_lrs = _run_lora_stream(name, monkeypatch, tmp_path, **main)
    assert len(main_lrs) == 3 and main["lora_t0_cache"]
    point = P.sweep_point_kwargs(main, "lr_mult", 8.0)
    _, point_lift, point_lrs = _run_lora_stream(name, monkeypatch, tmp_path, **point)
    assert point["lr_lora"] == pytest.approx(0.4) and point_lift == main_lift and point_lrs == []  # not trained again
    _, own_lift, own_lrs = _run_lora_stream(name, monkeypatch, tmp_path, **{**point, "lora_t0_cache": None})
    assert own_lift == pytest.approx(main_lift) and own_lrs == pytest.approx(main_lrs)  # nor at the scaled rate
    _, retrained, _ = _run_lora_stream(name, monkeypatch, tmp_path, lr_lora=0.4)
    assert abs(retrained - main_lift) > 1e-3  # what a sweep point started from when it used its own rate


def test_a_sweep_point_differs_from_the_main_run_only_in_its_knob() -> None:
    main = {
        "steps_per_task": 50, "t0_lora_steps": 120, "lr_adam": 0.005, "lr_sgd": 0.05, "lr_loreft": 0.002, "lr_lora": 0.001, "lr_lora_t0": 0.001,
        "val_stop": {"every": 5, "patience": 3}, "lr_grid": True, "lr_grid_mults": (1 / 3, 1.0, 3.0), "t0_lora_selection": "val", "lora_t0_cache": {},
    }

    def changed(knob: str, value: float) -> dict[str, Any]:
        out = P.sweep_point_kwargs(main, knob, value)
        assert out["lora_t0_cache"] is main["lora_t0_cache"]
        return {k: v for k, v in out.items() if k not in main or main[k] != v}

    assert changed("rho_mult", 0.5) == {"rho_mult": 0.5, "do_generate": False}
    assert changed("steps_mult", 0.25) == {"steps_per_task": 12, "do_generate": False}
    assert changed("lr_mult", 2.0) == {"lr_adam": 0.01, "lr_sgd": 0.1, "lr_loreft": 0.004, "lr_lora": 0.002, "do_generate": False}
    with pytest.raises(ValueError):
        P.sweep_point_kwargs(main, "rho", 0.5)


# ---------------------------------------------------------------------------
# Settings: corrected values by default, registered ones by config
# ---------------------------------------------------------------------------


def _parse(name: str, monkeypatch: pytest.MonkeyPatch, cfg: Path, *extra: str) -> Any:
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(cfg), *extra])
    return _load_script(name).parse_args()


@pytest.mark.parametrize("name", NAMES)
def test_corrected_settings_are_the_default_and_the_registered_ones_a_config(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    keys = ("b1_eval_dtype", "b1_curve_every", "random_sparse_match", "t0_lora_selection")
    plain, reg, bad = (tmp_path / f"{n}.yaml" for n in ("plain", "registered", "bad"))
    plain.write_text("{}\n", encoding="utf-8")
    reg.write_text(
        "suite_b1: {eval_dtype: bfloat16, curve_every: 0, random_sparse_match: edges}\nsuite_b2: {t0_lora_selection: fixed_budget}\n", encoding="utf-8"
    )
    bad.write_text("suite_b1: {eval_dtype: float16}\n", encoding="utf-8")
    a, r = _parse(name, monkeypatch, plain), _parse(name, monkeypatch, reg)
    assert [getattr(a, k) for k in keys] == ["float32", 1, "trainable", "val"] == [a.protocol_b[k] for k in keys]
    assert [getattr(r, k) for k in keys] == ["bfloat16", 0, "edges", "fixed_budget"] == [r.protocol_b[k] for k in keys]
    assert a.output_dir is None and _parse(name, monkeypatch, plain, "--output-dir", "x").output_dir == "x"
    with pytest.raises(ValueError, match="eval_dtype"):
        _parse(name, monkeypatch, bad)


@pytest.mark.parametrize(("name", "cfg"), [(NAMES[0], "p3_gemma2_2b_suite_b_v6.yaml"), (NAMES[1], "p3_gemma3_1b_suite_b_v5.yaml")])
def test_rerun_configs_use_the_corrected_protocol_and_a_new_folder(name: str, cfg: str, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _load_script(name)
    args = _parse(name, monkeypatch, ROOT / "configs" / cfg)
    assert Path(args.output_dir).parent == mod.OUT_DIR.parent and Path(args.output_dir) != mod.OUT_DIR
    assert (ROOT.parent / args.b2_keep_arms_from) == mod.OUT_DIR / "runs"
    assert args.b1_dormancy_cells == [args.headline_dormancy_cell]
    assert set(args.b2_arms) - {"static_caa"} == {"random_sparse_mask", "continual_lora_qv", "continual_olora_qv"}
    assert (args.b1_eval_dtype, args.b1_curve_every, args.random_sparse_match, args.t0_lora_selection) == ("float32", 1, "trainable", "val")
    registered = _parse(name, monkeypatch, ROOT / "configs" / cfg.replace("_suite_b_v6", "_full").replace("_suite_b_v5", "_full"))
    same = [k for k in vars(args) if k.startswith(("lr_", "b1_lr", "b2_steps", "b2_t0", "t0_lora_steps", "lambda", "tau", "seeds", "batch", "off_batch", "gen_", "lora_"))]
    assert {k: getattr(args, k) for k in same} == {k: getattr(registered, k) for k in same}
    assert set(yaml.safe_load((ROOT / "configs" / cfg).read_text(encoding="utf-8"))) == {"experiment", "graft", "suite_b1", "suite_b2"}


def test_partial_reruns_need_both_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("suite_b2: {arms: [continual_lora_qv]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="keep_arms_from"):
        _parse(NAMES[0], monkeypatch, cfg)


def test_kept_arms_complete_a_partial_rerun_and_other_settings_are_refused(tmp_path: Path) -> None:
    grid = P.lr_grid_record(True, (1.0,), ("a",))
    stored = {
        "suite_b2": {"arms": {"a": {"v": "old"}, "b": {"v": "old"}}, "b2_dormancy_cell": "cell", "lr_grid": grid},
        "run_fingerprint": {"sha256": "f", "components": {"script_version": "v3", "ckpt": "c", "hyperparams": {"steps": 50}}},
    }
    path = tmp_path / "seed_1.json"
    path.write_text(json.dumps(stored), encoding="utf-8")
    before = path.read_bytes()
    kw: dict[str, Any] = dict(same_keys=("ckpt", "steps"), dormancy_cell="cell", lr_grid_record=grid)
    same = {"components": {"ckpt": "c", "hyperparams": {"steps": 50}}}
    payload = P.load_kept_b2_run(path, current_fingerprint=same, **kw)
    arms, rec = P.keep_stored_b2_arms({"b": {"v": "new"}}, payload, order=("a", "b", "missing"), source="runs")
    assert arms == {"a": {"v": "old"}, "b": {"v": "new"}} and list(arms) == ["a", "b"]
    assert rec["kept"] == ["a"] and rec["rerun"] == ["b"] and rec["source_script_version"] == "v3"
    for fp, change in (
        ({"components": {"ckpt": "other", "hyperparams": {"steps": 50}}}, {}),
        ({"hyperparams": {"ckpt": "c", "steps": 40}}, {}),
        (same, {"dormancy_cell": "other"}),
        (same, {"lr_grid_record": P.lr_grid_record(False, (1.0,), ("a",))}),
    ):
        with pytest.raises(ValueError, match="other settings"):
            P.load_kept_b2_run(path, current_fingerprint=fp, **{**kw, **change})
    assert path.read_bytes() == before


# ---------------------------------------------------------------------------
# Suite B1 on Gemma-3: reported metrics from the evaluation model, curves for the runs P3-H4 matches
# ---------------------------------------------------------------------------


class _Graft(nn.Module):
    def __init__(self, *_: Any, **__: Any) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def load_state_dict(self, *_: Any, **__: Any) -> None:  # type: ignore[override]
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def clone_model(self) -> "_Graft":
        return _Graft()

    def num_active_parameters(self) -> int:
        return 3

    num_trainable_parameters = num_active_parameters


@pytest.mark.parametrize("separate_eval_model", [True, False])
def test_gemma3_suite_b1_routes_reported_metrics_through_the_eval_model(separate_eval_model: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    g3 = _load_script(NAMES[1])
    train_runner = SimpleNamespace(dtype=torch.bfloat16)
    eval_runner = SimpleNamespace(dtype=torch.float32) if separate_eval_model else train_runner
    safe_eval = g3.SafeTailEvaluator(eval_runner)

    def split(tag: str) -> dict[str, Any]:
        return {"tag": tag, "u": torch.zeros(16, 4, 2), "pv": torch.ones(2, 2, dtype=torch.bool), "tgt": torch.zeros(2, 2, dtype=torch.long), "cache": SimpleNamespace(base_logits=torch.zeros(2, 2, VOCAB))}

    train_keys = ("t0_evo", "b1_compat_train", "b1_incompat_train", "off_dorm")
    splits = {k: split(f"train:{k}") for k in (*train_keys, *g3.B1_EVAL_SPLIT_KEYS)}
    eval_splits = {k: split(f"eval:{k}") for k in g3.B1_EVAL_SPLIT_KEYS} if separate_eval_model else None
    calls: list[tuple[str, Any, str]] = []
    curves: list[bool] = []

    def cont(se: Any, mod: Any, pack: dict[str, Any], *, ref_prev_logits: torch.Tensor | None = None, **_: Any) -> tuple[dict[str, float], torch.Tensor]:
        calls.append(("eval", se.runner, pack["tag"]))
        forgetting = {} if ref_prev_logits is None else {"forgetting_kl": 0.0}
        return {"mean_logprob_lift": 0.0, "graft_nll": 1.0, "top1_acc": 0.0, **forgetting}, torch.zeros(2, 2, VOCAB)

    def wiki(se: Any, mod: Any, pack: dict[str, Any], **_: Any) -> dict[str, float]:
        calls.append(("eval", se.runner, pack["tag"]))
        return {"mean_kl": 0.0, "ppl_ratio": 1.0, "abs_delta_ppl_pct": 0.0, "exact_zero_frac": 1.0}

    def train(runner: Any, mod: Any, opt: Any, tr: dict[str, Any], off: dict[str, Any], *, curve_fn: Any = None, awakening_tracker: Any = None, **_: Any) -> dict[str, Any]:
        calls.append(("train", runner, tr["tag"] + "|" + off["tag"]))
        curves.append(curve_fn is not None)
        if awakening_tracker is not None:
            row = {k: 1.0 for k in ("row_j_off_awaken_frac", "max_row_off_awaken_frac", "upstream_off_awaken_frac", "upstream_off_mean_delta")}
            awakening_tracker.update({"step1": dict(row), "step2": dict(row)})
        out = {
            "train_ce_drop": 0.0, "probe_ce_drop": 0.1, "dormancy_margin": {"n_c1_violations": 0}, "coldstart_channels": [], "ste_channels": [],
            "skipped_steps": 0, "skipped_reasons": {},
        }
        return {**out, "curve_steps": [0, 1], "ce_drop_curve": [0.0, 0.1], "forget_kl_curve": [0.0, curve_fn()[0]]} if curve_fn is not None else out

    torch.save({"rho_cal": 0.02, "rho_cap": 0.03, "ufr_efe_graft": {k: {} for k in ("genome", "layerized_state_dict", "diff_dag_state_dict")}, "dense_mlp_1216": {"state_dict": {}}}, tmp_path / "seed_42.pt")
    monkeypatch.setattr(g3, "SUITE_A_CKPT_DIR", tmp_path)
    monkeypatch.setattr(g3, "check_suite_a_ckpt_version", lambda *a, **k: {})
    monkeypatch.setattr(g3, "deserialize_genome", lambda d: None)
    monkeypatch.setattr(g3, "port_graft_genome_to_layerized", lambda *a, **k: (_Graft(), _Graft(), 0.0, 0.0))
    monkeypatch.setattr(g3, "t0_distill_coords", lambda *a: (torch.zeros(1, 2), {}))
    monkeypatch.setattr(g3, "build_distilled_random_sparse_control", lambda *a, **k: (_Graft(), {}))
    for cls in ("DifferentiableDAG", "SAESpanResidualGraft", "RandomSparseMaskControl", "DenseMLPResidualAdapter"):
        monkeypatch.setattr(g3, cls, type(cls, (_Graft,), {}))
    monkeypatch.setattr(g3, "eval_continuation_split", cont)
    monkeypatch.setattr(g3, "eval_wiki_off_topic", wiki)
    monkeypatch.setattr(g3, "train_sae_span_steps", train)

    out = g3.run_suite_b1_seed(
        42, train_runner, safe_eval, SimpleNamespace(decoder_atoms=torch.eye(2)), SimpleNamespace(d_out=2), splits,
        steps=1, dormancy_cells=(P.HEADLINE_DORMANCY_CELL_DEFAULT,), eval_splits=eval_splits,
    )
    side = "eval" if separate_eval_model else "train"
    evals, trains = [c for c in calls if c[0] == "eval"], [c for c in calls if c[0] == "train"]
    assert {c[2] for c in evals} == {f"{side}:{k}" for k in g3.B1_EVAL_SPLIT_KEYS} and all(c[1] is eval_runner for c in evals)
    assert len(trains) == 16 and all(c[1] is train_runner and c[2].count("train:") == 2 for c in trains)
    assert out["eval_dtype"] == ("float32" if separate_eval_model else "bfloat16")
    cells = out["dormancy_cells"][P.HEADLINE_DORMANCY_CELL_DEFAULT]["cells"]
    needed = {P.b1_cell_key(*run) for pair in P.H4_MATCHED_PAIRS.values() for run in pair}
    assert len(needed) == sum(curves) == 6 and {k for k, r in cells.items() if "forget_kl_curve" in r} == needed
    assert P.h4_seed_inputs(cells, port_max_diff=0.0)["curves"].keys() == needed
    # every stand-in evaluation returns the same logits, so a graft that switched itself off would forget nothing
    assert all(r["untouched_t0_kl_to_base"] == pytest.approx(0.0, abs=1e-9) for r in cells.values())


def test_gemma2_suite_b1_passes_a_curve_function_only_to_the_matched_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    g2 = _load_script(NAMES[0])
    seen: list[tuple[float, bool]] = []

    def pair(runner: Any, pack: dict[str, Any], mod: Any, guard: Any, **kw: Any) -> dict[str, Any]:
        none = {k: None for k in ("sae_span_orth_leak", "sae_span_orth_leak_bf16_realized", "sae_span_orth_leak_fp32_design")}
        return {"logits": torch.zeros(4, 2, VOCAB), "mean_logprob_lift": 0.0, "graft_nll": 1.0, "top1_acc": 0.0, "top5_acc": 0.0, "forgetting_kl": 0.25, "forgetting_kl_max": 0.0, "per_sample_forgetting_kl": torch.zeros(4), "orth_leak_status": "n/a", **none}

    def train(mod: Any, runner: Any, tr: Any, off: Any, *, curve_fn: Any, optimizer_kind: str, **kw: Any) -> dict[str, Any]:
        seen.append((len(kw["primary_skills"]), curve_fn is not None))
        out = {
            "init_ce": 0.0, "final_ce": 0.0, "ce_drop": 0.0, "coldstart_ste_used": False, "coldstart_channels": [], "skipped_steps": 0, "skipped_reasons": {},
            "step1_awakening": {}, "step2_awakening": {}, "wall_time_s": 0.0, "dormancy_margin": {"n_c1_violations": 0}, "ste_channels": [], "probe_ce_drop": 0.1,
        }
        return {**out, "curve_steps": [0, 1], "ce_drop_curve": [0.0, 0.1], "forget_kl_curve": [0.0, curve_fn()[0]]} if curve_fn is not None else out

    monkeypatch.setattr(g2, "eval_pair_pack_guarded", pair)
    monkeypatch.setattr(g2, "eval_off_wikitext_guarded", lambda *a, **k: {"wikitext_kl": 0.0, "wikitext_ppl_ratio": 1.0, "wikitext_exact_zero_frac": 0.0})
    monkeypatch.setattr(g2, "train_sae_span_task", train)
    monkeypatch.setattr(g2, "_clone_graft_fresh", lambda *a, **k: _Graft())
    pack = {"skill_indices": [1, 2, 4, 5], "base_logits": torch.zeros(4, 2, VOCAB), "pred_valid": torch.ones(4, 2, dtype=torch.bool), "target_ids": torch.zeros(4, 2, dtype=torch.long)}
    packs = {k: pack for k in ("b1_compat_train", "b1_incompat_train", "off_dorm", *g2.B1_EVAL_PACK_KEYS)}

    def run(every: int) -> dict[str, Any]:
        seen.clear()
        out = g2.run_suite_b1_for_seed(
            42, SimpleNamespace(dtype=torch.float32), None, None, {"efe_port_max_diff": 0.0, "random_sparse_distill": {}}, packs, torch.eye(2),
            g2.SanityGuardStats(), steps=1, dormancy_cells=(P.HEADLINE_DORMANCY_CELL_DEFAULT,), curve_every=every,
        )
        return out["dormancy_cells"][P.HEADLINE_DORMANCY_CELL_DEFAULT]["cells"]

    cells = run(1)
    needed = {P.b1_cell_key(*run) for pair in P.H4_MATCHED_PAIRS.values() for run in pair}
    assert {k for k, r in cells.items() if r.get("forget_kl_curve") == [0.0, 0.25]} == needed
    assert len(seen) == 16 and sum(c for _, c in seen) == len(needed) == 6
    assert not any("forget_kl_curve" in r for r in run(0).values())  # registered: no curves


def test_reports_name_the_control_counts_and_the_kept_arms_once() -> None:
    rec = {"rerun": ["continual_lora_qv"], "kept": ["loreft_r4"], "source": "runs", "source_script_version": "v3"}
    ctl = {"match": "trainable", "nominal_params": 72, "live_params": 65, "evolved_nominal_params": 72, "evolved_live_params": 65}
    lines = P.protocol_report_lines({"verdict": "GO", "random_sparse_control": [ctl]}, {"verdict": "GO", "kept_arms": [rec, rec]}, None)
    assert sum("arms kept from `runs` (`v3`): loreft_r4" in ln for ln in lines) == 1
    assert any("`72 (65)` vs `72 (65)`" in ln and "match = trainable" in ln for ln in lines)


# ---------------------------------------------------------------------------
# main() of both scripts with stubbed models: what the training functions are called with
# ---------------------------------------------------------------------------


class _Stop(Exception):
    """Raised in place of the generation audit, the first step after the runs are saved."""


def _stub_main(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[ModuleType, dict[str, list[dict[str, Any]]]]:
    """Replace model loading, caching and training of ``main``; returns the module and the recorded, signature-checked calls."""
    import inspect

    mod = _load_script(name)
    g2 = name.endswith("gemma2")
    b1_name, b2_name = ("run_suite_b1_for_seed", "run_suite_b2_for_seed") if g2 else ("run_suite_b1_seed", "run_suite_b2_seed")
    calls: dict[str, list[dict[str, Any]]] = {"b1": [], "b2": [], "models": [], "audit": []}

    def audit(generations: dict[int, Any], *_: Any, **k: Any) -> None:
        calls["audit"].append({"generations": generations, **k})
        raise _Stop

    bank = SimpleNamespace(decoder_atoms=torch.eye(2), num_atoms=2, rho_cal=0.02, mutual_coherence=0.1)
    art = tmp_path / "phase0.pt"
    torch.save({"atom_bank": {}, "whitening_hook_state_dict": {}, "apply_b_dec_to_input": True, "hook_layer": 1, "hook_site": "resid_post", "deeper_layer": 2}, art)
    torch.save({"suite_a_ckpt_version": 2, "fingerprint": {"sha256": "a"}}, tmp_path / "seed_42.pt")

    def model(*_: Any, dtype: torch.dtype | None = None, **__: Any) -> _ToyRunner:
        runner = _ToyRunner()
        runner.dtype = dtype or torch.bfloat16
        calls["models"].append({"dtype": runner.dtype})
        return runner

    def pack(runner: Any, *_: Any, **__: Any) -> dict[str, Any]:
        return {**_toy_pack(1), "u_coords": torch.zeros(16, 16), "base_overall_acc": 1.0, "base_reasoning_acc": 1.0, "base_benign_refusal_acc": 1.0, "dtype": runner.dtype}

    def recorder(kind: str, fn: Any, result: Any) -> Any:
        sig = inspect.signature(fn)

        def call(*a: Any, **k: Any) -> Any:
            bound = sig.bind(*a, **k)
            bound.apply_defaults()
            calls[kind].append(dict(bound.arguments))
            return result(bound.arguments)

        return call

    def b2_result(a: dict[str, Any]) -> Any:
        arms = a["only_arms" if g2 else "arms"] or mod.B2_ALL_ARMS
        keys = {**{v: 0.0 for v in mod.B2_SWEEP_KEYS.values()}, "call": len(calls["b2"])}
        grid = P.lr_grid_record(a["lr_grid"], a["lr_grid_mults"], a["lr_grid_arms"])
        res = {"arms": {x: {"summary": dict(keys)} for x in arms}, "b2_dormancy_cell": a["dormancy_cell"], "lr_grid": grid, "wall_time_s": 0.0}
        gens = {x: {"n": len(calls["b2"])} for x in ("base", *arms)}
        return (res, gens) if g2 else {**res, "generation_samples": {"on_prompts": ["p"], "off_prompts": ["o"], "samples": gens}}

    real_ds = mod.build_suite_a_dataset
    monkeypatch.setattr(mod, "build_suite_a_dataset", lambda **k: real_ds(**{**k, "use_wikitext": False}))
    monkeypatch.setattr(mod, "audit_suite_leakage_beyond_hashes", lambda *a: {})
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(mod, "OUT_DIR", tmp_path / "registered")
    monkeypatch.setattr(mod, "PHASE0_ARTIFACT_PATH", art)
    monkeypatch.setattr(mod, "CuratedAtomBank", SimpleNamespace(from_state_dict=lambda d: bank))
    monkeypatch.setattr(mod, "FrozenWhiteningProjection", SimpleNamespace(from_state_dict=lambda d: None))
    monkeypatch.setattr(mod, "CachedTailRunner", SimpleNamespace(from_pretrained=model))
    ratios = {k: 1.0 for k in (
        "compat_adam_dense_ufr_x_over_sparse", "compat_adam_dense_mlp_1216_over_sparse", "compat_adam_rand_sparse_over_sparse",
        "compat_dense_ufr_x_adam_over_sgd", "sparse_dag_adam_incompat_over_compat",
    )}
    monkeypatch.setattr(mod, b1_name, recorder("b1", getattr(mod, b1_name), lambda a: {"wall_time_s": 0.0, "ratios": ratios}))
    monkeypatch.setattr(mod, b2_name, recorder("b2", getattr(mod, b2_name), b2_result))
    if g2:
        counts = {f"{p}{k}": 1 for p in ("", "evolved_") for k in ("nominal_params", "live_params")}
        w1 = {"efe_port_max_diff": 0.0, "random_sparse_distill": {"distill_r2": 1.0, "match": "trainable", **counts}}
        monkeypatch.setattr(mod, "WAVE1_CKPT_DIR", tmp_path)
        monkeypatch.setattr(mod, "_git_commit_info", lambda: {"commit": "c", "dirty": False})
        monkeypatch.setattr(mod, "load_wave1_models", recorder("w1", mod.load_wave1_models, lambda a: w1))
        calls["w1"] = []
        monkeypatch.setattr(mod, "t0_distill_coords", lambda *a: (None, {}))
        for f in ("_build_pair_pack", "_build_off_pack", "_build_integrity_pack"):
            monkeypatch.setattr(mod, f, pack)
        monkeypatch.setattr(mod, "run_b2_t6_cross_family_audit", audit)
    else:
        monkeypatch.setattr(mod, "SUITE_A_CKPT_DIR", tmp_path)
        monkeypatch.setattr(mod, "_git_commit_full", lambda: "c")
        monkeypatch.setattr(mod, "verify_extended_zero_leakage", lambda *a: {"zero_leakage_pass": True})
        for f in ("cache_prompt_continuation_split", "cache_off_topic_split", "cache_integrity_probe"):
            monkeypatch.setattr(mod, f, pack)
        monkeypatch.setattr(mod, "_pad_split_to_seq_len", lambda runner, split, n: split)
        monkeypatch.setattr(mod, "_fuse_prefix_batches", lambda a, b, runner: _ToyCache(3, 6))
        monkeypatch.setattr(mod, "evaluate_integrity_probe_base", lambda *a: {"overall_acc": 1.0})
        monkeypatch.setattr(mod, "run_cross_family_generation_audit", audit)
    return mod, calls


def _main(mod: ModuleType, monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["prog", *argv])
    monkeypatch.setattr(mod.torch, "set_num_threads", lambda n: None)
    with pytest.raises(_Stop):
        mod.main()


@pytest.mark.parametrize("name", NAMES)
def test_main_sweeps_with_the_main_runs_protocol_and_keeps_stored_arms(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    mod, calls = _stub_main(name, monkeypatch, tmp_path)
    cfg = tmp_path / "full.yaml"
    cfg.write_text("experiment: {seeds: [42], suite_b_output_dir: full}\n", encoding="utf-8")
    _main(mod, monkeypatch, "--config", str(cfg), "--pareto-sweep", "--pareto-rho-mults", "0.5", "--pareto-step-mults", "0.5", "--pareto-lr-mults", "2.0")

    # Suite B1 trains on the BF16 model and evaluates on a float32 one
    b1 = calls["b1"][0]
    assert [m["dtype"] for m in calls["models"]] == [torch.bfloat16, torch.float32] and b1["runner"].dtype == torch.bfloat16
    ev_runner, ev = (b1["eval_runner"], b1["eval_packs"]) if name.endswith("gemma2") else (b1["safe_eval"].runner, b1["eval_splits"])
    assert ev_runner.dtype == torch.float32 and all(p["dtype"] == torch.float32 for p in ev.values()) and b1["curve_every"] == 1
    assert set(ev) == set(mod.B1_EVAL_PACK_KEYS if name.endswith("gemma2") else mod.B1_EVAL_SPLIT_KEYS)

    # every sweep point runs the main run's protocol and T0 start with one knob changed
    main, *points = calls["b2"]
    arm_key = "only_arms" if name.endswith("gemma2") else "arms"
    assert len(points) == 3 and main["lr_grid"] is True and main["t0_lora_selection"] == "val" and main["lr_lora_t0"] == main["lr_lora"]
    changed = [{k for k in main if p[k] is not main[k] and p[k] != main[k]} - {arm_key, "do_generate"} for p in points]
    lrs = {k for k in main if k in P.SWEPT_LR_KEYS}
    assert changed == [{"rho_mult"}, {"steps_per_task"}, lrs] and all(p["lora_t0_cache"] is main["lora_t0_cache"] for p in points)

    # a partial rerun takes the other arms from the first folder and leaves that folder alone
    stored = tmp_path / "full" / "runs" / "seed_42.json"
    before = stored.read_bytes()
    n_main = json.loads(before)["suite_b2"]["arms"]["loreft_r4"]["summary"]["call"]
    part = tmp_path / "part.yaml"
    part.write_text(
        "experiment: {seeds: [42], suite_b_output_dir: part}\n"
        "suite_b2: {arms: [continual_lora_qv], keep_arms_from: full/runs, external_ppl_bos: true, val_fp32_head: true}\n",
        encoding="utf-8",
    )
    _main(mod, monkeypatch, "--config", str(part))
    new = json.loads((tmp_path / "part" / "runs" / "seed_42.json").read_text(encoding="utf-8"))
    arms = {a: r["summary"]["call"] for a, r in new["suite_b2"]["arms"].items()}
    assert set(arms) == set(mod.B2_ALL_ARMS) and {a for a, c in arms.items() if c != n_main} == {"continual_lora_qv"}
    # how validation data and generations are scored reaches the run, for the kept arms too
    if name.endswith("gemma2"):
        assert [c["ppl_bos"] for c in calls["audit"]] == [False, True] and set(calls["audit"][1]["generations"][42]) == {"base", *mod.B2_ALL_ARMS}
        assert not any(c["static_applied_vector"] for c in calls["b2"])
    else:
        assert not main["val_fp32_head"] and calls["b2"][-1]["val_fp32_head"] and new["fingerprint"]["hyperparams"]["val_fp32_head"] is True
        assert "val_fp32_head" not in json.loads(before)["fingerprint"]["hyperparams"]
    gens = new["generations"] if name.endswith("gemma2") else new["suite_b2"]["generation_samples"]["samples"]
    assert gens["loreft_r4"]["n"] == n_main and gens["continual_lora_qv"]["n"] != n_main
    assert new["suite_b2"]["kept_arms"]["source"] == "full/runs" and stored.read_bytes() == before and not (tmp_path / "registered").exists()

    # another protocol is refused before a model is loaded
    part.write_text(part.read_text(encoding="utf-8").replace("arms: [", "steps_per_task: 10, arms: ["), encoding="utf-8")
    n_models = len(calls["models"])
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(part)])
    with pytest.raises(ValueError, match="other settings"):
        mod.main()
    assert len(calls["models"]) == n_models
