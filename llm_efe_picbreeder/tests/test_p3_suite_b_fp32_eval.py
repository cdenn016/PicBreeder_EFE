"""Suite B1 float32 evaluation (script v5, 2026-12-21): config resolution and routing. No model loads."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from llm_efe_picbreeder.grafting import p3_suite_b_protocol as P

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_g2() -> ModuleType:
    mod_name = "_p3b_fp32_eval_run_p3_suite_b_gemma2"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS_DIR / "run_p3_suite_b_gemma2.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    torch.set_num_threads(2)
    return mod


def _parse(g2: ModuleType, monkeypatch: pytest.MonkeyPatch, cfg: Path, *extra: str) -> Any:
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(cfg), *extra])
    return g2.parse_args()


def test_b1_eval_dtype_defaults_to_float32_reads_yaml_validates_and_is_fingerprinted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    g2 = _load_g2()
    plain = tmp_path / "plain.yaml"
    plain.write_text("experiment:\n  seeds: [42]\n", encoding="utf-8")
    bf = tmp_path / "bf.yaml"
    bf.write_text("experiment:\n  seeds: [42]\nsuite_b1:\n  eval_dtype: bfloat16\n", encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text("experiment:\n  seeds: [42]\nsuite_b1:\n  eval_dtype: float16\n", encoding="utf-8")

    a_def = _parse(g2, monkeypatch, plain)
    assert a_def.b1_eval_dtype == "float32"
    assert _parse(g2, monkeypatch, bf).b1_eval_dtype == "bfloat16"
    assert _parse(g2, monkeypatch, bf, "--b1-eval-dtype", "float32").b1_eval_dtype == "float32"
    with pytest.raises(ValueError, match="eval_dtype"):
        _parse(g2, monkeypatch, bad)

    ck = tmp_path / "seed_42.pt"
    ck.write_bytes(b"ckpt")
    fp32 = g2.compute_run_fingerprint("b1", 42, a_def, ck)
    fpbf = g2.compute_run_fingerprint("b1", 42, _parse(g2, monkeypatch, bf), ck)
    ok, why = g2.fingerprint_matches(fp32, fpbf)
    assert not ok and "hyperparams" in why


def test_output_dir_flag_parses(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    g2 = _load_g2()
    cfg = tmp_path / "c.yaml"
    cfg.write_text("experiment:\n  seeds: [42]\n", encoding="utf-8")
    assert _parse(g2, monkeypatch, cfg).output_dir is None
    assert _parse(g2, monkeypatch, cfg, "--output-dir", str(tmp_path / "o")).output_dir == str(tmp_path / "o")


class _Mod(torch.nn.Module):
    def num_active_parameters(self) -> int:
        return 3


def _pair_pack(tag: str, n: int = 4) -> dict[str, Any]:
    return {
        "tag": tag,
        "skill_indices": [1, 2, 4, 5][:n],
        "base_logits": torch.zeros(n, 2, 5),
        "pred_valid": torch.ones(n, 2, dtype=torch.bool),
    }


def test_run_suite_b1_routes_every_reported_metric_through_the_eval_model(monkeypatch: pytest.MonkeyPatch) -> None:
    g2 = _load_g2()
    train_runner, eval_runner = SimpleNamespace(dtype=torch.bfloat16), SimpleNamespace(dtype=torch.float32)
    packs = {k: _pair_pack(f"train:{k}") for k in ("b1_compat_train", "b1_incompat_train", "off_dorm", "b1_untouched", "b1_compat_test", "b1_incompat_test", "off_wiki")}
    eval_packs = {k: _pair_pack(f"eval:{k}") for k in g2.B1_EVAL_PACK_KEYS}
    calls: list[tuple[str, Any, str]] = []

    def fake_pair(runner: Any, pack: dict[str, Any], mod: Any, guard: Any, **kw: Any) -> dict[str, Any]:
        calls.append(("eval_pair", runner, pack["tag"]))
        n = len(pack["skill_indices"])
        return {
            "logits": torch.zeros(n, 2, 5),
            "mean_logprob_lift": 0.0,
            "top1_acc": 0.0,
            "top5_acc": 0.0,
            "forgetting_kl": 0.0,
            "forgetting_kl_max": 0.0,
            "per_sample_forgetting_kl": torch.zeros(n),
            "sae_span_orth_leak": None,
            "sae_span_orth_leak_bf16_realized": None,
            "sae_span_orth_leak_fp32_design": None,
            "orth_leak_status": "n/a",
        }

    def fake_wiki(runner: Any, pack: dict[str, Any], mod: Any, guard: Any, **kw: Any) -> dict[str, float]:
        calls.append(("eval_wiki", runner, pack["tag"]))
        return {"wikitext_kl": 0.0, "wikitext_ppl_ratio": 1.0, "wikitext_exact_zero_frac": 0.0}

    def fake_train(mod: Any, runner: Any, train_pack: dict[str, Any], dorm_pack: dict[str, Any], **kw: Any) -> dict[str, Any]:
        calls.append(("train", runner, train_pack["tag"] + "|" + dorm_pack["tag"]))
        return {
            "init_ce": 0.0, "final_ce": 0.0, "ce_drop": 0.0, "coldstart_ste_used": False, "coldstart_channels": [],
            "skipped_steps": 0, "skipped_reasons": {}, "step1_awakening": None, "step2_awakening": None,
            "wall_time_s": 0.0, "dormancy_margin": {"n_c1_violations": 0}, "ste_channels": [], "probe_ce_drop": 0.0,
        }

    monkeypatch.setattr(g2, "eval_pair_pack_guarded", fake_pair)
    monkeypatch.setattr(g2, "eval_off_wikitext_guarded", fake_wiki)
    monkeypatch.setattr(g2, "train_sae_span_task", fake_train)
    monkeypatch.setattr(g2, "_clone_graft_fresh", lambda *a, **k: _Mod())

    out = g2.run_suite_b1_for_seed(
        42, train_runner, None, None, {"efe_port_max_diff": 0.0, "random_sparse_distill": {}}, packs, torch.eye(2),
        g2.SanityGuardStats(), steps=1, dormancy_cells=(P.HEADLINE_DORMANCY_CELL_DEFAULT,),
        headline_cell=P.HEADLINE_DORMANCY_CELL_DEFAULT, eval_runner=eval_runner, eval_packs=eval_packs,
    )
    evals = [c for c in calls if c[0] != "train"]
    trains = [c for c in calls if c[0] == "train"]
    assert evals and trains
    assert all(c[1] is eval_runner and c[2].startswith("eval:") for c in evals), [c for c in evals if c[1] is not eval_runner or not c[2].startswith("eval:")]
    assert all(c[1] is train_runner and c[2].startswith("train:") and "test" not in c[2] for c in trains)
    assert {c[2] for c in evals} == {f"eval:{k}" for k in g2.B1_EVAL_PACK_KEYS}
    assert len(trains) == len(g2.B1_REGIMES) * len(g2.B1_OPTIMIZERS) * len(g2.B1_ARCHITECTURES)
    assert "eval_dtype" in out

    # Without an eval model, evaluation falls back to the training runner and packs (registered BF16 path).
    calls.clear()
    g2.run_suite_b1_for_seed(
        42, train_runner, None, None, {"efe_port_max_diff": 0.0, "random_sparse_distill": {}}, packs, torch.eye(2),
        g2.SanityGuardStats(), steps=1, dormancy_cells=(P.HEADLINE_DORMANCY_CELL_DEFAULT,),
        headline_cell=P.HEADLINE_DORMANCY_CELL_DEFAULT,
    )
    assert all(c[1] is train_runner for c in calls)


def test_fp32_head_cache_holds_the_training_and_evaluation_heads() -> None:
    g2 = _load_g2()

    class _R:
        def __init__(self) -> None:
            self.model = type("M", (), {})()
            self.model.lm_head = torch.nn.Linear(3, 5, bias=False)

    g2.clear_fp32_head_cache()
    r1, r2 = _R(), _R()
    w1, _ = g2._get_fp32_head(r1)
    g2._get_fp32_head(r2)
    assert g2._get_fp32_head(r1)[0] is w1  # not evicted by the second runner
    g2.clear_fp32_head_cache()
