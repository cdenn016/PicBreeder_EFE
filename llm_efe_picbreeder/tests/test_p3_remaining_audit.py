"""Remaining Paper 3 audit findings (2026-12-23): each correction is off by default or changes no stored number."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from llm_efe_picbreeder.grafting import benchmark_suites as BS
from llm_efe_picbreeder.grafting import p3_suite_a_protocol as A
from llm_efe_picbreeder.grafting import p3_suite_b_protocol as B

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_p3_matched_curve_and_scoring as H  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _cfg(name: str) -> dict[str, Any]:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_suite_a_new_keys_default_to_the_registered_behavior_and_leave_fingerprints_alone() -> None:
    reg = A.build_protocol_config(_cfg("p3_gemma3_1b_full.yaml"))
    assert (reg.paraphrase_items, reg.ppl_pooling, reg.p_nat_unit, reg.h1_fluency_source) == ("disjoint", "split_mean", "pack", "target_tokens")
    assert (reg.h1_collapse_rule, reg.collapse_nll_scope, reg.h3_win_needs_positive_para_lift) == ("absolute", "prompt_and_completion", False)
    fp = reg.fingerprint_dict()
    assert not {"paraphrase_items", "ppl_pooling", "p_nat_unit", "h1_fluency_source", "h1_collapse_rule", "collapse_nll_scope", "h3_win_needs_positive_para_lift"} & fp.keys()
    bad = _cfg("p3_gemma3_1b_full.yaml")
    bad["suite_a"]["ppl_pooling"] = "typo"
    with pytest.raises(ValueError, match="ppl_pooling"):
        A.build_protocol_config(bad)


@pytest.mark.parametrize("model", ["gemma2_2b", "gemma3_1b"])
def test_corrected_configs_name_the_corrected_settings_and_own_folders(model: str) -> None:
    cfg, ten = _cfg(f"p3_{model}_corrected.yaml"), _cfg(f"p3_{model}_full_10seed.yaml")
    proto = A.build_protocol_config(cfg)
    assert (proto.paraphrase_items, proto.ppl_pooling, proto.p_nat_unit, proto.h1_fluency_source) == ("same_as_test_std", "pooled", "prompt", "off_topic")
    assert (proto.h1_collapse_rule, proto.collapse_nll_scope, proto.h3_win_needs_positive_para_lift) == ("excess_over_base", "completion", True)
    assert proto.steering_fit_tokens == "content" and proto.seeds == A.build_protocol_config(ten).seeds
    assert cfg["suite_b2"]["h5_acc_basis"] == "gain_above_unedited" and cfg["suite_b2"]["shared_audit_rules"] is True
    folders = ("suite_a_output_dir", "suite_b_output_dir", "suite_a_checkpoints_dir")
    assert all("corrected" in cfg["experiment"][k] and cfg["experiment"][k] != ten["experiment"][k] for k in folders)


def test_paraphrase_items_reword_the_standard_test_items() -> None:
    old = BS.build_suite_a_dataset(use_wikitext=False)
    new = BS.build_suite_a_dataset(use_wikitext=False, paraphrase_items="same_as_test_std")
    for s in BS.SKILL_NAMES:
        assert [i.continuation for i in new.test_para[s]] == [i.continuation for i in new.test_std[s]]
        assert [i.prompt for i in new.test_para[s]] != [i.prompt for i in new.test_std[s]]
        assert [i.prompt for i in new.test_std[s]] == [i.prompt for i in old.test_std[s]]
    assert BS.verify_zero_leakage(new, strict=True)["total_overlap"] == 0


def test_leakage_report_counts_independent_items_and_shared_continuations() -> None:
    ds = BS.build_suite_a_dataset(use_wikitext=False)
    rep = BS.verify_zero_leakage(ds, suite_b2=BS.build_suite_b2_stream(ds))
    assert rep["suite_a_shared_continuations"] == {}
    assert set(rep["independent_test_items"].values()) == {(32, 16)}


def test_off_topic_fluency_and_pooled_perplexity() -> None:
    assert A.pooled_ppl_ratio([(2.0, 3.0, 8), (2.0, 1.0, 8)]) == pytest.approx(1.0)
    assert A.pooled_ppl_ratio([(2.0, 3.0, 24), (2.0, 1.0, 8)]) == pytest.approx(math.exp(0.5))


def test_prompt_level_p_nat_sees_one_collapsed_prompt() -> None:
    logits = torch.zeros(8, 4, 50)
    tgt = torch.zeros(8, 4, dtype=torch.long)
    logits[0, :, 1] = 40.0  # one prompt predicts another token with certainty: NLL far above the band
    logits[1:, :, 0] = 3.2
    pv = torch.ones(8, 4, dtype=torch.bool)
    mean_nll = float(-torch.log_softmax(logits, -1)[..., 0].mean())
    assert A._pack_p_nat(logits[1:], pv[1:], float(-torch.log_softmax(logits[1:], -1)[..., 0].mean())) <= A.P_NAT_ZERO_TOL
    assert A.prompt_p_nat(logits, tgt, pv) > A.P_NAT_ZERO_TOL
    assert math.isfinite(mean_nll)


def test_collapse_and_paraphrase_rules_beside_the_registered_ones() -> None:
    kw = dict(cross_family_p_one={"a": 0.01}, pooled_collapse_rate={"a": 0.40})
    base = {"a": 0.50}
    old = A.score_p3_h1([0.6] * 5, [0.1] * 5, base_collapse_rate=base, **kw)
    assert not old["verdict"].startswith("GO") and old["checks"]["base_collapse_rate_by_auditor"] == base
    new = A.score_p3_h1([0.6] * 5, [0.1] * 5, base_collapse_rate=base, collapse_rule="excess_over_base", **kw)
    assert new["verdict"] .startswith("GO")
    h3 = dict(
        ufr_gap=[0.0] * 5, noeot_gap=[0.01] * 5, loewner_monotone=[True] * 5, bald_sep=[20.0] * 5, lag10=[0.0] * 5,
        ufr_q_reach=[0.9] * 5, direct_q_reach=[0.1] * 5, ufr_q_func=[0.9] * 5, direct_q_func=[0.1] * 5,
        ufr_utility=[0.5] * 5, direct_utility=[0.1] * 5,
    )
    assert A.score_p3_h3(**h3)["verdict"] .startswith("GO")
    strict = A.score_p3_h3(**h3, ufr_para_lift=[-0.01] * 5)
    assert not strict["verdict"].startswith("GO") and strict["checks"]["noeot_within_1p5x_count"] == 0


def test_h5_accuracy_bars_on_gains_above_the_unedited_model() -> None:
    arms = {
        B.H5_PRIMARY_ARM: H._arm(0.41, 0.05, bwt=0.0, kl=0.0, ppl=1.0), "no_adapter": H._arm(0.40, 0.0, 0.0, 0.0, 1.0),
        **dict.fromkeys(B.H5_COMPARATORS, H._arm(0.44, 0.3)),
    }
    kw: dict[str, Any] = dict(me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=H.CELL)
    raw, gain = B.score_p3_h5(arms, **kw), B.score_p3_h5(arms, acc_basis="gain_above_unedited", **kw)
    assert raw["checks"]["per_seed_conjunction_ge_need"] and not gain["checks"]["per_seed_conjunction_ge_need"]
    assert gain["kills"]["acc_below_80pct_of_loreft_or_olora"] and not raw["kills"]["acc_below_80pct_of_loreft_or_olora"]
    with pytest.raises(ValueError, match="no_adapter"):
        B.score_p3_h5({k: v for k, v in arms.items() if k != "no_adapter"}, acc_basis="gain_above_unedited", **kw)


def test_base_log_probs_passed_in_change_no_bit() -> None:
    gen = torch.Generator().manual_seed(0)
    base, graft = torch.randn(3, 4, 11, generator=gen), torch.randn(3, 4, 11, generator=gen)
    tgt, pv = torch.randint(0, 11, (3, 4), generator=gen), torch.ones(3, 4, dtype=torch.bool)
    lps = (torch.log_softmax(base, -1), torch.log_softmax(graft, -1))
    a, b = BS.compute_continuation_metrics(base, graft, tgt, pv), BS.compute_continuation_metrics(base, graft, tgt, pv, log_probs=lps)
    assert torch.equal(a.pop("per_prompt_lift"), b.pop("per_prompt_lift")) and a == b


def test_rows_that_the_graft_leaves_unchanged_take_the_base_logits() -> None:
    hidden = torch.arange(24.0).reshape(4, 3, 2)
    new = hidden.clone()
    new[2] += 1.0
    base = torch.zeros(4, 2, 5)
    calls: list[list[int]] = []

    def forward(h: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        calls.append(rows.tolist())
        return torch.ones(h.shape[0], 2, 5)

    out = B.forward_changed_rows(forward, new, hidden, base)
    assert calls == [[2]] and torch.equal(out[2], torch.ones(2, 5)) and torch.equal(out[[0, 1, 3]], base[[0, 1, 3]])
    assert torch.equal(B.forward_changed_rows(forward, hidden, hidden, base), base) and len(calls) == 1


def test_cache_prefix_takes_the_float32_head_and_ignores_autocast() -> None:
    runner = H._tiny(H.G2).runner
    items = runner.tokenize_prompts(["a b c d", "e f g"], max_length=8, padding_side="right")
    cached = runner.cache_prefix(items[0], items[1], content_mask=items[2], fp32_head=True)
    direct = runner.forward_tail(cached.hidden_at_hook, cached, fp32_head=True).logits
    assert torch.equal(cached.base_logits, direct.float())
    hidden = cached.hidden_at_hook
    plain = runner.project_logits(hidden, fp32_head=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        inside = runner.project_logits(hidden, fp32_head=True)
    assert inside.dtype == torch.float32 and torch.equal(inside, plain)


@pytest.mark.parametrize("name", [H.G2, H.G3])
def test_suite_b_scripts_read_the_new_keys_and_default_to_the_registered_rules(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    mod = H._load_script(name)
    m = "gemma2_2b" if name == H.G2 else "gemma3_1b"
    for cfg, want in ((f"p3_{m}_full.yaml", ("raw", False)), (f"p3_{m}_corrected.yaml", ("gain_above_unedited", True))):
        monkeypatch.setattr(sys, "argv", ["prog", "--config", str(CONFIGS / cfg)])
        args = mod.parse_args()
        assert (args.h5_acc_basis, args.shared_audit_rules) == want
        if name == H.G3:
            assert args.b1_reuse_unchanged_rows is False


def test_b1_of_gemma3_is_the_same_on_a_tiny_model_with_unchanged_rows_skipped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Rows that are skipped take the base logits; the other rows form a smaller batch, hence the tolerance."""
    tiny = H._tiny(H.G3)
    base = tiny.mod.SafeTailEvaluator.__init__

    def run(reuse: bool) -> dict[str, Any]:
        def init(self: Any, *a: Any, **k: Any) -> None:
            base(self, *a, **k)
            self.reuse_unchanged_rows = reuse

        monkeypatch.setattr(tiny.mod.SafeTailEvaluator, "__init__", init)
        torch.manual_seed(0)
        return tiny.b1(monkeypatch, tmp_path, curve_every=1, steps=2)

    plain, skipped = run(False), run(True)
    assert plain.keys() == skipped.keys()
    for key, rec in plain.items():
        for field, value in rec.items():
            if field != "wall_time_s" and isinstance(value, float):
                assert skipped[key][field] == pytest.approx(value, rel=1e-5, abs=1e-6, nan_ok=True), (key, field)


@pytest.mark.parametrize("name, tag", [("run_p3_suite_b_gemma2", "gemma2_2b"), ("run_p3_suite_b_gemma3", "gemma3_1b")])
def test_suite_b_takes_the_paraphrase_items_of_suite_a(name: str, tag: str) -> None:
    import importlib
    import sys

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    script = importlib.import_module(name)
    for suffix, want in (("", "disjoint"), ("_corrected", "same_as_test_std")):
        args = script.parse_args(["--config", str(root / "configs" / f"p3_{tag}{suffix}.yaml")])
        assert args.paraphrase_items == want
        if tag == "gemma2_2b":
            comps = script.compute_run_fingerprint("b2", 42, args)["components"]
            assert comps.get("paraphrase_items", "disjoint") == want and ("paraphrase_items" in comps) is (suffix != "")
