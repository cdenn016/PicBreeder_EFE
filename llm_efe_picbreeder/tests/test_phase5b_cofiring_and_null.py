"""Phase 5B: co-firing against the independence expectation, and null passages set aside before the positives."""

from __future__ import annotations

import importlib.util
import itertools
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Sequence

import pytest
import torch
import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]


def _load_script(stem: str) -> ModuleType:
    name = f"_cofiring_null_{stem}"
    spec = importlib.util.spec_from_file_location(name, PKG_ROOT / "scripts" / f"{stem}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def phase5b() -> ModuleType:
    return _load_script("run_phase5b_tier2_and_horizon")


@pytest.fixture(scope="module")
def replot() -> ModuleType:
    return _load_script("replot_paper2_figures")


def _independent_features() -> torch.Tensor:
    """24 texts, one per cell of a 2x3x4 grid: three features with rates 1/2, 1/3, 1/4, exactly independent."""
    return torch.tensor([[a == 0, b == 0, c == 0] for a, b, c in itertools.product(range(2), range(3), range(4))])


# --- Co-firing --------------------------------------------------------------------------------------


def test_independent_features_have_ratio_one(phase5b: ModuleType) -> None:
    active = _independent_features()
    st = phase5b._pairwise_cofiring_stats(active)
    assert phase5b._containment_over_independence(st) == pytest.approx(1.0)
    # The mean firing rate is not the reference: independent features of unequal rates exceed it.
    assert st["asym_containment_mean"] / float(active.float().mean()) == pytest.approx((4 / 9) / (13 / 36))


def test_co_firing_above_chance_and_silent_features(phase5b: ModuleType) -> None:
    pair = torch.tensor([[1, 1], [1, 1], [0, 0], [0, 0]]).bool()
    st = phase5b._pairwise_cofiring_stats(pair)
    assert phase5b._containment_over_independence(st) == pytest.approx(2.0)
    silent = torch.tensor([[1, 0], [0, 0]]).bool()
    assert phase5b._containment_over_independence(phase5b._pairwise_cofiring_stats(silent)) is None


def test_firing_counts_are_stored(phase5b: ModuleType) -> None:
    s_pos = torch.zeros((24, 5))
    s_pos[:, [0, 2, 4]] = _independent_features().float()
    out = phase5b.compute_absorption_and_redundancy_metrics(
        sae=SimpleNamespace(W_dec=None),
        clean_bank=SimpleNamespace(),
        discovered_cidxs=[4, 0, 2],
        evolved_s_pos=s_pos,
        niche_top1_z_white=torch.eye(3),
        val_s_pos=s_pos[:6],
    )
    counts = out["firing_counts"]
    assert counts["concept_indices"] == [0, 2, 4] and counts["num_elites"] == 24 and counts["evolved"] == [12, 8, 6]
    assert counts["num_val_passages"] == 6 and counts["val"] == [6, 4, 2]
    # The stored counts are enough to recompute the expectation.
    n = counts["num_elites"]
    expected = sum(max(a, b) / n for a, b in itertools.combinations(counts["evolved"], 2)) / 3
    assert out["evolved_asym_containment_independence"] == pytest.approx(expected)
    assert out["evolved_containment_over_independence"] == pytest.approx(1.0)


def test_statistics_leave_out_the_ratio_for_runs_that_lack_it(phase5b: ModuleType) -> None:
    key = "evolved_containment_over_independence"

    def runs(value: float | None) -> dict[int, dict[str, Any]]:
        return {s: {"metrics": {"mean_nll": 3.0} | ({} if value is None else {key: value + s})} for s in (0, 1)}

    arms, paired = phase5b.compute_5seed_statistics({"a": runs(1.0), "b": runs(None), "c": runs(1.5)}, (0, 1), [("a", "b"), ("a", "c")])
    assert arms["a"][key]["mean"] == pytest.approx(1.5) and key not in arms["b"]
    assert key not in paired["a__vs__b"]
    assert paired["a__vs__c"][key]["diff_mean"] == pytest.approx(-0.5)


def test_figure_divides_by_the_expectation_when_it_is_stored(replot: ModuleType) -> None:
    def run(**extra: float) -> dict[str, Any]:
        metrics = {"evolved_active_niches_per_elite": 1.0, "evolved_asym_containment_mean": 0.6, **extra}
        return {"metrics": metrics, "discovered_v5_concept_indices": [1, 2]}

    ratios, over_independence = replot.containment_ratios({"m": [run()], "j": [run(evolved_containment_over_independence=1.1)]})
    assert not over_independence and ratios == {"m": [pytest.approx(1.2)], "j": [pytest.approx(1.2)]}
    ratios, over_independence = replot.containment_ratios({"m": [run(evolved_containment_over_independence=1.05)]})
    assert over_independence and ratios == {"m": [1.05]}


# --- Null passages ----------------------------------------------------------------------------------


@pytest.fixture()
def corpus(monkeypatch: pytest.MonkeyPatch) -> None:
    import datasets

    rng = random.Random(0)
    rows = [{"text": "".join(rng.choice("abcdefghijklmnop ") for _ in range(120)) + "end"} for _ in range(400)]
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: rows)


def test_reserved_null_leaves_the_other_passages_unchanged(phase5b: ModuleType, corpus: None) -> None:
    ref0, val0, null0 = phase5b.load_cross_family_corpus(100, 0, n_val=40)
    ref, val, null = phase5b.load_cross_family_corpus(100, 50, n_val=40)
    assert (ref, val) == (ref0, val0) and null0 == []
    assert (ref0, val0) == phase5b.load_reference_corpus(n_ref=100, n_val=40)[:2]
    assert len(null) == 50 and not set(null) & set(ref + val)


def test_null_set_does_not_shrink_with_the_positives(phase5b: ModuleType) -> None:
    ref = [f"passage {i}" for i in range(60)]
    reserved = [f"null {i}" for i in range(40)]
    for n_used in (0, 50, 60):
        refs = {"c": ref[:n_used]}
        assert phase5b.select_null_passages(ref, set(range(n_used)), refs, reserved) == reserved
        assert len(phase5b.select_null_passages(ref, set(range(n_used)), refs, [])) == 60 - n_used  # registered


def test_whitener_is_fitted_on_a_small_null_set(phase5b: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    def encode(model: Any, tok: Any, texts: Sequence[str], **_: Any) -> torch.Tensor:
        return torch.stack([torch.randn(16, generator=torch.Generator().manual_seed(sum(map(ord, t)) * 31 + len(t))) for t in texts])

    stub = SimpleNamespace(pad_token_id=0, eos_token="", eval=lambda: None)
    monkeypatch.setattr(phase5b, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: stub))
    monkeypatch.setattr(phase5b, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=lambda *a, **k: stub))
    monkeypatch.setattr(phase5b, "_encode_generic_hf_residuals", encode)
    # Half of 20 null passages fit the whitener: 10 passages cannot determine 4 + 8 directions.
    out = phase5b.evaluate_cross_family_models(
        {"c0": ["alpha", "beta", "gamma"], "c1": ["delta", "epsilon", "zeta"]},
        {"arm": [("c0", "alpha beta"), ("c1", "delta zeta")]},
        [f"null passage {i}" for i in range(20)],
        [{"name": "stub", "model_id": "stub", "hook_layer": 0}],
    )
    assert out["num_null_passages"] == 20 and out["models"]["stub"]["arms"]["arm"]["num_elites"] == 2


def test_configuration_reserves_the_null_passages() -> None:
    def load(name: str) -> dict[str, Any]:
        return yaml.safe_load((PKG_ROOT / "configs" / name).read_text(encoding="utf-8"))

    new, base = load("phase5b_tier2_and_horizon_reserved_null.yaml"), load("phase5b_tier2_and_horizon.yaml")
    # The whitener needs 133 passages in the half of the null set it is fitted on.
    assert new["audit"].pop("cross_family_null_n") // 2 >= 133
    assert new["audit"].pop("cross_family_zscore_null") == "heldout"
    assert new["experiment"].pop("output_dir") != base["experiment"].pop("output_dir")
    new["experiment"].pop("name"), base["experiment"].pop("name")
    for part in ("exp_a_horizon", "exp_b_tier2"):
        assert new[part]["evolution"].pop("rebase_unimproved_bursts") is False
        assert new[part]["evolution"].pop("rescore_frontier_from_mean") is False
        assert new[part]["evolution"].pop("register_burst_feedback") is True
    assert new["mutator"].pop("retry_own_request") is True
    assert new == base
