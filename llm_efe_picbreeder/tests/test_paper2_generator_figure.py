"""Tests of the figure that compares the generators of Paper 2 and of the folders that the figures read."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import pytest
import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "scripts"))

import replot_paper2_figures as figs  # noqa: E402

ARMS = [key for key, _ in figs.GENERATORS]


def _write_runs(folder: Path, niches: dict[str, Sequence[int]]) -> None:
    """One run file per arm and seed, with the Top-8 margin 0.1 * (seed index + 1), and the audits that the lower panels read."""
    folder.mkdir()
    for arm in ARMS:
        for i, seed in enumerate(figs.SEEDS):
            metrics = {"eval_mean_nll": 4.0, "valid_niches_v5_tight42": 3, "valid_niches_v5_loose65": 5, "num_archive_niches_raw": niches[arm][i], "top8_u_detail_v5_raw": 0.1 * (i + 1)}
            (folder / f"{arm}_seed{seed}.json").write_text(json.dumps({"metrics": metrics}), encoding="utf-8")
    extra = {"artifact_offdiag_unrel_mean": 0.01, "library_other_niche_drift_mean": 0.0}
    steps = [{"delta_target": 0.5, "delta_unrel_mean": 0.02, "extra": extra}]
    methods = ("track2_concept_dag", "continual_lora_sft", "gcg_discrete_swap", "direct_objective_evolution")
    scored = {arm: {"per_concept_summary": {"c0": {"auroc": 0.8}}} for arm in ("llm_mut_cascading_efe", "madlibs_loose_ref")}
    audits = {"continual_edit": {"per_seed": {str(s): {m: {"steps": steps} for m in methods} for s in figs.SEEDS}},
              "cross_family": {"models": {m: {"arms": scored} for m in ("pythia-160m", "gpt2-small")}}}
    (folder / "phase5_audits.json").write_text(json.dumps(audits), encoding="utf-8")


def _margin_panel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, niches: dict[str, Sequence[int]]) -> tuple[list[list[float]], dict[float, str]]:
    """Points of every arm drawn in the panel of the Top-8 margin, and its notes by position."""
    _write_runs(tmp_path / "runs", niches)
    drawn: list[Any] = []
    close: Callable[..., None] = figs.plt.close
    monkeypatch.setattr(figs.plt, "close", drawn.append)
    assert figs.plot_generators(tmp_path / "runs", tmp_path / "figure.png").exists()
    ax = drawn[0].axes[2]
    assert ax.get_title(loc="left") == "C. Top-8 margin"
    points = [[round(float(y), 6) for _, y in c.get_offsets()] for c in ax.collections]
    notes = {t.get_position()[0]: t.get_text() for t in ax.texts}
    close(drawn[0])
    return points, notes


def test_the_margin_is_drawn_for_the_seeds_with_an_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    niches = {arm: (9, 9, 9, 9, 9) for arm in ARMS} | {"madlibs_tight_nll": (2, 0, 13, 3, 3)}
    points, notes = _margin_panel(tmp_path, monkeypatch, niches)
    full = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert points == [full, [0.1, 0.3, 0.4, 0.5], full, full]
    assert notes == {1: "4 of 5\nseeds"}


def test_an_arm_without_any_archive_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    points, notes = _margin_panel(tmp_path, monkeypatch, {arm: (9,) * 5 for arm in ARMS} | {"madlibs_tight_nll": (0,) * 5})
    assert len(points) == 3 and notes == {1: "archive\nempty"}


def test_the_figures_read_the_folders_of_the_corrected_configurations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    configs = {
        "observers": ["phase2_observer_ablation_corrected"], "scores": ["phase3_sae_eot_ablation_corrected"], "generators": ["phase3b_templates_corrected"],
        "scaleup": ["phase3b_deepity_cure_l8", "phase5b_tier2_and_horizon_l8"], "programs": ["phase6_track2b_dsl_full_input", "phase6_track2b_dsl_random_full_budget"],
        "track3": ["phase7_shared_bridge_equal_learning"],
    }
    read: dict[str, list[str]] = {}

    def record(name: str) -> Callable[..., Path]:
        def draw(*paths: Any) -> Path:
            read[name] = [f.parent.name for f in paths if f.suffix != ".png"]
            return next(f for f in paths if f.suffix == ".png")
        return draw

    monkeypatch.setattr(figs, "load_track3", lambda folder: folder)
    for name in configs:
        monkeypatch.setattr(figs, f"plot_{name}", record(name))
    figs.main(["--only", "observers", "scores", "generators", "scaleup", "track2b", "track3", "--output-dir", str(tmp_path)])
    folders = {n: [Path(yaml.safe_load((PKG_ROOT / "configs" / f"{c}.yaml").read_text(encoding="utf-8"))["experiment"]["output_dir"]).name for c in cs] for n, cs in configs.items()}
    folders["generators"].append("token_swap_pools")  # drawn by a script without a configuration file
    assert read == folders


def test_token_swaps_are_averaged_over_the_pools_and_every_seed_needs_the_same_ones(tmp_path: Path) -> None:
    def audits() -> dict[str, Any]:
        return {"continual_edit": {"per_seed": {str(s): {"gcg_discrete_swap": {"steps": [{"delta_target": 9.0, "delta_unrel_mean": 9.0}]}} for s in figs.SEEDS}}}

    for pool, gain in ((1, 0.2), (42, 0.4)):
        for seed in figs.SEEDS:
            steps = [{"delta_target": gain, "delta_unrel_mean": gain / 10}]
            (tmp_path / f"pool{pool:03d}_seed{seed}.json").write_text(json.dumps({"method": {"steps": steps}}), encoding="utf-8")
    for record in figs.average_token_pools(audits(), tmp_path)["continual_edit"]["per_seed"].values():
        assert record["gcg_discrete_swap"]["steps"] == [{"delta_target": pytest.approx(0.3), "delta_unrel_mean": pytest.approx(0.03)}]
    (tmp_path / f"pool042_seed{figs.SEEDS[0]}.json").unlink()
    with pytest.raises(ValueError, match="different pools"):
        figs.average_token_pools(audits(), tmp_path)
