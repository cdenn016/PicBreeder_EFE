"""Forced choice among the 64 names (protocol 1): critic, statistics, matching, spacing, decision rule, dry run.

Every encoder here is a random projection to eight dimensions and every archive is synthetic; no model is loaded.
"""

from __future__ import annotations

import gzip
import importlib.util
import itertools
import json
import math
import random
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.config import CPPNConfig, load_config
from efe_picbreeder.cppn import Genome, InnovationTracker, create_initial_genome
from efe_picbreeder.cppn.genome import NodeGene, NodeKind
from efe_picbreeder.cppn.selection import boltzmann_select
from efe_picbreeder.diagnostics.heldout_critic import HeldOutDetailCritic
from efe_picbreeder.encoder import PixelEncoder
from efe_picbreeder.encoder.base import BaseEncoder, EncodedBatch
from efe_picbreeder.engine.branching_archive import NicheEntry
from efe_picbreeder.engine.exaptation import DetailAwareEoTCritic
from efe_picbreeder.observer import RandomObserver
from efe_picbreeder.observer.clone_bar import ELITISM_CLONE_FLAG, CloneBarredObserver
from efe_picbreeder.observer.semantic_efe import CONCRETE_CONCEPT_LABELS_64, EoTSemanticEfeObserver
from efe_picbreeder.stats import two_sample_comparison, two_sample_permutation_pvalue, welch_interval

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fc = _load("score_names_forced_choice")


class TinyEncoder(BaseEncoder):
    """Fixed random projection of a 4 x 4 thumbnail to eight dimensions."""

    def __init__(self, seed: int = 0, dim: int = 8) -> None:
        self.dim, self.device = dim, torch.device("cpu")
        self.weight = torch.randn(48, dim, generator=torch.Generator().manual_seed(seed))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize((F.adaptive_avg_pool2d(images.float(), 4).flatten(1) - 0.4) @ self.weight, dim=-1)


def tiny_text(prompts: Sequence[str]) -> torch.Tensor:
    rows = [torch.randn(8, generator=torch.Generator().manual_seed(sum(ord(c) * (i + 1) for i, c in enumerate(p)))) for p in prompts]
    return F.normalize(torch.stack(rows), dim=-1)


def tiny_critic() -> HeldOutDetailCritic:
    return HeldOutDetailCritic(TinyEncoder(1), tiny_text, model_name="tiny", view_offsets=[(0.3, -0.2), (-0.4, 0.6)])


def tiny_models() -> Any:
    observer = EoTSemanticEfeObserver(tiny_text(CONCRETE_CONCEPT_LABELS_64), tiny_text(["a", "b"]), abstract_labels=("a", "b"),
                                      dino_dim=4, clip_dim=8, num_features=4, lambda_epi=0.0)
    return fc.Models(critic=tiny_critic(), clip=TinyEncoder(2), observer=observer)


def genome_with(hidden: int, gid: int = 0) -> Genome:
    cfg = CPPNConfig(init_hidden_nodes=2)
    g = create_initial_genome(cfg, InnovationTracker(initial_node_id=7), random.Random(gid))
    g.genome_id = gid
    have = len(g.hidden_ids())
    for i in range(max(0, hidden - have)):
        g.nodes[100 + i] = NodeGene(id=100 + i, kind=NodeKind.HIDDEN, activation_id=0, bias=0.0)
    return g


# --- critic ---------------------------------------------------------------------------------------------------------

def test_margins_of_all_names_contain_the_margin_of_the_filed_name() -> None:
    critic, names = tiny_critic(), ["skull", "apple", "moth", "sun", "key"]
    images = torch.rand(4, 3, 16, 16, generator=torch.Generator().manual_seed(3))
    filed = ["moth", "skull", "key", "moth"]
    every, own = critic.score_names(images, names), critic.score_images(images, filed)
    assert every.shape == (4, 5)
    assert torch.allclose(every[torch.arange(4), [names.index(c) for c in filed]], own["heldout_margin"], atol=1e-6)


def test_score_images_is_the_former_formula() -> None:
    critic, filed = tiny_critic(), ["moth", "skull", "key"]
    images = torch.rand(3, 3, 16, 16, generator=torch.Generator().manual_seed(4))
    from efe_picbreeder.encoder.base import encode_views_at_offsets

    z = F.normalize(encode_views_at_offsets(critic.image_encoder, images, critic.view_offsets).view_embeddings.float(), dim=-1)
    pos = torch.stack([(z[i] @ critic._positive(c).T).mean(dim=-1) for i, c in enumerate(filed)])
    margins = pos - (z @ critic._neg.T).amax(dim=-1)
    out = critic.score_images(images, filed)
    assert torch.equal(out["heldout_margin"], margins.mean(dim=-1)) and torch.equal(out["heldout_margin_min"], margins.amin(dim=-1))


def test_rank_by_margin_is_rank_by_positive_term() -> None:
    critic, names = tiny_critic(), list(CONCRETE_CONCEPT_LABELS_64)
    images = torch.rand(6, 3, 16, 16, generator=torch.Generator().manual_seed(5))
    from efe_picbreeder.encoder.base import encode_views_at_offsets

    z = encode_views_at_offsets(critic.image_encoder, images, critic.view_offsets).view_embeddings  # (B, V, D)
    positive = torch.stack([(z @ critic._positive(n).T).mean(dim=(1, 2)) for n in names], dim=1)  # (B, K)
    margins = critic.score_names(images, names)
    filed = [names[i] for i in (0, 5, 9, 63, 30, 2)]
    assert fc.ranks_of(margins.numpy(), filed, names) == fc.ranks_of(positive.numpy(), filed, names)


def test_ranks_and_near_names() -> None:
    names = ["butterfly", "moth", "sun"]
    margins = np.array([[0.1, 0.3, 0.2], [0.1, 0.3, 0.2], [0.5, 0.1, 0.2]])
    assert fc.ranks_of(margins, ["butterfly", "moth", "sun"], names) == [3, 1, 2]
    assert fc.first_with_near_names(margins, ["butterfly", "moth", "sun"], names) == [True, True, False]
    faces = {n for n in CONCRETE_CONCEPT_LABELS_64 if n.endswith("face")}
    assert set(fc.NEAR_NAMES[1]) == faces and len(faces) == 7
    assert set(fc.NEAR_NAMES[0]) == {"butterfly", "moth"} and {"skull", "apple", "butterfly"} <= set(CONCRETE_CONCEPT_LABELS_64)


def test_permuted_names_is_the_mean_over_all_permutations() -> None:
    names = ["a", "b", "c", "d"]
    margins = np.random.default_rng(0).normal(size=(3, 4))
    filed = ["a", "b", "d"]
    brute = [np.mean([r <= 1 for r in fc.ranks_of(margins, list(p), names)]) for p in itertools.permutations(filed)]
    assert fc.permuted_name_share(margins, filed, names, 1) == pytest.approx(np.mean(brute))


def test_flat_pictures_use_the_threshold_of_the_archive() -> None:
    images = torch.rand(3, 3, 8, 8, generator=torch.Generator().manual_seed(1))
    images[1] = 0.5
    images[2] = 0.5 + 0.02 * (images[2] - 0.5)
    sd = fc.luminance_sd(images)
    critic = DetailAwareEoTCritic("x", torch.ones(1, 2), torch.ones(1, 2), min_brightness=0.0, min_contrast=0.05)
    assert (sd < 0.05).tolist() == (critic.compute_visibility_regularization(images) < 0).tolist() == [False, True, True]


# --- statistics -----------------------------------------------------------------------------------------------------

def test_permutation_test_on_cases_done_by_hand() -> None:
    # {1, 2} against {3, 4}: the six splits give differences -2, -1, 0, 0, 1, 2.
    assert two_sample_permutation_pvalue([1, 2], [3, 4]) == pytest.approx(2 / 6)
    assert two_sample_permutation_pvalue([0.1] * 3, [0.1] * 4) == 1.0
    # Unequal sizes: {5} against {1, 2, 3}: means differ by 3, 5/3, 1/3 and 1 in size.
    assert two_sample_permutation_pvalue([5], [1, 2, 3]) == pytest.approx(1 / 4)
    top, low = np.arange(10) + 100.0, np.arange(10) + 0.0
    assert two_sample_permutation_pvalue(top, low) == pytest.approx(2 / math.comb(20, 10))
    x, y = [0.1, 0.4, 0.2], [0.3, 0.35, 0.9]
    assert two_sample_permutation_pvalue(x, y) == two_sample_permutation_pvalue([1e-9 * v for v in x], [1e-9 * v for v in y])
    with pytest.raises(ValueError):
        two_sample_permutation_pvalue([1, float("nan")], [1, 2])


def test_permutation_test_size_and_power() -> None:
    rng = np.random.default_rng(0)
    null = [two_sample_permutation_pvalue(rng.normal(size=5), rng.normal(size=5)) for _ in range(1500)]
    effect = [two_sample_permutation_pvalue(rng.normal(3, 1, size=5), rng.normal(size=5)) for _ in range(200)]
    assert 0.03 < np.mean(np.array(null) <= 0.05) < 0.065
    assert np.mean(np.array(effect) <= 0.05) > 0.9


def test_welch_interval_matches_scipy_and_covers() -> None:
    from scipy import stats as sps

    rng = np.random.default_rng(1)
    a, b = rng.normal(1, 1, 10), rng.normal(0, 3, 7)
    ci = sps.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
    assert welch_interval(a, b) == pytest.approx((ci.low, ci.high))
    assert welch_interval([1, 1], [0, 0]) == (1.0, 1.0)
    cover = [lo <= 0.5 <= hi for lo, hi in (welch_interval(rng.normal(0.5, 1, 10), rng.normal(0, 0.5, 10)) for _ in range(2000))]
    assert 0.935 < np.mean(cover) < 0.965
    out = two_sample_comparison(a, b)
    assert out["mean_diff"] == pytest.approx(a.mean() - b.mean()) and out["ci_method"] == "welch_t"


def test_interval_over_runs_and_names() -> None:
    rng = np.random.default_rng(2)
    n_a, n_b = np.full((10, 64), 2.0), np.full((10, 64), 6.0)
    same = fc.runs_and_names_interval(rng.binomial(2, 0.1, n_a.shape), n_a, rng.binomial(6, 0.1, n_b.shape), n_b, draws=2000, seed=1)
    apart = fc.runs_and_names_interval(rng.binomial(2, 0.4, n_a.shape), n_a, rng.binomial(6, 0.1, n_b.shape), n_b, draws=2000, seed=1)
    assert same["ci_low"] < 0 < same["ci_high"] and 0.2 < apart["ci_low"] < 0.3 < apart["ci_high"] < 0.4
    # When every hit sits on eight names, resampling names widens the interval over that of runs alone.
    hits = np.zeros((10, 64)); hits[:, :8] = 2.0
    wide = fc.runs_and_names_interval(hits, n_a, np.zeros_like(n_b), n_b, draws=2000, seed=1)
    assert wide["ci_high"] - wide["ci_low"] > 0.1 and wide["draws_dropped"] == 0


@pytest.mark.parametrize("lo, hi, verdict", [(0.05, 0.2, "supported"), (-0.05, 0.05, "refuted"), (0.01, 0.09, "refuted"),
                                             (-0.01, 0.2, "undecided"), (0.0, 0.1, "undecided")])
def test_decision_rule(lo: float, hi: float, verdict: str) -> None:
    assert fc.decide(lo, hi) == verdict


# --- matching and spacing -------------------------------------------------------------------------------------------

def test_matching_by_size_without_replacement_and_with_widening() -> None:
    leaders, pool = [5, 5, 20], [4, 5, 6, 6, 5, 4, 9, 9, 24, 25, 26]
    m = fc.match_by_size(leaders, pool, seed=1)
    picks = [i for row in m for i in row["picks"]]
    assert len(picks) == len(set(picks)) == 9
    assert [row["tolerance"] for row in m] == [1, 1, 6]
    assert all(abs(pool[i] - h) <= row["tolerance"] for h, row in zip(leaders, m) for i in row["picks"])
    assert m == fc.match_by_size(leaders, pool, seed=1)
    with pytest.raises(ValueError, match="fewer than"):
        fc.match_by_size([5, 5], [5] * 5, seed=1)


def test_spacing_is_that_of_the_text_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    text = _load("recompute_text_numbers_2026_12_22")
    seeds = (*text.SEEDS, 2027, 3141, 4243, 5501, 6067)
    values: dict[tuple[str, int], float] = {}
    for a, arm in enumerate(("uniform_random", "rff_blr", "knn_k15", "rnd_replay", "rnd_no_replay", "pixel_surprisal")):
        for s in seeds:
            z = F.normalize(torch.randn(12, 5, generator=torch.Generator().manual_seed(100 * a + s)), dim=1)
            z = torch.cat([z, z[:3]])  # three copies
            run = (f"uniform_random_barred_10seed/runs/uniform_random_barred_seed{s}" if arm == "uniform_random"
                   else f"knn_clone_control_10seed/runs/{arm}_clones_barred_seed{s}")
            folder = tmp_path / run / "checkpoints"
            folder.mkdir(parents=True)
            archive = {"archive_embeddings": z, "archive_gens": list(range(15))}
            if arm == "pixel_surprisal":  # its checkpoint holds pixels, and the winners were encoded again
                torch.save(archive, tmp_path / run / "uniform_dinov2_archive.pt")
                archive = {**archive, "archive_embeddings": torch.ones(15, 9)}
            torch.save(archive, folder / "gen_0199.pt")
            values[arm, s] = fc.log_spacing(z, 7)
    monkeypatch.setattr(text, "P1", tmp_path)
    text.selectors_against_chance(num_winners=7)
    printed = capsys.readouterr().out
    for arm in ("rff_blr", "pixel_surprisal"):
        ratio = math.exp(np.mean([values[arm, s] - values["uniform_random", s] for s in seeds]))
        assert f"{arm}: {ratio:.2f} [" in printed
    with pytest.raises(ValueError, match="distinct"):
        fc.log_spacing(z, 13)


# --- the new arm ----------------------------------------------------------------------------------------------------

def test_beta_zero_with_barred_copies_is_a_uniform_draw_among_the_others() -> None:
    cfg = load_config(ROOT / "configs" / "uniform_random_barred_dinov2.yaml")
    assert cfg.selection.mode == "boltzmann" and cfg.selection.beta == 0.0 and not cfg.selection.adaptive_beta
    cfg.selection.num_parents = 3
    population = [genome_with(2, i) for i in range(8)]
    for g in population[:2]:
        setattr(g, ELITISM_CLONE_FLAG, True)
    scores = CloneBarredObserver(RandomObserver(), lambda: population).score(EncodedBatch(torch.randn(8, 4))).score
    gen, counts, n = torch.Generator().manual_seed(0), np.zeros(8), 6000
    for _ in range(n):
        sel = boltzmann_select(scores, cfg.selection, generator=gen)
        assert len(set(sel.parent_indices)) == 3
        counts[sel.parent_indices] += 1
    assert counts[:2].sum() == 0 and np.allclose(counts[2:] / n, 0.5, atol=0.03)
    assert torch.allclose(sel.probabilities, torch.tensor([0.0, 0.0] + [1 / 6] * 6))
    cfg.selection.mode = "uniform"  # the stored control: copies can be drawn in spite of the bar
    drawn = [set(boltzmann_select(scores, cfg.selection, generator=gen).parent_indices) & {0, 1} for _ in range(50)]
    assert any(drawn)


def test_config_differs_from_the_stored_control_in_the_selection_only() -> None:
    old, new = (load_config(ROOT / "configs" / f"{n}.yaml").to_dict() for n in ("uniform_random_dinov2", "uniform_random_barred_dinov2"))
    assert {k for k in old if old[k] != new[k]} == {"selection", "diagnostics"}
    assert {k for k in old["selection"] if old["selection"][k] != new["selection"][k]} == {"mode", "beta"}


def test_new_arm_runs_on_a_stand_in_and_selects_no_copy(tmp_path: Path) -> None:
    shift = _load("run_shift_penalty_control")
    s = shift.run_one(shift.ARMS["uniform_random_barred"], 3, PixelEncoder(target_size=2, normalize=True), tmp_path, pop_size=8,
                      num_parents=3, generations=4, render_size=8, resume=False, aa_chunk_size=4)
    assert s["clone_winners_total"] == 0 and s["clones_in_population_total"] == 6 and s["winner_genomes_stored"] == 12
    assert s["config"]["selection"]["beta"] == 0.0 and s["config"]["observer"]["kind"] == "random"


# --- the script on a synthetic tree ----------------------------------------------------------------------------------

SEEDS = (1, 2)


def _tree(root: Path, seeds: Sequence[int] = SEEDS) -> list[str]:
    """Runs of stored archives, random-parent runs, spacing runs and Picbreeder units; returns the arguments."""
    config = {"cppn": {"render_size": 16, "color_mode": "hsv", "activations": CPPNConfig().activations},
              "encoder": {"model_name": "dino+tiny-b32", "jitter_views": 1, "jitter_max_shift_px": 1.0},
              "observer": {"tau": 20.0, "gamma_amb": 50.0}, "cascading": {"burst_min_contrast": 0.05}}
    names = ["sun", "moth", "key"]
    critic, per_seed = tiny_critic(), {}
    from efe_picbreeder.cppn import CPPNRenderer

    renderer = CPPNRenderer(CPPNConfig(render_size=16, color_mode="hsv"), device="cpu")
    for s in seeds:
        per_seed[str(s)] = {}
        for a, arm in enumerate(fc.ARMS):
            folder = root / "cascading" / f"seed_{s}" / arm
            (folder / "checkpoints").mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
            genomes = [genome_with(2 + i, 10 * s + 3 * a + i) for i in range(3)]
            niches = {n: [NicheEntry(g, n, 0.1, 0.0, 0.0, 0).to_dict()] for n, g in zip(names, genomes)}
            torch.save({"archive": {"niches": niches}}, folder / "checkpoints" / "gen_0001.pt")
            order = sorted(names)
            m = critic.score_images(renderer.render_batch([genomes[names.index(n)] for n in order]), order)["heldout_margin"]
            per_seed[str(s)][arm] = {"num_niches": 3, "num_niches_heldout_positive": int((m > 0).sum()),
                                     "per_niche": [{"concept_label": n, "heldout_margin": float(v)} for n, v in zip(order, m)]}
    (root / "heldout").mkdir()
    (root / "heldout" / "summary.json").write_text(json.dumps({"per_seed": per_seed}), encoding="utf-8")

    def _run(folder: Path, seed: int, winners: bool) -> None:
        (folder / "checkpoints").mkdir(parents=True)
        z = F.normalize(torch.randn(20, 6, generator=torch.Generator().manual_seed(seed)), dim=1)
        torch.save({"archive_embeddings": z}, folder / "checkpoints" / "gen_0199.pt")
        cfg = {"selection": {"mode": "boltzmann", "beta": 0.0}, "cppn": {"activations": CPPNConfig().activations}}
        (folder / "run_summary.json").write_text(json.dumps(
            {"clones_barred": True, "clone_winners_total": 0, "clones_in_population_total": 5, "generations": 200, "pop_size": 48,
             "num_parents": 12, "winner_genomes_stored": 20, "config": cfg}), encoding="utf-8")
        if winners:
            with gzip.open(folder / "winner_genomes.json.gz", "wt", encoding="utf-8") as fh:
                json.dump([{**genome_with(2 + i % 4, 1000 * seed + i).to_dict(), "gen": i} for i in range(20)], fh)

    for s in seeds:
        _run(root / "random" / "runs" / f"uniform_random_barred_seed{s}", s, True)
        _run(root / "rff" / "runs" / f"rff_blr_clones_barred_seed{s}", 50 + s, False)
    _run(root / "random" / "runs" / "rff_blr_reference_seed42", 9, False)
    _run(root / "reference" / "runs" / "rff_blr_reference_seed42", 9, False)
    for i, n in enumerate(fc.RELEASED):
        folder = root / "picbreeder" / "units" / n
        folder.mkdir(parents=True)
        (folder / "picbreeder_levels.json").write_text(json.dumps({"cell": "picbreeder", "genome": genome_with(3, i).to_dict()}), encoding="utf-8")
        for d in range(60):
            (folder / f"r2_{d:04d}.json").write_text(json.dumps({"cell": "r2", "genome": genome_with(3, 100 * i + d).to_dict()}), encoding="utf-8")
    return ["--seeds", *map(str, seeds), "--run-dir", str(root / "cascading"), "--stored-heldout", str(root / "heldout" / "summary.json"),
            "--random-dir", str(root / "random"), "--rff-dir", str(root / "rff"), "--reference-dir", str(root / "reference"),
            "--picbreeder-dir", str(root / "picbreeder"), "--output-dir", str(root / "out"), "--num-winners", "15"]


@pytest.fixture()
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[str]]:
    monkeypatch.setattr(fc, "RENDER_SIZE", 16)
    monkeypatch.setattr(fc, "BOOTSTRAP_DRAWS", 200)
    return tmp_path, _tree(tmp_path)


def _no_models(settings: dict[str, Any]) -> Any:
    raise AssertionError("a model was loaded")


def test_dry_run_counts_units_and_loads_nothing(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root, args = tree
    monkeypatch.setattr(fc, "load_models", _no_models)
    fc.main([*args, "--dry-run"])
    out = capsys.readouterr().out
    assert "12 units, 219 pictures" in out and "READY: yes" in out and not (root / "out").exists()  # 3 * 2 * 3 + 18 + 3 + 180
    (root / "random" / "runs" / "uniform_random_barred_seed2" / "winner_genomes.json.gz").unlink()
    fc.main([*args, "--dry-run"])
    out = capsys.readouterr().out
    assert "READY: no" in out and "missing" in out
    with pytest.raises(SystemExit, match="missing"):
        fc.main(args)


def test_full_pass_resume_and_order_of_the_report(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root, args = tree
    monkeypatch.setattr(fc, "load_models", lambda settings: tiny_models())
    fc.main(args)
    out = capsys.readouterr().out
    assert out.index("CHECK 1") < out.index("CHECK 4") < out.index("PRIMARY") < out.index("VERDICT")
    assert "CHECK 1 [PASS]" in out and "CHECK 4 [PASS]" in out
    report = json.loads((root / "out" / "analysis.json").read_text(encoding="utf-8"))
    assert report["primary"]["verdict"] in ("supported", "refuted", "undecided")
    assert report["matching"]["pictures"] == 18 and report["spacing"]["n"] == 2
    assert (root / "out" / "REPORT.md").read_text(encoding="utf-8").index("Checks") < (root / "out" / "REPORT.md").read_text(encoding="utf-8").index("VERDICT")
    if not report["checks"]["2"]["pass"]:
        line = next(l for l in out.splitlines() if l.startswith("VERDICT"))
        assert "CHECK 2" in line
    with pytest.raises(SystemExit, match="--resume"):
        fc.main(args)
    # A unit with another fingerprint is computed again; the others are reused.
    unit = root / "out" / "units" / "cascading_efe_seed1.json"
    good = json.loads(unit.read_text(encoding="utf-8"))
    unit.write_text(json.dumps({**good, "fingerprint": "other"}), encoding="utf-8")
    fc.main([*args, "--resume"])
    assert "11 units reused, 1 to compute" in capsys.readouterr().out
    assert json.loads(unit.read_text(encoding="utf-8"))["fingerprint"] == good["fingerprint"]
    monkeypatch.setattr(fc, "load_models", _no_models)
    fc.main([*args, "--resume"])


def test_stored_counts_that_do_not_come_back_are_named_in_the_verdict(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root, args = tree
    monkeypatch.setattr(fc, "load_models", lambda settings: tiny_models())
    path = root / "heldout" / "summary.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    stored["per_seed"]["1"]["cascading_efe"]["num_niches_heldout_positive"] += 1
    path.write_text(json.dumps(stored), encoding="utf-8")
    fc.main(args)
    out = capsys.readouterr().out
    assert "CHECK 1 [FAIL]" in out and "CHECK 1" in next(l for l in out.splitlines() if l.startswith("VERDICT"))


@pytest.mark.parametrize("leaders, others, gate, verdict", [(0.5, 0.05, True, "supported"), (0.1, 0.1, True, "refuted"), (0.5, 0.05, False, "supported")])
def test_analysis_recovers_planted_shares(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
                                          leaders: float, others: float, gate: bool, verdict: str) -> None:
    """Ten seeds, 40 leaders and 120 unselected pictures per run; the filed name comes first with a planted probability."""
    seeds, rng = range(1, 11), np.random.default_rng(3)
    names = list(CONCRETE_CONCEPT_LABELS_64)
    args = _tree(tmp_path, seeds)

    def unit(key: str, arm: str, filed: list[str], share: float) -> dict[str, Any]:
        n = len(filed)
        margins = rng.uniform(-0.2, -0.1, size=(n, 64))
        own = [names.index(f) for f in filed]
        margins[np.arange(n), own] = np.where(np.arange(n) < round(share * n), 0.01, -0.3)
        return {"arm": arm, "filed": filed, "best_name_b32": filed, "hidden": [5] * n, "luminance_sd": [0.2] * n, "margins": margins.tolist(),
                "leader": filed, "leader_hidden": [5] * n, "tolerance": [1] * (n // 3)}

    units = {f"{a}_seed{s}": unit("", a, sorted(names[:40]), leaders + 0.025 * (s % 3 - 1)) for a in fc.ARMS for s in seeds}
    units |= {f"{fc.NULL}_seed{s}": unit("", fc.NULL, (names * 2)[:120], others + 0.025 * (s % 2)) for s in seeds}
    units |= {f"rewired_{n}": unit("", "rewired", [n] * 60, 0.0) for n in fc.RELEASED}
    units["released"] = unit("", "released", list(fc.RELEASED), 1.0 if gate else 0.0)
    path = tmp_path / "heldout" / "summary.json"
    count = {f: int((np.array(units[f]["margins"]).max(axis=1) > 0).sum()) for f in units}
    path.write_text(json.dumps({"per_seed": {str(s): {a: {
        "num_niches": 40, "num_niches_heldout_positive": count[f"{a}_seed{s}"], "per_niche": [
            {"concept_label": c, "heldout_margin": row[names.index(c)]} for c, row in zip(units[f"{a}_seed{s}"]["filed"], units[f"{a}_seed{s}"]["margins"])]}
        for a in fc.ARMS} for s in seeds}}), encoding="utf-8")
    monkeypatch.setattr(fc, "RENDER_SIZE", 16)
    monkeypatch.setattr(fc, "load_models", lambda settings: None)
    monkeypatch.setattr(fc, "score_unit", lambda u, *rest: units[u.key])
    fc.main(args)
    report = json.loads((tmp_path / "out" / "analysis.json").read_text(encoding="utf-8"))
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if l.startswith("VERDICT"))
    assert report["primary"]["verdict"] == verdict and "CHECK 1 [PASS]" in out and report["primary"]["num_splits"] == math.comb(20, 10)
    assert report["primary"]["mean_a"] == pytest.approx(leaders, abs=0.02) and ("NOT VALID" in line) == (not gate)
    assert report["checks"]["3"]["pass"] == gate


def test_guards(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    root, args = tree
    monkeypatch.setattr(fc, "load_models", _no_models)
    for folder in ("cascading", "heldout", "random/runs/new"):
        with pytest.raises(SystemExit, match="another folder"):
            fc.main([*args[:-4], "--output-dir", str(root / folder), "--dry-run"])
    with pytest.raises(SystemExit, match="8"):
        fc.main([*args, "--num-threads", "9", "--dry-run"])


def test_gate_for_the_critic() -> None:
    assert fc.critic_gate([1, 1, 3]) and fc.critic_gate([1, 2, 1]) and fc.critic_gate([1, 1, 1])
    assert not fc.critic_gate([1, 1, 4]) and not fc.critic_gate([1, 2, 2])


def test_stored_picbreeder_genomes_are_the_imported_ones() -> None:
    zips = ROOT / "data" / "external" / "kumar2025_fer_picbreeder_genomes"
    units = ROOT / "outputs" / "paper1" / "picbreeder_positive_control" / "units"
    if not zips.exists() or not units.exists():
        pytest.skip("stored Picbreeder genomes are not here")
    from efe_picbreeder.cppn.picbreeder_import import load_picbreeder_zip, picbreeder_graph_to_genome

    cfg = load_config(ROOT / fc.PICBREEDER_CONFIG).cppn
    for i, name in enumerate(fc.RELEASED):
        genome, _ = picbreeder_graph_to_genome(load_picbreeder_zip(zips / f"{name}.zip"), cfg, genome_id=i)
        stored = json.loads((units / name / "picbreeder_levels.json").read_text(encoding="utf-8"))["genome"]
        assert json.loads(json.dumps(genome.to_dict())) == stored


def test_dry_run_counts_the_widened_tolerances(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root, argv = tree
    monkeypatch.setattr(fc, "load_models", _no_models)
    fc.main([*argv, "--dry-run"])
    out = capsys.readouterr().out
    assert "tolerance widened for" in out and "largest tolerance" in out and not (root / "out").exists()


def test_other_seeds_and_other_winner_counts_are_marked(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _, argv = tree
    monkeypatch.setattr(fc, "load_models", lambda settings: tiny_models())
    fc.main(argv)
    lines = capsys.readouterr().out.splitlines()
    for start in ("PRIMARY", "Second interval", "VERDICT", "BY-PRODUCT"):
        assert "NOT THE PROTOCOL" in next(x for x in lines if x.startswith(start)), start


def test_a_margin_that_is_not_finite_stops_the_analysis(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    root, argv = tree
    monkeypatch.setattr(fc, "load_models", lambda settings: tiny_models())
    fc.main(argv)
    path = next((root / "out" / "units").glob("cascading_efe_seed*.json"))
    record = json.loads(path.read_text(encoding="utf-8"))
    record["margins"][0][5] = None
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SystemExit, match=path.stem):
        fc.main([*argv, "--resume"])


def test_a_finished_selector_run_is_not_replaced(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "uniform_random_barred_seed1"
    run_dir.mkdir(parents=True)
    (run_dir / "run_summary.json").write_text("{}")
    (run_dir / "winner_genomes.json.gz").write_bytes(b"stored")
    shift = _load("run_shift_penalty_control")
    with pytest.raises(SystemExit, match="finished run"):
        shift.run_one(shift.ARMS["uniform_random_barred"], 1, None, tmp_path, pop_size=8, num_parents=2, generations=2,
                      render_size=16, resume=False, aa_chunk_size=4)
    assert (run_dir / "winner_genomes.json.gz").read_bytes() == b"stored"
