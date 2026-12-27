"""Tests for the Paper 1 findings that earlier repair rounds left open."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
import torch

from efe_picbreeder.config import CPPNConfig, ExperimentConfig
from efe_picbreeder.cppn.genome import InnovationTracker
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN
from efe_picbreeder.diagnostics.metrics import IncrementalArchiveStats
from efe_picbreeder.diagnostics.selection_growth_factorial import random_sparse_dag
from efe_picbreeder.diagnostics.weight_space import DifferentiableCPPN, compute_axis_disentanglement
from efe_picbreeder.engine.branching_archive import MultiNicheBranchingArchive
from efe_picbreeder.observer.offspring_efe import OffspringEfeObserver

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _genome(seed: int = 3, hidden: int = 5, conns: int = 16):
    cfg = CPPNConfig(render_size=8)
    tracker = InnovationTracker(initial_node_id=cfg.num_inputs + cfg.num_outputs)
    return cfg, random_sparse_dag(cfg, tracker, random.Random(seed), num_hidden=hidden, num_conns=conns)


def test_clone_model_keeps_the_mask_buffers() -> None:
    cfg, genome = _genome()
    model = LayerizedCPPN(genome, CPPNRenderer(cfg, torch.device("cpu")))
    model.mark_all_hidden_units_trained()
    clone = model.clone_model()
    for name, value in model.state_dict().items():
        assert torch.equal(clone.state_dict()[name], value), name


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_depth_blocked_twin_has_the_same_function_and_gradients(seed: int) -> None:
    cfg, genome = _genome(seed)
    renderer = CPPNRenderer(cfg, torch.device("cpu"))
    dense, blocked = DifferentiableCPPN(genome, renderer), DifferentiableCPPN(genome, renderer, depth_blocks=True)
    assert not dense.depth_blocks
    assert dense.state_dict().keys() == blocked.state_dict().keys()
    a, b = dense(8), blocked(8)
    assert torch.allclose(a, b, atol=1e-5)
    a.square().sum().backward()
    b.square().sum().backward()
    for p, q in zip(dense.parameters(), blocked.parameters()):
        assert torch.allclose(p.grad, q.grad, atol=1e-4)


def test_incremental_koleo_equals_the_full_gram_matrix() -> None:
    torch.manual_seed(0)
    full, part = IncrementalArchiveStats(5, 4), IncrementalArchiveStats(5, 4, incremental_koleo=True)
    for step in range(4):
        rows = torch.randn(3, 5)
        if step == 2:
            rows[0] = full.archive_tensor()[1]  # an exact copy
        full.append(rows)
        part.append(rows)
        assert part.koleo_entropy() == pytest.approx(full.koleo_entropy(), abs=1e-12)
    part.load_from_tensor(rows)
    assert part.koleo_entropy() == pytest.approx(_koleo(rows), abs=1e-6)


def _koleo(rows: torch.Tensor) -> float:
    stats = IncrementalArchiveStats(rows.shape[1])
    stats.append(rows)
    return stats.koleo_entropy()


def test_new_config_keys_are_off_and_leave_stored_fingerprints_unchanged() -> None:
    out = ExperimentConfig().to_dict()
    assert "archived_parents_tie" not in out["branching"] and "incremental_koleo" not in out["diagnostics"]


def test_a_better_copy_replaces_its_twin_in_the_frontier_pool() -> None:
    _, genome = _genome()
    archive = MultiNicheBranchingArchive(max_frontier_size=4, reject_frontier_copies=True)
    for gid, bald in ((100, 1.0), (101, 0.5), (102, 2.0)):
        archive.insert(genome.clone(new_genome_id=gid), "x", eot_margin=-1.0, u_eot=0.0, bald_score=bald, generation=0)
    assert [(e.genome.genome_id, e.bald_score) for e in archive.frontier_pool] == [(102, 2.0)]


def test_mixture_scales_are_computed_once_per_history(monkeypatch: pytest.MonkeyPatch) -> None:
    obs = OffspringEfeObserver(3, num_features=8, num_scales=3)
    obs.scale_history.append(torch.arange(1.0, 7.0, dtype=torch.float64))
    calls: list[int] = []
    real = torch.quantile
    monkeypatch.setattr(torch, "quantile", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    first = obs.mixture_scales()
    assert torch.equal(obs.mixture_scales(), first) and len(calls) == 1
    obs.scale_history.append(torch.full((6,), 9.0, dtype=torch.float64))
    assert not torch.equal(obs.mixture_scales(), first) and len(calls) == 2


def test_valid_axis_count_is_reported() -> None:
    tangents = torch.zeros(4, 3)
    tangents[0, 0] = tangents[1, 1] = 1.0
    out = compute_axis_disentanglement(tangents)
    assert out["num_valid_axes"] == 2 and out["axis_effective_rank_norm"] == pytest.approx(1.0)


def test_a_clamped_link_count_is_reported() -> None:
    from efe_picbreeder.diagnostics.selection_growth_factorial import matched_num_conns

    assert matched_num_conns(4, 30, 3) == 30
    with pytest.warns(RuntimeWarning, match="gets 10 links"):
        assert matched_num_conns(4, 6, 3) == 10


def test_rerun_configs_parse() -> None:
    from efe_picbreeder.config import load_config
    from efe_picbreeder.diagnostics.selector_ufr import parse_args_with_config

    import run_selector_ablated_ufr as sel

    reruns = SCRIPTS.parent / "configs" / "reruns"
    cfg = load_config(reruns / "semantic_branching_efe_corrected.yaml")
    assert cfg.branching.reject_frontier_copies and cfg.branching.archived_parents_tie
    args = parse_args_with_config(sel.build_parser(), ["--config", str(reruns / "selector_ablated_ufr_lr1e-4_one_parent.yaml")])
    assert args.uniform_one_parent and "twin_workers" not in sel._audit_kwargs(args)
    base = load_config(SCRIPTS.parent / sel.BASE_CONFIG)
    size = dict(seed=1, generations=1, pop_size=4, num_parents=2, render_size=8, update_steps=1, device="cpu")
    for arm in sel.SELECTOR_ARMS:
        stored = sel.build_arm_config(arm, base, **size)
        fixed = sel.build_arm_config(arm, base, uniform_one_parent=True, **size)
        assert fixed.neat.tie_inherits_both is (arm.name != "uniform_random") and stored.neat.tie_inherits_both


@pytest.mark.parametrize("tie", [False, True])
def test_archived_parents_tie_with_the_top_winner(tie: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from efe_picbreeder.engine import branching_archive as ba

    cfg = ExperimentConfig()
    cfg.branching.archived_parents_tie = tie
    cfg.evolution.pop_size = 8
    _, genome = _genome()
    seen: list[tuple[list[float], bool]] = []

    def _reproduce(*, scores, pop_size, neat_cfg, **_):
        seen.append((list(scores), neat_cfg.tie_inherits_both))
        return [genome] * pop_size

    monkeypatch.setattr(ba, "reproduce_population", _reproduce)
    runner = SimpleNamespace(
        cfg=cfg, population=[genome.clone(new_genome_id=i) for i in range(1, 4)], branch_inject_count=1,
        branch_interval=1, branch_children_per_parent=1, tracker=InnovationTracker(initial_node_id=20), rng=random.Random(0),
        archive=SimpleNamespace(num_niches=1, frontier_pool=[], sample_branch_parents=lambda **_: [
            SimpleNamespace(genome=genome, concept_label="x")]),
    )
    ba.BranchingEvolutionRunner._reproduce_with_branching(runner, 1, [3.0, 2.0, 1.0], [0, 1])
    scores, both = seen[0]
    assert (scores[-1] == 3.0) is tie and both is not tie


class _SerialPool:
    def __init__(self, max_workers: int, initializer, initargs) -> None:
        self.map = map

    def __enter__(self) -> "_SerialPool":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def test_twins_trained_in_a_pool_equal_those_trained_in_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    from efe_picbreeder.diagnostics import selector_ufr as su
    from efe_picbreeder.encoder.pixel import PixelEncoder

    cfg, genome = _genome(2, hidden=3, conns=10)
    renderer = CPPNRenderer(cfg, torch.device("cpu"))
    monkeypatch.setattr(su, "TWIN_POOL", _SerialPool)
    kw = dict(num_twins=2, render_size=8, num_sweeps=2, sweep_steps=3, forget_steps=2, dense_twin_steps=3,
              dense_twin_max_restarts=1, sparse_twin_steps=3, sparse_twin_max_restarts=1)
    encoder = PixelEncoder(target_size=8, device="cpu")
    a = su.audit_genome_against_twins(genome, renderer, encoder, **kw)
    b = su.audit_genome_against_twins(genome, renderer, encoder, twin_workers=2, **kw)
    assert len(a["twins"]) == 2
    assert repr(a["twins"]) == repr(b["twins"])


def test_rerender_cache_is_dropped_when_the_winners_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import analyze_shift_penalty_control as ana

    made: list[int] = []
    _, genome = _genome()
    monkeypatch.setattr(ana.clone, "_load_archive", lambda run_dir, generations: (torch.zeros(1, 2), [0]))
    monkeypatch.setattr(ana, "load_winner_genomes", lambda run_dir: ([genome], [0]))
    monkeypatch.setattr(ana, "encode_genomes", lambda *a, **k: (made.append(1), torch.full((1, 2), float(len(made))))[1])
    winners = tmp_path / "winner_genomes.json.gz"
    call = lambda: ana.archive_in_both_renderings(tmp_path, {"generations": 1}, None, type("A", (), {"factor": 4})(), None)
    winners.write_bytes(b"one")
    call()
    assert len(made) == 2  # the other rendering and the round trip
    call()
    assert len(made) == 3  # the round trip only
    winners.write_bytes(b"two")
    call()
    assert len(made) == 5


def test_cyclic_speed_options_are_recorded_only_when_set() -> None:
    import run_cyclic_forgetting as cyc

    base = cyc.build_parser().parse_args([])
    index = {"settings": {"render_size": 8, "num_gradations": 2, "delta": 1.0}, "settings_key": "k"}
    stored = cyc.forget_settings(base, index)
    assert "loss_render" not in stored and "no_clip" not in stored
    fast = cyc.forget_settings(cyc.build_parser().parse_args(["--rectangle-loss"]), index)
    assert fast["loss_render"] == "rectangle"
    assert any("--no-clip" in p for p in cyc.option_problems(cyc.build_parser().parse_args(["--no-clip"]), Path("x").resolve()))
    both = cyc.build_parser().parse_args(["--group", cyc.HUMAN_BRED, "--rectangle-loss"])
    assert any("--rectangle-loss" in p for p in cyc.option_problems(both, Path("x").resolve()))


def test_comparisons_across_embedding_spaces_are_marked() -> None:
    import run_ablations as abl

    runs = [{"archive_koleo_entropy": 1.0, "uniform_archive_dinov2_koleo_entropy": 1.0}] * 2
    regimes = {r for _, a, b in abl.PAIRED_COMPARISONS for r in (a, b)}
    out = abl.compute_paired_comparisons({r: runs for r in regimes}, [1, 2], list(runs[0]))
    keys = {k: (a, b) for k, a, b in abl.PAIRED_COMPARISONS}
    for name, block in out.items():
        metrics = block.get("metrics", block)
        assert metrics["archive_koleo_entropy"].get("cross_space", False) is (abl.PIXEL_REGIME in keys[name])
        assert "cross_space" not in metrics["uniform_archive_dinov2_koleo_entropy"]
