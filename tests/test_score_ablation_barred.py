"""Score ablation with elite copies barred (protocol 2): spacing, checks, decision rule, dry run, resume.

Every archive is synthetic and the critic is a random projection to eight dimensions; no model is loaded.
"""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import pytest
import torch
import torch.nn.functional as F

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import InnovationTracker, create_initial_genome
from efe_picbreeder.diagnostics.heldout_critic import HeldOutDetailCritic
from efe_picbreeder.encoder.base import BaseEncoder
from efe_picbreeder.engine.branching_archive import NicheEntry

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
torch.set_num_threads(2)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ab = _load("score_ablation_heldout")
FULL, NO_SCORE, ONE_VIEW = ab.FULL, ab.NO_SCORE, ab.ONE_VIEW
GENERATIONS, PARENTS, POP = 10, 12, 16
IMAGES, FEWER = 60, 50


class TinyEncoder(BaseEncoder):
    """Fixed random projection of a 4 x 4 thumbnail to eight dimensions."""

    def __init__(self) -> None:
        self.dim, self.device = 8, torch.device("cpu")
        self.weight = torch.randn(48, 8, generator=torch.Generator().manual_seed(1))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize((F.adaptive_avg_pool2d(images.float(), 4).flatten(1) - 0.4) @ self.weight, dim=-1)


def tiny_text(prompts: Sequence[str]) -> torch.Tensor:
    rows = [torch.randn(8, generator=torch.Generator().manual_seed(sum(ord(c) * (i + 1) for i, c in enumerate(p)))) for p in prompts]
    return F.normalize(torch.stack(rows), dim=-1)


def cloud(n: int, scale: float, seed: int, dim: int = 8) -> torch.Tensor:
    """Unit vectors in a small cap whose mutual distances are proportional to ``scale``, shape ``(n, dim)``."""
    u = torch.randn(n, dim - 1, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return F.normalize(torch.cat([torch.ones(n, 1, dtype=torch.float64), 0.01 * scale * u], dim=1), dim=1).float()


def write_run(run: Path, arm: str, seed: int, *, dino: float, clip: float, repeats: int, barred: bool) -> None:
    """One run folder in the layout of ``run_phase10_ablation.py`` with 120 winners, ``repeats`` of them repeated rows."""
    winners = GENERATIONS * PARENTS
    # The last rows repeat the first ones.
    rows = torch.arange(winners)
    if repeats:
        rows[-repeats:] = torch.arange(repeats)
    (run / "checkpoints").mkdir(parents=True)
    config = {"evolution": {"generations": GENERATIONS, "seed": seed, "pop_size": POP}, "neat": {"elitism": 2},
              "observer": {"lambda_epi": 0.0 if arm == NO_SCORE else 1.0}, "diagnostics": {"output_dir": f"somewhere/{barred}"}}
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    summary: dict[str, Any] = {"generations": GENERATIONS, "seed": seed}
    if barred:
        summary |= {"bar_elite_copies": True, "elite_copies_barred_total": 2 * (GENERATIONS - 1)}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    tracker, rng = InnovationTracker(), random.Random(seed)
    genomes = [create_initial_genome(CPPNConfig(), tracker, rng) for _ in range(2)]
    niches = {c: [NicheEntry(genome=g, concept_label=c, eot_margin=0.1, u_eot=0.1, bald_score=0.0, generation=1).to_dict()] for c, g in zip(("apple", "moth"), genomes)}
    for gen in (4, 9):
        scores = [float("-inf")] * 2 + [0.1 * i for i in range(POP - 2)] if barred else [0.1 * i for i in range(POP)]
        k = (gen + 1) * PARENTS
        torch.save({"last_scores": scores, "last_winner_idx": list(range(3, 3 + PARENTS)), "population": [], "archive": {"niches": niches},
                    "archive_dino_embeddings": cloud(winners, dino, seed)[rows][:k], "archive_clip_embeddings": cloud(winners, clip, seed + 1)[rows][:k]},
                   run / "checkpoints" / f"gen_{gen:04d}.pt")


def write_folder(folder: Path, *, barred: bool, dino: float, clip: float, repeats: int) -> None:
    metrics = ("final_dino_erank", "final_clip_erank", "heldout_view_pos_elite_frac", "heldout_view_num_niches")
    for arm in ab.ARMS:
        for i, seed in enumerate(ab.SEEDS):
            wide = (1.0 + 0.004 * (i - 4.5)) if arm != NO_SCORE else 1.0
            write_run(folder / arm / f"seed_{seed}", arm, seed, dino=dino * wide if arm != NO_SCORE else 1.0,
                      clip=clip * wide if arm != NO_SCORE else 1.0, repeats=repeats if arm == NO_SCORE else 1, barred=barred)
    protocol: dict[str, Any] = {"pop_size": POP, "num_parents": PARENTS, "color_mode": "hsv"} | ({"bar_elite_copies": True} if barred else {})
    regimes = {a: {"config": {"lambda_epi": 0.0 if a == NO_SCORE else 1.0},
                   "metrics": {m: {"per_seed": {str(s): 1.0 + (a == FULL) for s in ab.SEEDS}} for m in metrics}} for a in ab.ARMS}
    (folder / "summary.json").write_text(json.dumps({"schema_version": 2, "generations": GENERATIONS, "seeds": list(ab.SEEDS), "protocol": protocol, "regimes": regimes}), encoding="utf-8")


def published(folder: Path) -> dict[str, tuple[float, float, float]]:
    """Ratio and interval of the synthetic stored runs, to two decimals as in the paper."""
    a = {(arm, s): ab.read_archive(folder / arm / f"seed_{s}" / "checkpoints" / "gen_0009.pt", random_subset=True) for arm in (FULL, NO_SCORE) for s in ab.SEEDS}
    out = {}
    for space in ("dino", "clip"):
        r = ab.ratio([a[FULL, s][space] - a[NO_SCORE, s][space] for s in ab.SEEDS])
        out[space] = (round(r["ratio"], 2), round(r["ci_low"], 2), round(r["ci_high"], 2))
    return out


@pytest.fixture()
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, list[str]]:
    """A stored folder with planted ratios near 1.29 and 1.23, a barred one with 1.20 and 1.15, and the arguments."""
    monkeypatch.setattr(ab, "NUM_IMAGES", IMAGES)
    monkeypatch.setattr(ab, "OUTCOME_IMAGES", FEWER)
    monkeypatch.setattr(ab, "GENERATIONS", GENERATIONS)
    monkeypatch.setattr(ab, "MAX_REPEATS", 3.0)
    monkeypatch.setattr(ab, "load_critic", lambda: HeldOutDetailCritic(TinyEncoder(), tiny_text, model_name="tiny", view_offsets=[(0.3, -0.2)]))
    write_folder(tmp_path / "stored", barred=False, dino=1.29, clip=1.23, repeats=30)
    write_folder(tmp_path / "new", barred=True, dino=1.20, clip=1.15, repeats=2)
    monkeypatch.setattr(ab, "PUBLISHED", published(tmp_path / "stored"))
    return tmp_path, ["--stored-dir", str(tmp_path / "stored"), "--barred-dir", str(tmp_path / "new"), "--output-dir", str(tmp_path / "out"), "--num-threads", "2"]


def edit(path: Path, **changes: Any) -> None:
    path.write_text(json.dumps(json.loads(path.read_text(encoding="utf-8")) | changes), encoding="utf-8")


def report(root: Path) -> dict[str, Any]:
    return json.loads((root / "out" / "analysis.json").read_text(encoding="utf-8"))


def test_spacing_is_that_of_the_text_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """The CLIP ratio at 1,800 distinct images equals the one that ``score_ablation_in_clip`` prints."""
    text = _load("recompute_text_numbers_2026_12_22")
    monkeypatch.setattr(text, "P1", tmp_path)
    monkeypatch.setattr(text, "SEEDS", ab.SEEDS[:1])
    diffs = []
    monkeypatch.setattr(text, "sign_flip", lambda d: diffs.append(list(d)) or 1.0)
    for arm, scale in ((FULL, 1.3), (NO_SCORE, 1.0)):
        for seed in ab.SEEDS:
            path = tmp_path / "phase10_ablation_10seed" / arm / f"seed_{seed}" / "checkpoints" / "gen_0199.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = torch.cat([torch.arange(1850), torch.arange(40)])
            torch.save({"archive_dino_embeddings": cloud(1850, scale, seed)[rows], "archive_clip_embeddings": cloud(1850, scale * (1 + seed % 7 / 50), seed + 1)[rows]}, path)
    text.score_ablation_in_clip()
    seeds = (*ab.SEEDS[:1], *ab.SEEDS[5:])  # the function joins its own SEEDS and the last five
    mine = [{a: ab.read_archive(tmp_path / "phase10_ablation_10seed" / a / f"seed_{s}" / "checkpoints" / "gen_0199.pt") for a in (FULL, NO_SCORE)} for s in seeds]
    assert ab.NUM_IMAGES == 1800 and mine[0][FULL]["repeats"] == 40 and mine[0][FULL]["distinct"] == 1850
    assert [m[FULL]["clip"] - m[NO_SCORE]["clip"] for m in mine] == pytest.approx(diffs[1], abs=1e-12)


def test_random_subset_is_the_draw_behind_the_published_ratios(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The scratch script behind 1.29 [1.22, 1.35] and 1.23 [1.13, 1.35]: ``manual_seed(0)``, first entries of ``randperm``."""
    monkeypatch.setattr(ab, "NUM_IMAGES", 60)
    rows = torch.cat([torch.arange(90), torch.arange(12)])[torch.randperm(102, generator=torch.Generator().manual_seed(3))]
    dino, clip = cloud(90, 1.0, 0)[rows], cloud(90, 1.4, 1)[rows]
    torch.save({"archive_dino_embeddings": dino, "archive_clip_embeddings": clip}, tmp_path / "x.pt")
    _, inverse = torch.unique(dino, dim=0, return_inverse=True)
    first: dict[int, int] = {}
    for i, j in enumerate(inverse.tolist()):
        first.setdefault(j, i)
    expected = {}
    for space, z in (("dino", dino), ("clip", clip)):
        z = F.normalize(z[list(first.values())].double(), dim=1)
        torch.manual_seed(0)
        g = z[torch.randperm(len(z))[:60]]
        gram = g @ g.T
        gram.fill_diagonal_(-9)
        expected[space] = float(torch.log((2 - 2 * gram.max(1).values).clamp_min(0).sqrt() + 1e-6).mean())
    drawn, even = ab.read_archive(tmp_path / "x.pt", random_subset=True), ab.read_archive(tmp_path / "x.pt")
    assert {s: drawn[s] for s in expected} == pytest.approx(expected, abs=1e-6)
    assert drawn["repeats"] == even["repeats"] == 12 and drawn["dino"] != even["dino"]


def test_too_few_distinct_images_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ab, "NUM_IMAGES", 50)
    z = cloud(49, 1.0, 0)
    torch.save({"archive_dino_embeddings": torch.cat([z, z]), "archive_clip_embeddings": torch.cat([z, z])}, tmp_path / "x.pt")
    with pytest.raises(SystemExit, match="only 49 distinct"):
        ab.read_archive(tmp_path / "x.pt")
    fewer = ab.read_archive(tmp_path / "x.pt", num_images=40)
    even = z[torch.linspace(0, 48, 40).round().long()]
    assert fewer["dino"] == pytest.approx(ab.log_spacing(even)) and (fewer["repeats"], fewer["most_frequent"]) == (49, 2)


def test_images_with_one_clip_embedding_count_once(tmp_path: Path) -> None:
    dino, clip = cloud(50, 1.0, 0), cloud(50, 1.4, 1)
    same = clip.clone()
    same[30:40] = same[30]  # ten images, distinct in DINOv2 space, with one CLIP embedding
    for name, c in (("a", clip), ("b", same)):
        torch.save({"archive_dino_embeddings": dino, "archive_clip_embeddings": c}, tmp_path / f"{name}.pt")
    a, b = ab.spacing_distinct_in_both([tmp_path / "a.pt", tmp_path / "b.pt"])
    keep = [i for i in range(50) if not 30 < i < 40]
    assert a["images"] == b["images"] == 41 and b["clip"] == pytest.approx(ab.log_spacing(clip[keep]))
    assert a["clip"] == pytest.approx(ab.log_spacing(clip[torch.linspace(0, 49, 41).round().long()]))
    assert ab.read_archive(tmp_path / "b.pt", num_images=50)["clip"] < b["clip"] - 1.0  # the floor


@pytest.mark.parametrize(("dino", "clip", "verdict"), [
    ((1.05, 1.30), (1.02, 1.30), "supported"),
    ((1.05, 1.30), (0.98, 1.30), "undecided"),
    ((0.95, 1.30), (1.02, 1.30), "undecided"),
    ((1.02, 1.09), (1.02, 1.30), "refuted"),  # both criteria: the refutation counts
    ((0.80, 0.95), (0.80, 0.95), "refuted"),
    ((1.05, 1.10), (1.02, 1.30), "supported"),  # the limit itself is not below 1.10
    ((1.05, 1.30), (0.80, 0.95), "undecided"),  # excludes 1 on the wrong side
])
def test_decision_rule(dino: tuple[float, float], clip: tuple[float, float], verdict: str) -> None:
    assert ab.decide(dino, clip) == verdict


def test_dry_run_before_the_new_runs_exist(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root, argv = tree
    shutil.rmtree(root / "new")
    monkeypatch.setattr(ab, "load_critic", lambda: pytest.fail("a model was loaded"))
    monkeypatch.setattr(ab, "read_archive", lambda path: pytest.fail("an outcome was computed"))
    ab.main([*argv, "--dry-run"])
    out = capsys.readouterr().out
    assert "60 archives" in out and "missing" in out and "new" in out and "READY: no" in out
    assert not (root / "out").exists()
    with pytest.raises(SystemExit, match="cannot start"):
        ab.main(argv)
    shutil.rmtree(root / "stored" / FULL / "seed_42")
    ab.main([*argv, "--dry-run"])
    assert f"stored/{FULL}/seed_42" in capsys.readouterr().out


def test_dry_run_when_everything_is_there(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(ab, "read_archive", lambda path: pytest.fail("an outcome was computed"))
    ab.main([*tree[1], "--dry-run"])
    assert "READY: yes" in capsys.readouterr().out


def test_full_pass_resume_and_order_of_the_report(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    root, argv = tree
    ab.main(argv)
    out = capsys.readouterr().out
    r = report(root)
    assert all(c["pass"] for c in r["checks"].values()) and list(r["checks"]) == ["0", "1", "2", "3"]
    assert r["protocol_design"] and r["verdict"] == "supported"
    assert r["outcome"]["dino"]["ratio"] == pytest.approx(1.20, abs=0.05) and r["outcome"]["clip"]["ratio"] == pytest.approx(1.15, abs=0.05)
    assert r["outcome"]["dino"]["p_two_sided"] == pytest.approx(2 / 1024) and r["outcome"]["dino"]["positive"] == 10
    assert r["outcome"]["clip"]["p_holm"] == r["outcome"]["clip"]["p_two_sided"]  # a family of one
    assert "p_two_sided" not in json.dumps(r["described"])
    text = (root / "out" / "REPORT.md").read_text(encoding="utf-8")
    assert text.index("CHECK 3") < text.index("PRIMARY") < text.index("SECOND") < text.index("VERDICT: supported") < text.index("Described")
    assert "'provisional' goes" in text and "NOT" not in text.split("VERDICT")[1].splitlines()[0]
    assert len(list((root / "out" / "units").glob("*.json"))) == 60 and "60 to compute" in out
    with pytest.raises(SystemExit, match="--resume"):
        ab.main(argv)
    changed = root / "new" / FULL / "seed_42" / "checkpoints" / "gen_0009.pt"
    torch.save(torch.load(changed, weights_only=True) | {"extra": 1}, changed)
    ab.main([*argv, "--resume"])
    assert "59 units reused, 1 to compute" in capsys.readouterr().out


def test_failed_checks_are_named_in_the_verdict(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    """Check 0 (published values), 1 (a copy drawn, a copy not barred), 2 (repeats) and 3 (settings), each alone."""
    root, argv = tree

    def failing() -> list[str]:
        ab.main([*argv, "--resume"])
        r = report(root)
        line = next(t for t in (root / "out" / "REPORT.md").read_text(encoding="utf-8").splitlines() if t.startswith("VERDICT"))
        failed = [k for k, c in r["checks"].items() if not c["pass"]]
        assert all(f"CHECK {k}" in line for k in failed) and ("NOT VALID" in line) == bool(set(failed) - {"2"})
        return failed

    with monkeypatch.context() as m:
        point, low, high = ab.PUBLISHED["dino"]
        m.setattr(ab, "PUBLISHED", ab.PUBLISHED | {"dino": (round(point + 0.01, 2), low, high)})
        assert failing() == ["0"]
    run = root / "new" / ONE_VIEW / "seed_137"
    edit(run / "summary.json", elite_copies_barred_total=17)
    assert failing() == ["1"]
    edit(run / "summary.json", elite_copies_barred_total=18)
    early = run / "checkpoints" / "gen_0004.pt"
    state = torch.load(early, weights_only=True)
    torch.save(state | {"last_winner_idx": [1, *range(3, 14)]}, early)
    assert failing() == ["1"]
    torch.save(state, early)
    with monkeypatch.context() as m:
        m.setattr(ab, "MAX_REPEATS", 1.9)
        assert failing() == ["2"]
    config = run / "config.json"
    before = config.read_text(encoding="utf-8")
    edit(config, neat={"elitism": 2, "add_node_rate": 0.5})
    assert failing() == ["3"]
    config.write_text(before, encoding="utf-8")
    edit(root / "new" / "summary.json", generations=9)
    assert failing() == ["3"]
    edit(root / "new" / "summary.json", generations=GENERATIONS)
    assert failing() == []


def test_one_picture_chosen_again_and_again(tree: tuple[Path, list[str]]) -> None:
    """A run with too few distinct images leaves the ratio at more images, and seeds with many repeats leave the third ratio."""
    root, argv = tree
    for seed, times in ((4243, 66), (137, 20)):  # of 120 winners; 55 and 101 distinct ones are left
        for path in (root / "new" / NO_SCORE / f"seed_{seed}" / "checkpoints").glob("gen_0009.pt"):
            state = torch.load(path, weights_only=True)
            for key in ("archive_dino_embeddings", "archive_clip_embeddings"):
                state[key][10 : 10 + times] = state[key][10].clone()
                state[key][-2:] = cloud(2, 1.0, 999 + seed)  # no other repeat
            torch.save(state, path)
    ab.main(argv)
    r = report(root)
    assert r["archives"][f"barred_{NO_SCORE}_4243"]["distinct"] == 55 and r["archives"][f"barred_{NO_SCORE}_4243"]["most_frequent"] == 66
    assert r["failed_checks"] == ["CHECK 2"] and r["num_images"] == FEWER
    assert "times, all other repeats 0.8 per run" in r["checks"]["2"]["text"]  # one in each of the eight other runs
    assert r["outcome"]["dino"]["n"] == 10 and r["beside"]["at_more_images"]["dino"]["n"] == 9 and r["beside"]["few_repeats"]["dino"]["n"] == 8
    line = next(t for t in (root / "out" / "REPORT.md").read_text(encoding="utf-8").splitlines() if t.startswith("VERDICT"))
    assert r["provisional_goes"] and "'provisional' goes" in line and "after the runs" in line and "NOT VALID" not in line


def test_provisional_stays_if_the_seeds_with_few_repeats_do_not_show_it(tree: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch) -> None:
    root, argv = tree
    real = ab.ratio
    monkeypatch.setattr(ab, "ratio", lambda d: real(d) if len(d) == 10 else real(d) | {"ci_low": 0.99})
    edit_run = root / "new" / NO_SCORE / "seed_42" / "checkpoints" / "gen_0009.pt"
    state = torch.load(edit_run, weights_only=True)
    state["archive_dino_embeddings"][20:30] = state["archive_dino_embeddings"][20].clone()
    torch.save(state, edit_run)
    ab.main(argv)
    r = report(root)
    assert r["beside"]["few_repeats"]["dino"]["n"] == 9 and r["verdict"] == "supported" and not r["provisional_goes"]


@pytest.mark.parametrize("bar", [True, False])
def test_copies_are_read_from_a_run_of_the_real_runner(tmp_path: Path, bar: bool) -> None:
    """Five generations of the branching runner on synthetic encoders: 2 copies in each of the last four."""
    from test_branching_clone_bar import _runner

    runner = _runner(tmp_path / "run", bar=bar)
    runner.cfg.diagnostics.checkpoint_interval = 2
    runner.run(verbose=False, render_showcase=False)
    c = ab.copies_in_run(tmp_path / "run")
    assert c["pass"] is bar and c["barred"] == (8 if bar else 0) and c["carried"] == 8 and c["checkpoints"] == 3
    assert c["barred_in_checkpoints"] == (6 if bar else 0)
    if bar:
        assert c["drawn_in_checkpoints"] == 0


def test_folder_without_the_bar_fails_check_3(tree: tuple[Path, list[str]]) -> None:
    root, argv = tree
    s = json.loads((root / "new" / "summary.json").read_text(encoding="utf-8"))
    edit(root / "new" / "summary.json", protocol=s["protocol"] | {"bar_elite_copies": False})
    ab.main(argv)
    assert not report(root)["checks"]["3"]["pass"]


def test_other_seeds_are_marked(tree: tuple[Path, list[str]]) -> None:
    root, argv = tree
    ab.main([*argv, "--seeds", "42", "137", "256"])
    assert not report(root)["protocol_design"]
    assert "NOT THE PROTOCOL" in next(t for t in (root / "out" / "REPORT.md").read_text(encoding="utf-8").splitlines() if t.startswith("VERDICT"))


def test_guards(tree: tuple[Path, list[str]]) -> None:
    root, argv = tree
    with pytest.raises(SystemExit, match="above 8"):
        ab.main([*argv, "--num-threads", "9"])
    with pytest.raises(SystemExit, match="stored inputs"):
        ab.main([*argv, "--output-dir", str(root / "new" / "x")])
    (root / "out").mkdir()
    (root / "out" / "other.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="something else"):
        ab.main(argv)


def test_critic_settings_are_those_of_the_cascading_script() -> None:
    """Defaults of ``score_cascading_heldout.py``: ViT-B/16, 4 views, view seed 8819, 112 px, HSV."""
    source = (ROOT / "scripts" / "score_cascading_heldout.py").read_text(encoding="utf-8")
    assert f'"--heldout-critic-views", type=int, default={ab.VIEWS})' in source
    assert f'"--heldout-critic-view-seed", type=int, default={ab.VIEW_SEED})' in source
    assert f'"--render-size", type=int, default={ab.RENDER_SIZE})' in source and 'color_mode="hsv"' in source
    assert ab.DEFAULT_HELDOUT_MODEL == "openai/clip-vit-base-patch16"


@pytest.mark.skipif(not (ab.REPO_ROOT / ab.STORED_DIR / "summary.json").exists(), reason="the stored runs are not in this checkout")
def test_plan_reads_the_stored_folder() -> None:
    problems: list[str] = []
    checkpoints = ab.find_runs("stored", ab.REPO_ROOT / ab.STORED_DIR, ab.SEEDS, problems)
    assert not problems and len(checkpoints) == 30 and {p.name for p in checkpoints.values()} == {"gen_0199.pt"}
