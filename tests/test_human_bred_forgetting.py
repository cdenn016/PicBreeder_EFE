"""Stage 2 of protocol 8: rectangle rendering, the group human_bred and its analysis.

Every network is a made-up graph of five hidden nodes at 16 pixels; no model is loaded and no archive file is read.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import random
import sys
from concurrent.futures import Future
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import numpy as np
import pytest
import torch

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn import CPPNRenderer, Genome, InnovationTracker
from efe_picbreeder.diagnostics import cyclic_forgetting as cf
from efe_picbreeder.diagnostics.selection_growth_factorial import random_sparse_dag
from efe_picbreeder.stats import exact_sign_flip_test

ROOT = Path(__file__).resolve().parents[1]
SIZE = 16
# Seeds of ``toy`` by the tier of their task at 16 pixels under the stored rule.
TIER_ONE, TIER_TWO, NO_TASK = (6, 11, 25, 38, 46), (0, 1, 3, 5), (2, 4, 13)


def _load(name: str) -> ModuleType:
    """Import a script without letting it set more than two threads."""
    argv, sys.argv = sys.argv, [name, "--num-threads", "2"]
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    torch.set_num_threads(2)
    return module


run = _load("run_cyclic_forgetting")


def _cfg() -> CPPNConfig:
    cfg = run.load_config(ROOT / run.PICBREEDER_CONFIG).cppn
    cfg.render_size = SIZE
    return cfg


def toy(seed: int, hidden: int = 5, conns: int = 16) -> Genome:
    return random_sparse_dag(_cfg(), InnovationTracker(initial_node_id=7), random.Random(seed), num_hidden=hidden, num_conns=conns)


class ToyClip:
    """Stands in for the CLIP encoder: a 4 x 4 thumbnail."""

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.adaptive_avg_pool2d(images.float(), 4).flatten(1)


class InlinePool:
    """Stands in for the process pool: runs every job in this process."""

    def __init__(self, max_workers: int, initializer: Callable[[], None]) -> None:
        self.max_workers = max_workers

    def __enter__(self) -> "InlinePool":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future:
        fut: Future = Future()
        fut.set_result(fn(*args))
        return fut


@pytest.fixture(autouse=True)
def _inline(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(run, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(run, "_CLIP", ToyClip())
    yield
    torch.set_num_threads(2)


def _strip(obj: Any) -> Any:
    """Drop wall times, and absolute paths if any."""
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if not (k.endswith("wall_s") or k == "wall_time_s")}
    return [_strip(v) for v in obj] if isinstance(obj, list) else obj


# --- the stored groups are untouched ---------------------------------------------------------------------------------

GOLDEN_TORCH = "2.10.0.dev20251210+cu128"
GOLDEN: dict[str, str] = {
    "sweeps/toy": "bcd8bef13d384af3", "sweeps/toy_r000": "571e1b0db7990a3e", "sweeps/toy_r001": "966ddebd65e39a67",
    "sweeps/hero1": "b24b0120ce2dd548", "sweeps/hero1_r000": "ed517134fbefdfe7", "forget_index": "839ca6c8e3405b2a",
    "hero1__graph": "6ecdbca43906d0b3", "hero1__sgd_s3000": "6fe36aece70f201b", "toy__graph": "780daa12f64c4976",
    "toy__sgd_s0": "429b663d1129ceaa", "toy_r000__graph": "fd34cb34ab364b33", "toy_r000__sgd_s2000": "b730a4f379e85674",
    "toy_r001__graph": "c8c5d0f79fb931dc", "toy_r001__sgd_s1000": "d5cc4fd3189e813b",
}


def stored_group_digests(out: Path) -> dict[str, str]:
    """Screen and fine-tune four made-up networks as members of the stored groups; one digest per output file."""
    settings = {"render_size": SIZE, "num_gradations": 2, "delta": 1.0, "max_conns": 4, "box_mass": 0.95, "box_pad": 1}
    units, digests = [], {}
    for group, name, parent, seed in (("picbreeder", "toy", None, 6), ("rewired", "toy_r000", "toy", 0), ("rewired", "toy_r001", "toy", 11),
                                      ("evolved", "hero1", None, 46), ("random", "hero1_r000", "hero1", 2)):
        unit = run.sweep_unit(toy(seed), _cfg(), group, name, settings, ToyClip())
        h = hashlib.sha256()
        for key in sorted(unit):
            v = unit[key]
            h.update(key.encode())
            h.update(v.numpy().tobytes() if isinstance(v, torch.Tensor) else json.dumps(v, sort_keys=True).encode())
        digests[f"sweeps/{name}"] = h.hexdigest()[:16]
        path = out / "units" / "sweeps" / group / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(unit, path)
        units.append({"group": group, "name": name, "parent": parent, "path": f"units/sweeps/{group}/{name}.pt"})
    (out / "sweeps_index.json").write_text(json.dumps({"settings": settings, "settings_key": "toy", "units": units}), encoding="utf-8")
    args = run.build_parser().parse_args(["--stage", "forget", "--cycles", "1", "--twin-steps", "20", "--rewired-per-genome", "2", "--picbreeder-twin-seeds", "1",
                                          "--allow-zero-weight-tasks"])
    run.stage_forget(args, out)
    for p in sorted([*(out / "units" / "forget").rglob("*.json"), out / "forget_index.json"]):
        digests[p.stem] = hashlib.sha256(json.dumps(_strip(json.loads(p.read_text(encoding="utf-8")))).encode()).hexdigest()[:16]
    return digests


def test_stored_groups_give_the_values_computed_before_the_new_options(tmp_path: Path) -> None:
    if torch.__version__ != GOLDEN_TORCH:
        pytest.skip(f"the digests are bitwise and belong to torch {GOLDEN_TORCH}")
    torch.set_num_threads(1)  # as in the workers
    assert stored_group_digests(tmp_path) == GOLDEN


def test_the_rule_of_the_stored_run_keeps_its_key_and_new_runs_have_another(tmp_path: Path) -> None:
    settings = {"render_size": 112, "num_gradations": 6, "delta": 1.0}
    for folder, more in (("stored", ["--allow-zero-weight-tasks"]), ("new", [])):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "sweeps_index.json").write_text(json.dumps({"settings": settings, "settings_key": "e4c0a38dcff03e99", "units": []}))
        run.main(["--stage", "forget", "--output-dir", str(tmp_path / folder), *more])
    stored, new = (json.loads((tmp_path / f / "forget_index.json").read_text()) for f in ("stored", "new"))
    assert stored["settings_key"] == "22e339401db5dac8" != new["settings_key"]
    assert [t["min_weight_abs"] for t in new["settings"]["task_tiers"]] == [1e-12, 1e-12]
    with pytest.raises(SystemExit, match="default folder"):  # the folder of the stored run
        run.main(["--stage", "forget"])


# --- rendering only the rectangle -------------------------------------------------------------------------------------

BOXES = ((3, 9, 5, 12), (0, 4, 0, 3), (10, SIZE, 12, SIZE), (0, SIZE, 7, 8), (0, SIZE, 0, SIZE))


def _models(color_mode: str, dtype: torch.dtype) -> list[torch.nn.Module]:
    cfg = _cfg()
    cfg.color_mode = color_mode
    renderer = CPPNRenderer(cfg, device=torch.device("cpu"))
    if dtype == torch.float64:  # the grid is made in float32
        grid = renderer._get_grid(SIZE).double()
        renderer._get_grid = lambda size: grid  # type: ignore[method-assign]
    return [m.to(dtype) for m in (cf.SparseGraphModel(toy(6), renderer), cf.SparseGraphModel(toy(3, hidden=12, conns=40), renderer),
                                  cf.GeluCPPN(renderer, num_hidden_layers=2, width=8, seed=1))]


@pytest.mark.parametrize("color_mode", ["picbreeder_hsv", "hsv", "rgb"])
@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1e-12), (torch.float32, 3e-5)])
def test_the_rectangle_gives_the_pixels_loss_and_gradient_of_the_full_picture(color_mode: str, dtype: torch.dtype, tol: float) -> None:
    for model in _models(color_mode, dtype):
        target = torch.rand(1, 3, SIZE, SIZE, dtype=dtype, generator=torch.Generator().manual_seed(4))
        for box in BOXES:
            r0, r1, c0, c1 = box
            mask = torch.zeros(1, 1, SIZE, SIZE, dtype=dtype)
            mask[:, :, r0:r1, c0:c1] = 1.0
            assert cf.mask_rectangle(mask) == box
            n_in = 3.0 * float(mask.sum())
            results = []
            for part in (False, True):
                model.zero_grad()
                pred = model(render_size=SIZE, box=box) if part else model(render_size=SIZE)
                loss = ((pred - target[:, :, r0:r1, c0:c1]) ** 2).sum() / n_in if part else (((pred - target) ** 2) * mask).sum() / n_in
                loss.backward()
                pixels = pred if part else pred[:, :, r0:r1, c0:c1]
                results.append((pixels.detach().clone(), loss.detach(), torch.cat([p.grad.reshape(-1) for p in model.parameters()]).clone()))
            (px_full, loss_full, grad_full), (px_box, loss_box, grad_box) = results
            assert px_box.shape == (1, 3, r1 - r0, c1 - c0)
            assert torch.allclose(px_box, px_full, rtol=0.0, atol=tol)
            assert float(loss_box) == pytest.approx(float(loss_full), rel=tol)
            assert float((grad_box - grad_full).norm()) <= tol * float(grad_full.norm()) + 1e-300


def test_the_rectangle_reads_the_coordinates_of_the_full_grid() -> None:
    renderer = CPPNRenderer(_cfg(), device=torch.device("cpu"))
    for r0, r1, c0, c1 in BOXES:
        pixels, h, w = cf._grid_pixels(renderer, SIZE, (r0, r1, c0, c1))  # (h * w, 4)
        assert (h, w) == (r1 - r0, c1 - c0)
        assert torch.equal(pixels.reshape(h, w, 4), renderer._get_grid(SIZE).reshape(SIZE, SIZE, 4)[r0:r1, c0:c1])


def test_a_run_that_renders_the_rectangle_agrees_with_the_full_run() -> None:
    renderer = CPPNRenderer(_cfg(), device=torch.device("cpu"))
    task, _ = run.select_task(cf.screen_single_weight_sweeps(toy(11), renderer, render_size=SIZE))
    frames = cf.single_weight_frames(toy(11), task["conn_idx"], task["delta"], 2, renderer, render_size=SIZE)
    mask = cf.ChangeBox(**{k: task[k] for k in run.BOX_KEYS}).mask(SIZE, SIZE)
    full, part = (cf.run_cyclic_finetuning(cf.SparseGraphModel(toy(11), renderer), frames, mask, cycles=1, max_iters=60, lr=1e-3,
                                           render_size=SIZE, rectangle_only=r) for r in (False, True))
    assert part.iterations_total == full.iterations_total > 0
    assert part.val_mse_initial == full.val_mse_initial  # the held-out error reads the full picture in both
    assert part.val_mse_per_cycle == pytest.approx(full.val_mse_per_cycle, rel=1e-3)
    assert part.step_final_loss == pytest.approx(full.step_final_loss, rel=1e-3)
    holes = mask.clone()
    holes[0, 0, int(task["row_lo"]), int(task["col_lo"])] = 0.0
    with pytest.raises(ValueError, match="rectangle"):
        cf.run_cyclic_finetuning(cf.SparseGraphModel(toy(11), renderer), frames, holes, cycles=1, render_size=SIZE, rectangle_only=True)


# --- the group human_bred ---------------------------------------------------------------------------------------------

TASK_OF = {**dict.fromkeys(TIER_ONE, 1), **dict.fromkeys(TIER_TWO, 2), **dict.fromkeys(NO_TASK, None)}


def _entry(name: str, own: Genome, rewired: tuple[int, ...], grown: tuple[int, ...]) -> dict[str, Any]:
    return {"id": name, "root": name, "num_hidden": len(own.hidden_ids()), "tier_one_task": None, "genome": own.to_dict(),
            "rewirings": [toy(s).to_dict() for s in rewired], "growths": [toy(s).to_dict() for s in grown]}


def write_sample(folder: Path) -> Path:
    networks = [
        _entry("img_000009", toy(0), (6, 11, 25), (6, 11, 25)),  # second tier: skipped
        _entry("img_000003", toy(6), (11, 2, 25), (4, 25, 25)),  # used; one rewiring and the growth have no task
        _entry("img_000007", toy(1, hidden=36, conns=80), (6, 11, 25), (6, 11, 25)),  # too large
        _entry("img_000002", toy(2), (6, 11, 25), (6, 11, 25)),  # no task: skipped
        _entry("img_000005", toy(38), (1, 46, 25), (11, 6, 6)),  # used
        _entry("img_000001", toy(25), (6, 11, 38), (6, 11, 11)),  # not reached
    ]
    path = folder / "sample.json"
    path.write_text(json.dumps({"settings": {}, "networks": networks}), encoding="utf-8")
    return path


def _args(stage: str, out: Path, sample: Path, *more: str) -> list[str]:
    base = ["--stage", stage, "--group", "human_bred", "--output-dir", str(out), "--sample", str(sample), "--render-size", str(SIZE), "--num-gradations", "2"]
    return base + (["--graph-only", "--cycles", "1", "--rewired-per-genome", "2"] if stage == "forget" else []) + list(more)


@pytest.fixture()
def two_networks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run, "NUM_NETWORKS", 2)


def test_made_up_networks_have_the_tiers_the_tests_assume() -> None:
    renderer = CPPNRenderer(_cfg(), device=torch.device("cpu"))
    for seed, tier in TASK_OF.items():
        assert run.select_task(cf.screen_single_weight_sweeps(toy(seed), renderer, render_size=SIZE))[1] == tier


def test_human_bred_takes_the_first_networks_with_a_first_tier_task(tmp_path: Path, two_networks: None, monkeypatch: pytest.MonkeyPatch) -> None:
    out, sample = tmp_path / "out", write_sample(tmp_path)
    run.main(_args("sweeps", out, sample))
    index = json.loads((out / "sweeps_index.json").read_text())
    assert [u["name"] for u in index["units"] if u["group"] == "human_bred"] == ["img_000003", "img_000005"]
    assert index["skipped"] == [{"name": "img_000009", "tier": 2}, {"name": "img_000002", "tier": None}]
    assert index["counts"] == {"in_sample": 6, "within_size": 5, "screened": 4, "used": 2, "roots": 2}
    assert [u["root"] for u in index["units"] if u["group"] == "human_bred"] == ["img_000003", "img_000005"]
    children = {(u["group"], u["name"], u["parent"]) for u in index["units"] if u["group"] != "human_bred"}
    assert children == {(g, f"{p}_{t}", p) for p in ("img_000003", "img_000005") for g, t in (("rewired", "r0"), ("rewired", "r1"), ("grown", "g0"))}
    stored = torch.load(out / "units" / "sweeps" / "rewired" / "img_000005_r1.pt", weights_only=True)
    assert stored["genome"] == toy(46).to_dict() and "sweep_embeddings" not in stored

    payloads: list[dict[str, Any]] = []
    real = run.forget_unit
    monkeypatch.setattr(run, "forget_unit", lambda p: (payloads.append(p), real(p))[1])
    run.main(_args("forget", out, sample))
    forget = json.loads((out / "forget_index.json").read_text())
    assert {(r["group"], r["name"]) for r in forget["runs"]} == {
        ("human_bred", "img_000003"), ("rewired", "img_000003_r0"),
        ("human_bred", "img_000005"), ("rewired", "img_000005_r0"), ("rewired", "img_000005_r1"), ("grown", "img_000005_g0")}
    assert all(r["treatment"] == "graph" and r["twin_seed"] is None for r in forget["runs"])
    # the stored rule: a rewiring with a second-tier task is used, one without a task is listed as excluded
    assert {s["name"]: s["tier"] for s in forget["selected"]}["img_000005_r0"] == 2
    assert {e["name"] for e in forget["excluded"]} == {"img_000003 (children)"} and len(forget["excluded"]) == 2
    assert all(p["settings"]["loss_render"] == "rectangle" and p["settings"]["cycles"] == 1 for p in payloads)
    # no genome in a file that git would track
    for p in out.rglob("*.json"):
        assert '"connections"' not in p.read_text(encoding="utf-8")

    payloads.clear()
    with pytest.raises(SystemExit, match="--resume"):
        run.main(_args("forget", out, sample))
    (out / "units" / "forget" / "grown" / "img_000005_g0__graph.json").unlink()
    run.main(_args("forget", out, sample, "--resume"))
    assert [p["name"] for p in payloads] == ["img_000005_g0"]


def test_all_networks_are_used_when_fewer_than_sixty_qualify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, sample = tmp_path / "out", write_sample(tmp_path)
    run.main(_args("sweeps", out, sample))
    index = json.loads((out / "sweeps_index.json").read_text())
    assert index["counts"] == {"in_sample": 6, "within_size": 5, "screened": 5, "used": 3, "roots": 3}
    assert "3 of 60" in capsys.readouterr().out


def test_a_rewiring_that_the_sample_lacks_counts_like_one_without_a_task(tmp_path: Path, two_networks: None) -> None:
    out, sample = tmp_path / "out", write_sample(tmp_path)
    content = json.loads(sample.read_text())
    content["networks"][4]["rewirings"] = content["networks"][4]["rewirings"][:1]
    sample.write_text(json.dumps(content))
    run.main(_args("sweeps", out, sample))
    run.main(_args("forget", out, sample))
    forget = json.loads((out / "forget_index.json").read_text())
    assert {"group": "rewired", "name": "img_000005 (children)", "reason": "1 of 2 with an admissible sweep"} in forget["excluded"]


def test_human_bred_refuses_the_default_folder_and_foreign_units(tmp_path: Path, two_networks: None) -> None:
    sample = write_sample(tmp_path)
    default = run.build_parser().get_default("output_dir")
    for stage in ("sweeps", "forget"):
        with pytest.raises(SystemExit, match="default folder"):
            run.main(_args(stage, Path(run.REPO_ROOT / default), sample))
    assert run.main(_args("sweeps", tmp_path / "a", sample)) is None

    with pytest.raises(SystemExit, match="default folder"):  # the stored groups without twins
        run.main(["--stage", "forget", "--graph-only", "--cycles", "10"])
    first = (tmp_path / "a" / "sweeps_index.json").read_text()
    run.main(_args("sweeps", tmp_path / "a", sample, "--resume"))
    again = json.loads((tmp_path / "a" / "sweeps_index.json").read_text())
    assert _strip(again) == _strip(json.loads(first))

    # another setting of the screening, a second start without --resume, another sample
    with pytest.raises(SystemExit, match="other settings"):
        run.main(_args("sweeps", tmp_path / "a", sample, "--delta", "0.5", "--resume"))
    with pytest.raises(SystemExit, match="--resume"):
        run.main(_args("sweeps", tmp_path / "a", sample))
    changed = json.loads(sample.read_text())
    changed["networks"].reverse()
    (tmp_path / "b.json").write_text(json.dumps(changed))
    with pytest.raises(SystemExit, match="other settings"):
        run.main(_args("sweeps", tmp_path / "a", tmp_path / "b.json", "--resume"))

    # another number of cycles; the units decide, since an interrupted run has no index
    run.main(_args("forget", tmp_path / "a", sample))
    (tmp_path / "a" / "forget_index.json").unlink()
    for more in (["--cycles", "2"], ["--full-picture"]):
        with pytest.raises(SystemExit, match="other settings"):
            run.main(_args("forget", tmp_path / "a", sample, "--resume", *more))

    # another group, in both directions
    foreign = tmp_path / "stored"
    (foreign / "units" / "sweeps" / "picbreeder").mkdir(parents=True)
    with pytest.raises(SystemExit, match="another group"):
        run.main(_args("sweeps", foreign, sample, "--resume"))
    for stage in ("sweeps", "forget"):
        with pytest.raises(SystemExit, match="another group"):
            run.main(["--stage", stage, "--output-dir", str(tmp_path / "a")])


def test_human_bred_refuses_twins_more_than_eight_processes_and_a_wrong_sample(tmp_path: Path) -> None:
    out, sample = tmp_path / "out", write_sample(tmp_path)
    forget = _args("forget", out, sample)
    with pytest.raises(SystemExit, match="--graph-only"):
        run.main([a for a in forget if a != "--graph-only"])
    with pytest.raises(SystemExit, match="8"):
        run.main(forget + ["--workers", "9"])
    with pytest.raises(SystemExit, match="8"):
        run.main(_args("sweeps", out, sample, "--num-threads", "9"))
    with pytest.raises(SystemExit, match="rewired-per-genome"):
        run.main(forget + ["--rewired-per-genome", "3"])
    broken = json.loads(sample.read_text())
    broken["networks"][1]["num_hidden"] = 4
    (tmp_path / "broken.json").write_text(json.dumps(broken))
    with pytest.raises(SystemExit, match="img_000003"):
        run.main(_args("sweeps", out, tmp_path / "broken.json"))
    with pytest.raises(SystemExit, match="absent"):
        run.main(_args("sweeps", out, tmp_path / "absent.json"))
    assert not out.exists()


def test_dry_run_of_both_stages_writes_nothing(tmp_path: Path, two_networks: None, capsys: pytest.CaptureFixture[str]) -> None:
    out, sample = tmp_path / "out", write_sample(tmp_path)
    run.main(_args("sweeps", out, sample, "--dry-run"))
    text = capsys.readouterr().out
    assert "5 with at most 35 hidden nodes" in text and "READY: yes" in text and not out.exists()
    run.main(_args("forget", out, sample, "--dry-run"))
    assert "READY: no" in capsys.readouterr().out and not out.exists()
    run.main(_args("sweeps", out, sample))
    before = sorted(p.name for p in out.rglob("*"))
    run.main(_args("forget", out, sample, "--dry-run"))
    text = capsys.readouterr().out
    assert "6 runs" in text and "NOT THE PROTOCOL" in text and "READY: yes" in text
    assert sorted(p.name for p in out.rglob("*")) == before


# --- the analysis -----------------------------------------------------------------------------------------------------

ana = _load("analyze_human_bred_forgetting")


def fake_run(out: Path, own: list[float], rewired: list[list[float | None]], grown: list[float | None], per_root: int = 1, **changes: Any) -> None:
    """Units whose log10 of held-out error over requested change has the given values; ``None``: no task."""
    settings = {**ana.PROTOCOL, **changes}
    sweeps, runs, excluded = [], [], []

    def _unit(group: str, name: str, parent: str | None, value: float | None) -> None:
        sweeps.append({"group": group, "name": name, "parent": parent, **({} if parent else {"root": f"root_{len(sweeps) // 4 // per_root}"})})
        if value is None:
            excluded.append({"group": group, "name": f"{parent} (children)", "reason": "0 of 1 with an admissible sweep"})
            return
        path = f"units/forget/{group}/{name}__graph.json"
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        f = 0.05 * 10.0**value
        cycles = int(settings["cycles"])
        (out / path).write_text(json.dumps({
            "group": group, "name": name, "parent": parent, "treatment": "graph", "tier": 1, "settings_key": "k", "wall_s": 60.0, "task": {"inside_mse": 0.05},
            "report": {"cycles": cycles, "val_mse_initial": 0.0, "val_mse_per_cycle": [0.5 * f, 1.5 * f] * (cycles // 2), "threshold_rate": 1.0}}))
        runs.append({"group": group, "name": name, "parent": parent, "treatment": "graph", "path": path})

    for i, (o, rs, g) in enumerate(zip(own, rewired, grown)):
        name = f"img_{i:06d}"
        _unit("human_bred", name, None, o)
        for k, r in enumerate(rs):
            _unit("rewired", f"{name}_r{k}", name, r)
        _unit("grown", f"{name}_g0", name, g)
    counts = {"in_sample": 150, "within_size": 90, "screened": 80, "used": len(own)}
    (out / "sweeps_index.json").write_text(json.dumps({"settings": settings, "settings_key": "s", "units": sweeps, "counts": counts, "skipped": [{"name": "a", "tier": 2}, {"name": "b", "tier": None}]}))
    (out / "forget_index.json").write_text(json.dumps({"settings": {**settings, "sweeps_settings_key": "s"}, "settings_key": "k", "runs": runs, "excluded": excluded}))


def fake_stored(folder: Path) -> Path:
    """Stored units of the three released networks that give the figures of the protocol after ten of thirty cycles."""
    for name, value in ana.STORED_TEN_CYCLES.items():
        for group, unit, v in (("picbreeder", name, value), ("rewired", f"{name}_r000", -0.2), ("rewired", f"{name}_r004", 0.2)):
            path = folder / "units" / "forget" / group / f"{unit}__graph.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"task": {"inside_mse": 0.1}, "report": {"val_mse_per_cycle": [0.1 * 10.0**v] * 10 + [9.0] * 20}}))
    return folder


def _analyze(out: Path, stored: Path) -> dict[str, Any]:
    ana.main(["--output-dir", str(out), "--stored-dir", str(stored)])
    return json.loads((out / "analysis.json").read_text())


def test_random_sign_vectors_agree_with_the_exact_test() -> None:
    d = np.random.default_rng(3).normal(0.4, 1.0, size=12)
    p = ana.random_sign_flip(d, draws=1_000_000, seed=5)
    assert p == pytest.approx(exact_sign_flip_test(d)["p_two_sided"], abs=0.002)
    assert p == ana.random_sign_flip(d, draws=1_000_000, seed=5)
    assert ana.random_sign_flip(np.ones(40), draws=1000, seed=1) == pytest.approx(1 / 1001)
    assert ana.random_sign_flip(np.zeros(5), draws=100, seed=1) == 1.0
    assert ana.SIGN_VECTORS == 1_000_000


@pytest.mark.parametrize("lo,hi,verdict", [(0.1, 0.5, "supported"), (-0.1, 0.5, "undecided"), (-0.1, 0.30, "refuted"), (0.1, 0.30, "refuted"),
                                           (-0.5, -0.1, "refuted"), (0.0, 0.31, "undecided")])
def test_decision_rule(lo: float, hi: float, verdict: str) -> None:
    assert ana.decide(lo, hi) == verdict


def test_the_analysis_recovers_planted_leads_and_uses_only_full_pairs(tmp_path: Path) -> None:
    out, stored = tmp_path / "out", fake_stored(tmp_path / "stored")
    rng = np.random.default_rng(0)
    own = [float(v) for v in rng.normal(-1.0, 0.1, 60)]
    rewired: list[list[float | None]] = [[o + 0.6 + 0.2, o + 0.6 - 0.2 + float(e)] for o, e in zip(own, rng.normal(0, 0.1, 60))]
    grown: list[float | None] = [o + float(e) for o, e in zip(own, rng.normal(0, 0.1, 60))]
    rewired[7][1], rewired[8] = None, [None, None]
    grown[3] = None
    fake_run(out, own, rewired, grown)
    report = _analyze(out, stored)
    first = report["primary"]
    assert first["n"] == 58 and first["mean_own_minus_null"] == pytest.approx(-0.6, abs=0.03)
    assert first["lead_low"] < -first["mean_own_minus_null"] < first["lead_high"]
    assert first["verdict"] == "supported" and first["p_two_sided"] < 1e-5
    assert report["second_growth"]["n"] == 59 and abs(report["second_growth"]["mean_own_minus_null"]) < 0.05
    assert report["sensitivity"]["any_rewiring"]["n"] == 59
    assert report["protocol_design"] is True and not report["failed_checks"]
    text = (out / "REPORT.md").read_text(encoding="utf-8")
    assert text.index("CHECK 1") < text.index("PRIMARY") < text.index("VERDICT") < text.index("SECOND")


def test_the_founding_root_is_the_unit(tmp_path: Path) -> None:
    own = [-1.0 + 0.1 * (i % 3) for i in range(20)]
    fake_run(tmp_path / "out", own, [[o + 0.5 + 0.1 * (i % 4)] * 2 for i, o in enumerate(own)], [None] * 20, per_root=2)
    first = _analyze(tmp_path / "out", fake_stored(tmp_path / "stored"))["primary"]
    assert (first["n"], first["networks"]) == (10, 20)
    # pairs of 0.5 + 0.6 and 0.7 + 0.8 have the means 0.55 and 0.75
    assert first["mean_own_minus_null"] == pytest.approx(-0.65) and first["sd"] == pytest.approx(0.1 * math.sqrt(10 / 9))


def test_a_run_that_missed_its_targets_is_counted_and_left_out_of_a_sensitivity_reading(tmp_path: Path) -> None:
    out = tmp_path / "out"
    fake_run(out, [-1.0] * 6, [[-0.5, -0.4 - 0.01 * i] for i in range(6)], [-1.0] * 6)
    path = out / "units" / "forget" / "rewired" / "img_000002_r1__graph.json"
    unit = json.loads(path.read_text())
    unit["report"]["threshold_rate"] = 0.1
    path.write_text(json.dumps(unit))
    report = _analyze(out, fake_stored(tmp_path / "stored"))
    assert report["described"]["rewired"]["missed_targets"] == 1 and report["described"]["human_bred"]["missed_targets"] == 0
    assert report["primary"]["n"] == 6 and report["sensitivity"]["targets_reached"]["n"] == 5


def test_a_link_of_weight_zero_is_no_task_in_a_new_run() -> None:
    base = {"area_fraction": 0.1, "outside_mse": 0.0, "sign": 1}
    records = [{**base, "conn_idx": 0, "weight": 0.0, "inside_mse": 0.2}, {**base, "conn_idx": 1, "weight": -0.5, "inside_mse": 0.1}]
    assert run.select_task(records)[0]["conn_idx"] == 0  # the stored rule
    assert run.select_task(records, run.LIVE_TASK_TIERS)[0]["conn_idx"] == 1
    assert run.select_task(records[:1], run.LIVE_TASK_TIERS) == (None, None)


def toy_with_a_frozen_link(seed: int) -> Genome:
    """The made-up graph with weight zero on the link that is its task."""
    genome, renderer = toy(seed), CPPNRenderer(_cfg(), device=torch.device("cpu"))
    task = run.select_task(cf.screen_single_weight_sweeps(genome, renderer, render_size=SIZE))[0]
    cf.get_sorted_enabled_connections(genome)[task["conn_idx"]].weight = 0.0
    return genome


def test_no_run_of_the_new_group_has_a_frozen_link_as_its_task(tmp_path: Path, two_networks: None) -> None:
    renderer = CPPNRenderer(_cfg(), device=torch.device("cpu"))
    frozen = {seed: toy_with_a_frozen_link(seed) for seed in (6, 25, 38)}
    for seed, tier in ((6, 1), (25, 1), (38, 2)):  # under the stored rule the frozen link stays the task
        task, found = run.select_task(cf.screen_single_weight_sweeps(frozen[seed], renderer, render_size=SIZE))
        assert task["weight"] == 0.0 and found == tier
    networks = [_entry("img_000001", frozen[38], (6, 11, 25), (6, 11, 25)), _entry("img_000002", frozen[6], (6, 11, 25), (6, 11, 25)),
                _entry("img_000003", toy(11), (6, 11, 25), (6, 11, 25))]
    networks[1]["rewirings"][0], networks[2]["growths"][0] = frozen[25].to_dict(), frozen[6].to_dict()
    sample, out = tmp_path / "sample.json", tmp_path / "out"
    sample.write_text(json.dumps({"settings": {}, "networks": networks}), encoding="utf-8")
    run.main(_args("sweeps", out, sample))
    assert json.loads((out / "sweeps_index.json").read_text())["skipped"] == [{"name": "img_000001", "tier": None}]
    run.main(_args("forget", out, sample))
    weights = {p.stem: json.loads(p.read_text())["task"]["weight"] for p in (out / "units" / "forget").rglob("*.json")}
    assert {"img_000002__graph", "img_000002_r0__graph", "img_000003_g0__graph"} <= set(weights) and all(w != 0.0 for w in weights.values())


def test_no_new_run_of_the_stored_groups_has_a_frozen_link_as_its_task(tmp_path: Path) -> None:
    settings = {"render_size": SIZE, "num_gradations": 2, "delta": 1.0, "max_conns": 1, "box_mass": 0.95, "box_pad": 1}
    units = []
    for group, name, parent, genome in (("picbreeder", "toy", None, toy(11)), ("rewired", "toy_r000", "toy", toy_with_a_frozen_link(6)),
                                        ("rewired", "toy_r001", "toy", toy(46))):
        path = f"units/sweeps/{group}/{name}.pt"
        for folder in ("stored", "new"):
            (tmp_path / folder / path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(run.sweep_unit(genome, _cfg(), group, name, settings, None), tmp_path / folder / path)
        units.append({"group": group, "name": name, "parent": parent, "path": path})
    common = ["--stage", "forget", "--cycles", "1", "--twin-steps", "2", "--rewired-per-genome", "2", "--picbreeder-twin-seeds", "1"]

    def _run(folder: str, *more: str) -> dict[str, dict[str, Any]]:
        out = tmp_path / folder
        (out / "sweeps_index.json").write_text(json.dumps({"settings": settings, "settings_key": "toy", "units": units}), encoding="utf-8")
        run.main([*common, "--output-dir", str(out), *more])
        return {p.stem: json.loads(p.read_text()) for p in (out / "units" / "forget").rglob("*.json")}

    stored = _run("stored", "--allow-zero-weight-tasks")
    assert stored["toy_r000__graph"]["task"]["weight"] == 0.0
    # The rewiring alone, with the seeds and file names of the full run, under the present rule.
    new = _run("new", "--only", "toy_r000")
    assert set(new) == {k for k in stored if k.startswith("toy_r000__")} and len(new) == 2
    assert all(u["task"]["weight"] != 0.0 for u in new.values())
    assert (tmp_path / "new" / "forget_index_partial.json").exists() and not (tmp_path / "new" / "forget_index.json").exists()
    # A run under the present rule stays out of a folder of the stored rule, and does not replace units of its own.
    for folder, reason in (("stored", "other settings"), ("new", "--resume")):
        with pytest.raises(SystemExit, match=reason):
            _run(folder)


def test_a_small_lead_is_refuted_with_its_size_and_departures_are_marked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    own = [-1.0 + 0.01 * (i % 5) for i in range(20)]
    fake_run(out, own, [[o + 0.1 + 0.01 * (i % 3)] * 2 for i, o in enumerate(own)], [None] * 20, cycles=30)
    report = _analyze(out, tmp_path / "nowhere")
    text = capsys.readouterr().out
    verdict = next(line for line in text.splitlines() if line.startswith("VERDICT"))
    assert "refuted" in verdict and "both criteria" in verdict and "factor 1.29" in verdict
    assert "CHECK 2 failed" in verdict and "NOT THE PROTOCOL" in verdict and "cycles 30" in verdict
    assert "20 of 60" in text and "80 screened" in text and report["protocol_design"] is False
    assert "SECOND" in text and "not computed" in text


def test_the_analysis_refuses_an_incomplete_or_mixed_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out"
    fake_run(out, [-1.0, -1.1, -0.9], [[-0.5, -0.4]] * 3, [-1.0] * 3)
    unit = out / "units" / "forget" / "grown" / "img_000001_g0__graph.json"
    good = unit.read_text()
    unit.write_text(json.dumps({**json.loads(good), "settings_key": "other"}))
    with pytest.raises(SystemExit, match="img_000001_g0"):
        _analyze(out, tmp_path)
    unit.unlink()
    with pytest.raises(SystemExit, match="img_000001_g0"):
        _analyze(out, tmp_path)
    unit.write_text(good)
    capsys.readouterr()
    ana.main(["--output-dir", str(out), "--dry-run"])
    text = capsys.readouterr().out
    assert "READY: yes" in text and "PRIMARY" not in text and "VERDICT" not in text and not (out / "analysis.json").exists()


def test_protocol_settings_of_the_two_scripts_agree() -> None:
    args = run.build_parser().parse_args(["--group", "human_bred", "--graph-only", "--cycles", "10", "--rewired-per-genome", "2"])
    index = {"settings": run.human_sweep_settings(args, []), "settings_key": "s"}
    merged = {**index["settings"], **run.forget_settings(args, index)}
    assert {k: merged[k] for k in ana.PROTOCOL} == ana.PROTOCOL


def test_the_stored_runs_give_the_figures_of_the_protocol() -> None:
    stored = next((p / ana.DEFAULT_STORED for p in (ROOT, *ROOT.parents) if (p / ana.DEFAULT_STORED / "forget_index.json").exists()), None)
    if stored is None:
        pytest.skip("the stored runs are not on this machine")
    assert ana.stored_ten_cycles(stored) == pytest.approx(ana.STORED_TEN_CYCLES, abs=0.006)
