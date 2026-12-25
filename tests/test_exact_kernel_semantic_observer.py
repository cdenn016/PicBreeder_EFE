"""The exact kernel as the epistemic term of the semantic observer, and its way from a config file."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
import yaml

import efe_picbreeder.engine.branching_archive as ba
import efe_picbreeder.engine.cascading_exaptation as ce
from efe_picbreeder.config import ExperimentConfig, load_config
from efe_picbreeder.encoder.base import EncodedBatch
from efe_picbreeder.observer.exact_gp import ExactGpObserver
from efe_picbreeder.observer.semantic_efe import EoTSemanticEfeObserver

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))
from test_branching_efe import _make_orthogonal_prototypes  # noqa: E402
from test_cascading_exaptation import MockDualBackboneEncoder, _make_fast_exp_config, _make_mock_observer  # noqa: E402

DINO, CLIP, FEATURES = 6, 16, 16


def _observer(kernel: str) -> EoTSemanticEfeObserver:
    obj, abstract = _make_orthogonal_prototypes(8, 4, dim=CLIP, seed=1)
    return EoTSemanticEfeObserver(object_text_embeds=obj, abstract_text_embeds=abstract, dino_dim=DINO, clip_dim=CLIP, num_features=FEATURES,
                                  lengthscales=(0.5, 1.0), alpha_jit=0.0, seed=3, epistemic_kernel=kernel)


def _batch(n: int, seed: int) -> EncodedBatch:
    z = F.normalize(torch.randn((n, DINO), generator=torch.Generator().manual_seed(seed)), dim=-1)
    return EncodedBatch(embeddings=z, jitter_var=torch.zeros(n))


def test_the_exact_kernel_keeps_repeats_at_the_bottom_after_the_features_saturate() -> None:
    old, new = _batch(20 * FEATURES, 0), _batch(12, 1)
    mixed = EncodedBatch(embeddings=torch.cat([old.embeddings[-2:], new.embeddings]), jitter_var=torch.zeros(14))
    clip = F.normalize(torch.randn((14, CLIP), generator=torch.Generator().manual_seed(2)), dim=-1)
    standardized: dict[str, float] = {}
    for kernel in ("rff", "exact"):
        obs = _observer(kernel)
        obs.rff_observer.update(old)
        bald = obs.score_split(mixed, clip).raw_bald
        standardized[kernel] = float((bald[:2].mean() - bald.mean()) / bald.std())
        if kernel == "exact":
            reference = ExactGpObserver(embed_dim=DINO, lengthscales=(0.5, 1.0), alpha_jit=0.0)
            reference.update(old)
            assert torch.allclose(bald, reference.score(mixed).score.float(), atol=1e-6)
    assert standardized["exact"] < standardized["rff"] - 0.5


def test_a_state_belongs_to_its_kernel() -> None:
    first, second = _observer("exact"), _observer("exact")
    first.rff_observer.update(_batch(5, 0))
    second.load_state_dict(first.state_dict())
    probe = _batch(4, 9)
    assert torch.equal(first.rff_observer.score(probe).score, second.rff_observer.score(probe).score)
    with pytest.raises(ValueError, match="epistemic_kernel"):
        _observer("rff").load_state_dict(first.state_dict())
    stored = {k: v for k, v in _observer("rff").state_dict().items() if k != "epistemic_kernel"}  # a checkpoint of a stored run
    _observer("rff").load_state_dict(stored)
    with pytest.raises(ValueError, match="epistemic_kernel"):
        _observer("gp")


@pytest.mark.parametrize("module, runner", [(ba, "BranchingEvolutionRunner"), (ce, "CascadingExaptationRunner")])
def test_the_runners_pass_the_key_on(module: Any, runner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(module.EoTSemanticEfeObserver, "from_clip_model",
                        classmethod(lambda cls, **kw: (seen.append(kw["epistemic_kernel"]), _make_mock_observer())[1]))
    for i, kernel in enumerate(("rff", "exact")):
        cfg = _make_fast_exp_config(generations=1, pop_size=4)
        cfg.observer.epistemic_kernel = kernel
        assert ("epistemic_kernel" in cfg.to_dict()["observer"]) is (kernel == "exact")
        getattr(module, runner)(cfg=cfg, output_dir=tmp_path / str(i), encoder=MockDualBackboneEncoder(), archive_rank_by="eot_margin")
    assert seen == ["rff", "exact"]


def test_the_branching_script_offers_the_exact_kernel_and_the_bar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import run_branching_efe as script

    made: list[tuple[str, bool]] = []

    def _stop(cfg: ExperimentConfig, bar_elite_copies: bool, **_: Any) -> None:
        made.append((cfg.observer.epistemic_kernel, bar_elite_copies))
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "BranchingEvolutionRunner", _stop)
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"observer": {"epistemic_kernel": "exact"}}), encoding="utf-8")
    for extra in ([], ["--epistemic-kernel", "exact", "--bar-elite-copies"], ["--config", str(config)]):
        monkeypatch.setattr(sys, "argv", ["run_branching_efe.py", "--output-dir", str(tmp_path), "--config", str(ROOT / "configs/semantic_branching_efe.yaml"), *extra])
        with pytest.raises(KeyboardInterrupt):
            script.main()
    assert made == [("rff", False), ("exact", True), ("exact", False)]
    assert load_config(ROOT / "configs/semantic_branching_vitb16.yaml").observer.epistemic_kernel == "rff"
