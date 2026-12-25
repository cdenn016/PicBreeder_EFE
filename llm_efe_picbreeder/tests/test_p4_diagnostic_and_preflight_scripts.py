"""The single-seed diagnostic keeps its stored results and reads every site where it is deployed; the preflight passes its guard setting.

Tiny random-init models and stubs only; no pretrained model is loaded.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from test_p4_equal_gain import _load_script
from test_stage2_p4_controls import _tiny_runner

from llm_efe_picbreeder.plasticity.dark_matter_audit import SafeTailEvaluator
from llm_efe_picbreeder.plasticity.trigger_routing import fit_layer_background_stats

torch.set_num_threads(2)
diag = _load_script("run_p4_plasticity_diag")
D, SITES = 8, (1, 2)


def test_stored_results_of_the_diagnostic_are_replaced_on_request_only(tmp_path: Path) -> None:
    arms = tmp_path / "arms"
    diag.stop_before_overwriting(tmp_path, "now", resume=False)  # an empty folder
    arms.mkdir()
    (arms / "a.json").write_text(json.dumps({"run_fingerprint": "now"}), encoding="utf-8")
    diag.stop_before_overwriting(tmp_path, "now", resume=True)  # an interrupted run is continued
    with pytest.raises(SystemExit, match="1 stored arms"):
        diag.stop_before_overwriting(tmp_path, "now", resume=False)
    (arms / "b.json").write_text(json.dumps({"run_fingerprint": "of an earlier version of the script"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="b.json"):
        diag.stop_before_overwriting(tmp_path, "now", resume=True)
    (arms / "b.json").unlink()
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--rerender"):
        diag.stop_before_overwriting(tmp_path, "now", resume=True)
    assert diag.parse_args([]).overwrite is False and diag.parse_args(["--overwrite"]).overwrite is True


def test_deeper_sites_are_read_on_the_states_they_receive(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = _tiny_runner(d_model=D, num_layers=4, hook_layer=SITES[0])
    gen = torch.Generator().manual_seed(2)
    cache = runner.cache_prefix(torch.randint(3, 60, (3, 9), generator=gen), compute_base_tail=False)
    states = runner.model(input_ids=cache.input_ids, attention_mask=cache.attention_mask, output_hidden_states=True).hidden_states
    pack = {
        "cache": cache,
        "h_layers": {x: states[x + 1].detach() for x in SITES},
        "pp": torch.tensor([[4, 5]] * 3),
        "pv": torch.ones(3, 2, dtype=torch.bool),
    }
    banks: dict[int, Any] = {}
    for x in SITES:
        bg = fit_layer_background_stats(x, pack["h_layers"][x], cache.content_mask)
        banks[x] = diag.ModularTriggerGraftBank(bg, mode="free_val", read_rank=2, rho_cap=0.5)
        mod = banks[x].add_task_module(torch.randn(D, generator=gen), -100.0, 1.0, seed=x)  # open on every token
        with torch.no_grad():
            for p in mod.parameters():
                p.add_(torch.randn(p.shape, generator=gen))
    seen: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for x, b in banks.items():
        b.register_forward_hook(lambda _m, args, out, _x=x: seen.update({_x: (args[0], out - args[0])}))
    SafeTailEvaluator(runner)._run_tail_once(pack["h_layers"][1], cache, layer_grafts=banks, last_k=2)  # the evaluated forward
    evaluated = dict(seen)

    got = diag.deployed_site_states(runner, banks, pack)
    assert all(torch.equal(got[x], evaluated[x][0]) for x in SITES)
    assert torch.equal(got[1], pack["h_layers"][1]) and not torch.allclose(got[2], pack["h_layers"][2], atol=1e-3)

    audited: dict[str, list[torch.Tensor]] = {}

    def _shared(_sae: Any, _atoms: Any, _h: Any, dh: list[torch.Tensor], **_: Any) -> dict[str, Any]:
        audited.setdefault(key, []).extend(dh)
        return {}

    monkeypatch.setattr(diag, "_shared_compute_dark_matter_audit", _shared)
    monkeypatch.setattr(diag, "_legacy_dark_matter_stats", lambda s: s)
    atoms = {x: [{m: torch.zeros(1, D) for m in diag._DM_M_VALUES}] for x in SITES}
    for key, kw in (("stored", {}), ("corrected", {"runner": runner})):
        diag.compute_dark_matter_audit(dict.fromkeys(SITES), atoms, banks, [pack], **kw)
    want = evaluated[2][1][torch.arange(3).unsqueeze(1), pack["pp"]].reshape(-1, D)
    assert torch.allclose(audited["corrected"][1], want, atol=1e-4) and not torch.allclose(audited["stored"][1], want, atol=1e-3)
    assert torch.equal(audited["corrected"][0], audited["stored"][0])


@pytest.mark.parametrize("check, setting", [("_check_gemma3_preflight", None), ("_check_gemma2_preflight", None), ("_check_gemma3_preflight", True)])
def test_the_preflight_uses_the_guard_of_its_config(monkeypatch: pytest.MonkeyPatch, check: str, setting: bool | None) -> None:
    pre = _load_script("run_p4_phase0_preflight")
    cfg: dict[str, Any] = {"model": {"model_id": "tiny", "hook_layer": 1, "hook_site": "resid_post", "deeper_layer": 2}}
    if setting is not None:
        cfg["evaluation"] = {"keep_reproduced_outliers": setting}
    seen: dict[str, Any] = {}

    class _Built(Exception):
        pass

    def _guard(*_: Any, **kw: Any) -> None:
        seen.update(kw)
        raise _Built

    monkeypatch.setattr(pre.CachedTailRunner, "from_pretrained", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(pre, "SafeTailEvaluator", _guard)
    with pytest.raises(_Built):
        getattr(pre, check)(cfg, None, None)
    assert seen["keep_reproduced_outliers"] is bool(setting)
