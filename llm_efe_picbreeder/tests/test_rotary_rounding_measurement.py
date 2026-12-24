"""Tests of the script that measures the rounding of the rotary frequencies, on a tiny random Gemma-3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from test_paper2_track2_corrections import _config, _script
from test_track2_engine import TinyMockTokenizer
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from llm_efe_picbreeder.teacher.concept_curator import CuratedConceptBank
from llm_efe_picbreeder.teacher.llm_sae_encoder import LLMTeacherSAEEncoder
from llm_efe_picbreeder.teacher.pure_sae import PureTorchSAE
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

torch.set_num_threads(1)
D, D_SAE = 16, 24


def _encoder(dtype: torch.dtype) -> LLMTeacherSAEEncoder:
    torch.manual_seed(0)
    cfg = Gemma3TextConfig(vocab_size=64, hidden_size=D, intermediate_size=24, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                           sliding_window=64, layer_types=["sliding_attention", "full_attention"], attn_implementation="eager")
    w = torch.nn.functional.normalize(torch.randn(D_SAE, D), dim=-1)
    sae = PureTorchSAE(W_enc=w.T.clone(), b_enc=torch.zeros(D_SAE), b_dec=torch.zeros(D), W_dec=w, kind="relu", apply_b_dec_to_input=False, center_input_mean=False)
    return LLMTeacherSAEEncoder(Gemma3ForCausalLM(cfg).eval(), TinyMockTokenizer(64), sae, hook_layer=0, hook_site="resid_post", dtype=dtype)


def _texts(n: int = 6) -> list[str]:
    return [" ".join(f"word{i}{j}" for j in range(20 + i)) for i in range(n)]


def test_the_frequencies_are_rounded_in_the_runs_and_restored_for_the_comparison() -> None:
    script = _script("measure_rotary_rounding")
    encoder, reference = _encoder(torch.bfloat16), _encoder(torch.float32)
    names = ("rotary_emb", "rotary_emb_local")
    exact = {n: getattr(reference.model.model, n).inv_freq for n in names}
    for n in names:
        rounded = getattr(encoder.model.model, n).inv_freq
        assert rounded.dtype == torch.bfloat16 and not torch.equal(rounded.float(), exact[n])
    assert script.set_float32_rotary(encoder.model) == 2
    for n in names:  # the global and the local embedding have different base frequencies
        assert torch.equal(getattr(encoder.model.model, n).inv_freq, exact[n])
    assert not torch.equal(exact["rotary_emb"], exact["rotary_emb_local"])
    assert encoder.model.lm_head.weight.dtype == torch.bfloat16


def test_the_measurement_reports_the_three_differences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script("measure_rotary_rounding")
    runs = tmp_path / "out" / "runs"
    runs.mkdir(parents=True)
    texts = _texts()
    for seed, part in ((1, texts[:4]), (2, texts[2:])):  # two texts occur twice
        (runs / f"full_seed{seed}.json").write_text(json.dumps({"top_elites": [{"realized_text": t} for t in part]}), encoding="utf-8")
    cfg = _config("phase3_sae_eot_ablation_corrected")
    cfg["experiment"]["output_dir"] = (tmp_path / "out").as_posix()
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps(cfg), encoding="utf-8")

    whitening = FrozenWhiteningProjection(r_rogue=1, d_out=6, eta_shrinkage=0.1)
    whitening.fit(torch.randn((60, D), generator=torch.Generator().manual_seed(1)))
    bank = CuratedConceptBank(pos_sae_indices=torch.arange(4), pos_scales=torch.ones(4), pos_frequencies=torch.full((4,), 0.05), pos_top_tokens=[["a"]] * 4,
                              neg_sae_indices=torch.tensor([4, 5]), neg_scales=torch.ones(2))
    monkeypatch.setattr(script.p3, "load_phase0_whitening_and_bank", lambda path: (whitening, bank, {}))
    monkeypatch.setattr(script, "load_encoder", lambda cfg, dtype, threads: _encoder(dtype))
    out = tmp_path / "new" / "rotary.json"

    def run() -> dict[str, Any]:
        monkeypatch.setattr("sys.argv", ["x", "--config", str(config), "--out", str(out), "--num-threads", "1"])
        script.main()
        return json.loads(out.read_text(encoding="utf-8"))

    result = run()
    assert (result["num_texts"], result["rotary_embeddings_replaced"]) == (6, 2)
    differences = result["differences"]
    assert list(differences) == ["as_run_minus_float32_rotary", "as_run_minus_float32_model", "float32_rotary_minus_float32_model"]
    assert all(0.0 < d["residual_relative_median"] <= d["residual_relative_max"] < 0.5 for d in differences.values())
    with pytest.raises(SystemExit, match="exists"):
        run()


def test_equal_scores_give_no_difference() -> None:
    script = _script("measure_rotary_rounding")
    s = {"residual": torch.randn(3, 2, 5), "margin": torch.tensor([[0.5, -0.1], [0.2, 0.1], [0.3, 0.0]]), "concept": torch.tensor([0, 0, 0]), "nll": torch.ones(3)}
    assert set(script.compare(s, s).values()) == {0.0}
    other = {**s, "margin": torch.tensor([[0.5, 0.6], [-0.2, 0.1], [0.3, 0.0]]), "concept": torch.tensor([1, 0, 0]), "nll": torch.tensor([1.0, 1.0, 3.0])}
    d = script.compare(other, s)
    assert (d["best_concept_changed"], d["margin_sign_changed"], d["nll_abs_max"], d["residual_relative_max"]) == (1, 1, 2.0, 0.0)
    assert d["margin_abs_max"] == pytest.approx(0.4)
