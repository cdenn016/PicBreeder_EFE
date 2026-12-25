"""The released model as a loader option, reused factorizations, and the two one-time measurements, on tiny Gemma models."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("USE_TF", "0")  # before transformers is imported

import pytest
import torch
from test_p3_matched_curve_and_scoring import D_MODEL, G2, SCRIPTS_DIR, VOCAB, _load_script, _tiny, _Tokenizer
from test_p3_resume_retention_and_reports import CONFIGS, _gemma2_checkpoint
from transformers import AutoModelForCausalLM, Gemma2Config, Gemma2ForCausalLM, Gemma3ForCausalLM, Gemma3TextConfig

from efe_picbreeder import provenance
from llm_efe_picbreeder.grafting import CachedTailRunner, base_left_svd, compute_intruder_dimension_svd, compute_kl_divergence, tail_runner
from llm_efe_picbreeder.grafting import p3_suite_a_protocol as A
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection


def _saved_model(folder: Path, *, cap: float | None) -> str:
    """A tiny model on disk: Gemma-2 with a soft cap on the attention logits, or Gemma-3, which has none."""
    torch.manual_seed(7)
    common = dict(
        vocab_size=VOCAB, hidden_size=D_MODEL, intermediate_size=48, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        sliding_window=64, query_pre_attn_scalar=0.01,  # large attention logits, on which the cap acts
    )
    if cap is None:
        model: Any = Gemma3ForCausalLM(Gemma3TextConfig(**common, layer_types=["sliding_attention", "sliding_attention", "full_attention"]))
    else:
        model = Gemma2ForCausalLM(Gemma2Config(**common, final_logit_softcapping=30.0, attn_logit_softcapping=cap))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("q_proj.weight", "k_proj.weight")):
                p.mul_(8.0)
    model.save_pretrained(folder)
    return str(folder)


@pytest.fixture()
def _words(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tail_runner.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tokenizer())


class _DecodingTokenizer(_Tokenizer):
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"t{i}" for i in ids if i > 2)


TEXTS = [" ".join(f"w{i}{j}" for j in range(30)) for i in range(4)]


def _logits(runner: CachedTailRunner) -> torch.Tensor:
    return runner.cache_prefix_texts(TEXTS, max_length=40, compute_base_tail=True, last_k=4).base_logits.float()


@pytest.mark.parametrize("cap", [2.0, None])
def test_exact_loading_computes_the_released_model(cap: float | None, _words: None, tmp_path: Path) -> None:
    path = _saved_model(tmp_path, cap=cap)
    kw: dict[str, Any] = dict(hook_layer=0, deeper_layer=1)
    as_run, exact = CachedTailRunner.from_pretrained(path, **kw), CachedTailRunner.from_pretrained(path, exact=True, **kw)
    freqs = lambda r: {n: b for n, b in r.model.named_buffers() if n.endswith("inv_freq")}  # noqa: E731
    assert as_run.model.config._attn_implementation == "sdpa" and {b.dtype for b in freqs(as_run).values()} == {torch.bfloat16}  # the stored runs
    assert exact.model.config._attn_implementation == ("sdpa" if cap is None else "eager") and exact.dtype == torch.bfloat16
    released = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation=exact.model.config._attn_implementation).eval()
    want = dict(released.named_buffers())
    assert freqs(exact) and all(b.dtype == torch.float32 and torch.equal(b, want[n]) for n, b in freqs(exact).items())

    cache = exact.cache_prefix_texts(TEXTS, max_length=40, compute_base_tail=True, last_k=4)
    with torch.no_grad():
        full = released(input_ids=cache.input_ids, attention_mask=cache.attention_mask).logits[:, -4:].float()
    off = float((cache.base_logits.float() - full).abs().max())
    assert off < 0.1 * float((_logits(as_run) - full).abs().max())  # the stored loader computes another model
    if cap is not None:  # each part can be set alone
        one = CachedTailRunner.from_pretrained(path, attn_implementation="eager", keep_rotary_dtype=False, **kw)
        assert one.model.config._attn_implementation == "eager" and {b.dtype for b in freqs(one).values()} == {torch.bfloat16}


def test_exact_model_is_one_config_key_of_both_suites(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    text = (CONFIGS / "p3_gemma2_2b_full.yaml").read_text(encoding="utf-8")
    cfg = tmp_path / "exact.yaml"
    cfg.write_text(text.replace("experiment:\n", "experiment:\n  exact_model: true\n", 1), encoding="utf-8")
    g2 = _load_script(G2)
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(g2, "CachedTailRunner", SimpleNamespace(from_pretrained=lambda *a, **k: seen.append(k)))
    prints = []
    for path in (CONFIGS / "p3_gemma2_2b_full.yaml", cfg):
        args = g2.parse_args(["--config", str(path)])
        g2.load_model(args)
        prints.append(g2.compute_run_fingerprint("b2", 42, args, None)["components"].get("exact_model"))
        protocol = A.parse_suite_a_args(A.GEMMA2_2B_SPEC, ["--config", str(path)]).protocol
        assert protocol.exact_model is args.exact_model and ("exact_model" in protocol.fingerprint_dict()) is args.exact_model
    assert [k.get("exact", False) for k in seen] == [False, True] and prints == [None, True]


def test_reused_factors_and_log_probabilities_change_no_value() -> None:
    gen = torch.Generator().manual_seed(0)
    base = torch.randn(12, 9, generator=gen)
    cache: dict[str, Any] = {}
    for _ in range(2):
        adapted = base + 0.3 * torch.randn(12, 9, generator=gen)
        assert compute_intruder_dimension_svd(base, adapted, base_svd=base_left_svd(cache, "q", base)) == compute_intruder_dimension_svd(base, adapted)
    assert set(cache) == {"q"} and base_left_svd(None, "q", base) is None
    a, b = torch.randn(3, 4, VOCAB, generator=gen), torch.randn(3, 4, VOCAB, generator=gen)
    mask = torch.rand(3, 4, generator=gen) > 0.3
    again = compute_kl_divergence(a, b, mask, log_probs=(torch.log_softmax(a, -1), torch.log_softmax(b, -1)))
    plain = compute_kl_divergence(a, b, mask)
    assert {k: v for k, v in again.items() if isinstance(v, float)} == {k: v for k, v in plain.items() if isinstance(v, float)}


@pytest.fixture()
def _one_code_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both starts of a test run the same code, also while files of the checkout are being edited."""
    monkeypatch.setitem(provenance._STATE_AT_START, Path(A.REPO_ROOT).resolve(), {"git_commit": "c" * 40, "git_dirty": False, "code_diff_sha256": None})


def _script(name: str) -> Any:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    module = __import__(name)
    torch.set_num_threads(2)
    return module


def test_loader_measurement_on_a_tiny_model(_words: None, _one_code_state: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = _script("measure_p3_loader_properties")
    path = _saved_model(tmp_path / "model", cap=2.0)
    spec = dataclasses.replace(A.GEMMA2_2B_SPEC, model_id=path, expected_hook_layer=0, expected_deeper_layer=1)
    monkeypatch.setattr(m, "SPECS", {"gemma2_2b": spec})
    prompts = m.build_prompts(use_wikitext=False)
    assert {k: len(v) for k, v in prompts.items()} == {"suite_a_val": 64, "suite_b2_val": 96, "off_topic_val": 32}
    monkeypatch.setattr(m, "build_prompts", lambda: {k: v[:6] for k, v in prompts.items()})
    white = FrozenWhiteningProjection(r_rogue=2, d_out=16, eta_shrinkage=0.10).fit(torch.randn(200, D_MODEL, generator=torch.Generator().manual_seed(1)))
    (tmp_path / "p3_phase0_sanity").mkdir()
    torch.save({"whitening_hook_state_dict": white.state_dict()}, tmp_path / "p3_phase0_sanity" / "gemma2_2b_artifacts.pt")
    argv = ["--paper3-root", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--models", "gemma2_2b", "--num-threads", "1"]
    assert m.main([*argv, "--dry-run"]) == 0 and not (tmp_path / "out").exists()
    capsys.readouterr()
    assert m.main(argv) == 0
    text = capsys.readouterr().out
    assert "DOES NOT HOLD" not in text and text.index("holds: equal passes") < text.index("| Mean KL")  # checks are printed before the differences
    units = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert set(units) == {"gemma2_2b bfloat16", "gemma2_2b float32"}
    fp32 = {n: v["groups"].get("suite_a_val") for n, v in units["gemma2_2b float32"]["variants"].items()}
    assert set(fp32) == {"as_run", "equal_pass", "eager_without_cap", "soft_cap", "bfloat16_rotary"}
    assert fp32["equal_pass"]["mean_kl"] == 0.0 and fp32["equal_pass"]["top1_changed"] == 0.0
    noise = fp32["eager_without_cap"]["mean_kl"]
    assert noise < 1e-6 and fp32["soft_cap"]["mean_kl"] > 1e-4 and fp32["bfloat16_rotary"]["mean_kl"] > 10 * max(noise, 1e-9)
    ce = fp32["soft_cap"]
    assert ce["cross_entropy_change"] == pytest.approx(ce["cross_entropy"] - ce["cross_entropy_as_run"], abs=0.2) and ce["prompts"] == 6
    assert set(units["gemma2_2b bfloat16"]["variants"]) == {"as_run", "equal_pass", "eager_without_cap", "soft_cap", "float32_rotary", "released_model"}
    monkeypatch.setattr(m, "load_variant", None)  # a second start loads nothing
    assert m.main(argv) == 0
    assert [v.name for v in m.variants("bfloat16", False)] == ["as_run", "equal_pass", "eager_without_cap", "float32_rotary"]


def test_conditional_steering_measurement_on_a_tiny_model(_one_code_state: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m = _script("run_p3_cast_gain")
    g2, tiny = m.g2, _tiny(G2)
    monkeypatch.setattr(tiny.runner, "tokenizer", _DecodingTokenizer())
    data = g2.build_suite_a_dataset(seed=42, n_whitening_ref=256, use_wikitext=False)
    few = lambda d, n: {k: v[:n] for k, v in d.items()}  # noqa: E731
    data = dataclasses.replace(
        data, evo_v0=few(data.evo_v0, 2), evo_v1=few(data.evo_v1, 2), test_std=few(data.test_std, 1), test_para=few(data.test_para, 1), off_dormancy_train=data.off_dormancy_train[:6],
        off_test_wikitext=data.off_test_wikitext[:6],
    )
    monkeypatch.setattr(g2, "build_suite_a_dataset", lambda **k: data)
    monkeypatch.setattr(g2, "load_model", lambda args: tiny.runner)
    monkeypatch.setattr(g2, "CuratedAtomBank", SimpleNamespace(from_state_dict=lambda d: tiny.bank))
    monkeypatch.setattr(g2, "FrozenWhiteningProjection", SimpleNamespace(from_state_dict=lambda d: tiny.w_hook))
    fit, fits = g2.distill_random_sparse_to_t0_parity, []
    monkeypatch.setattr(g2, "distill_random_sparse_to_t0_parity", lambda *a, **k: (fits.append(1), fit(*a, **{**k, "steps": 2}))[1])
    ckpts, runs = tmp_path / "p3_suite_a_gemma2_2b" / "checkpoints", tmp_path / "p3_suite_b_gemma2_2b" / "runs"
    for d in (ckpts, runs, tmp_path / "p3_phase0_sanity"):
        d.mkdir(parents=True)
    _gemma2_checkpoint(ckpts)
    torch.save({"whitening_hook_state_dict": {}, "atom_bank": {}}, tmp_path / "p3_phase0_sanity" / "gemma2_2b_artifacts.pt")

    # a stored run of this arm, made by the Suite B functions at the gain of the graft
    args = g2.parse_args(["--config", str(CONFIGS / "p3_gemma2_2b_full.yaml"), "--num-threads", "1"])
    guard = g2.SanityGuardStats(eval_fp32_lm_head=True)
    b2 = g2.build_suite_b2_stream(data)
    packs = m.build_packs(tiny.runner, tiny.w_hook, data, b2, guard)
    x = packs["a_train"]["u_coords"][:16].reshape(-1, 16)
    w1 = g2.load_wave1_models(42, ckpts, tiny.bank, tiny.w_hook, tiny.runner, x, x)
    res, gens = g2.run_suite_b2_for_seed(
        42, tiny.runner, tiny.bank, tiny.w_hook, w1, b2, packs, tiny.atoms.T, g2._build_b2_gen_prompts(data, b2), {}, guard, only_arms=[m.ARM], **g2._b2_extra_kwargs(args)
    )
    arms = {m.ARM: res["arms"][m.ARM], m.GRAFT: res["arms"][m.ARM]}
    stored = {
        "seed": 42, "run_fingerprint": g2.compute_run_fingerprint("b2", 42, args, ckpts / "seed_42.pt"), "base_references": m.unedited_scores(packs), "generations": gens,
        "suite_b2": {"arms": arms, "b2_dormancy_cell": args.headline_dormancy_cell, "lr_grid": g2.P3B.lr_grid_record(args.b2_lr_grid, args.b2_lr_grid_mults, args.b2_lr_grid_arms)},
    }
    g2.atomic_write_json(runs / "seed_42.json", stored)
    before = (runs / "seed_42.json").read_bytes()
    fits.clear()

    assert m.parse_args([]).num_threads == 6  # as in the stored run
    out = tmp_path / "out"
    argv = ["--paper3-root", str(tmp_path), "--output-dir", str(out), "--seeds", "42", "--num-threads", "1", "--no-generation-audit"]
    assert m.main([*argv, "--dry-run"]) == 0 and not out.exists()
    capsys.readouterr()
    assert m.main(argv) == 0
    text = capsys.readouterr().out
    assert text.index("CHECK unedited texts") < text.index("CHECK stored gain") < text.index("| Mean over seeds")
    done = json.loads((out / "runs" / "seed_42.json").read_text(encoding="utf-8"))
    assert done["checks"]["unedited_texts_equal"] and not done["checks"]["unedited_scores_that_differ"] and done["checks"]["reproduction"]["equal"]
    assert done["arms"]["suite_a_gain"]["matrices"]["lift"] != done["arms"]["stored_gain"]["matrices"]["lift"]
    assert [done["arms"][g]["measurement_status"]["cast_gain"] for g in m.GAINS] == [0.15, 0.3]
    assert len(fits) == 1  # both gains use one set of the other arms, which this measurement does not run
    assert "can stand beside the new row" in text and (runs / "seed_42.json").read_bytes() == before
    monkeypatch.setattr(g2, "load_model", None)  # a second start only writes the summary again
    assert m.main(argv) == 0

    changed = json.loads(before)
    changed["suite_b2"]["arms"][m.ARM]["matrices"]["lift"][2][1] += 0.5
    rep = m.reproduction(done["arms"]["stored_gain"], changed["suite_b2"]["arms"][m.ARM])
    assert not rep["equal"] and rep["largest_difference"]["lift"] == pytest.approx(0.5)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert "cannot stand beside" in "\n".join(m.report_lines(summary, [{**done["checks"], "reproduction": rep}]))
