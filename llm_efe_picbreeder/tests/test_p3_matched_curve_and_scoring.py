"""Suite B on tiny Gemma models: held-out curves, validation and static-steering scores, and the scoring rules of P3-H4 and P3-H5."""

from __future__ import annotations

import copy
import importlib.util
import math
import sys
import zlib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import Gemma2Config, Gemma2ForCausalLM, Gemma3ForCausalLM, Gemma3TextConfig

from llm_efe_picbreeder.diagnostics.layerize_dag import LayerizedDAG
from llm_efe_picbreeder.grafting import (
    SKILL_NAMES,
    CachedTailRunner,
    DenseMLPResidualAdapter,
    LoReFTAdapter,
    PromptContinuationItem,
    StaticSteeringBaseline,
    create_initial_graft_genome,
)
from llm_efe_picbreeder.grafting import baselines_graft as BG
from llm_efe_picbreeder.grafting import benchmark_suites as BS
from llm_efe_picbreeder.grafting import p3_suite_a_protocol as PA
from llm_efe_picbreeder.grafting import p3_suite_b_protocol as P
from llm_efe_picbreeder.grafting.sae_span_graft import port_graft_genome_to_layerized
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import TRACK1_ACTIVATION_NAME_TO_ID
from llm_efe_picbreeder.teacher.whitening import FrozenWhiteningProjection

SCRIPTS_DIR = Path(BG.__file__).resolve().parents[3] / "scripts"
G2, G3 = "run_p3_suite_b_gemma2", "run_p3_suite_b_gemma3"
VOCAB, D_MODEL = 64, 32
CELL = P.HEADLINE_DORMANCY_CELL_DEFAULT


def _load_script(name: str) -> ModuleType:
    mod_name = f"_p3b_curve_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    torch.set_num_threads(2)
    return mod


# ---------------------------------------------------------------------------
# Tiny Gemma models, one Suite A start and a small copy of the Suite B data
# ---------------------------------------------------------------------------


class _Tokenizer:
    """One token per word, from a hash of the word."""

    bos_token_id, eos_token_id, pad_token_id, padding_side = 1, 2, 0, "right"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [zlib.crc32(w.encode("utf-8")) % (VOCAB - 4) + 3 for w in str(text).split()] or [3]


def _model(name: str) -> nn.Module:
    torch.manual_seed(5)
    common = dict(
        vocab_size=VOCAB, hidden_size=D_MODEL, intermediate_size=48, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        sliding_window=16,
    )
    if name == G2:
        return Gemma2ForCausalLM(Gemma2Config(**common, final_logit_softcapping=30.0, attn_logit_softcapping=50.0)).eval().float()
    return Gemma3ForCausalLM(Gemma3TextConfig(**common, layer_types=["sliding_attention", "sliding_attention", "full_attention"])).eval().float()


def _items(tag: str, n: int, skills: tuple[int, ...] = (0,), *, answer: str = "") -> list[PromptContinuationItem]:
    """``n`` prompts of different length per skill; a common ``answer`` can be learned from other prompts."""
    return [
        PromptContinuationItem(k, SKILL_NAMES[k], tag, " ".join(f"{tag}{k}{i}{j}" for j in range(4 + i % 3)), answer or f"ans{k} is{i % 2} right{k} end{i % 3}")
        for k in skills
        for i in range(n)
    ]


class _Tiny:
    """Models, atoms, whitening and Suite A start of one script; ``b1`` and ``b2`` run its real Suite B functions."""

    def __init__(self, name: str) -> None:
        self.mod = _load_script(name)
        self.g2 = name == G2
        model, tok = _model(name), _Tokenizer()
        kw: dict[str, Any] = dict(hook_layer=0, hook_site="resid_post", deeper_layer=1)
        self.eval_runner = CachedTailRunner(copy.deepcopy(model), tok, dtype=torch.float32, **kw)
        self.runner = CachedTailRunner(model, tok, dtype=torch.bfloat16, **kw)
        gen = torch.Generator().manual_seed(3)
        self.atoms = torch.linalg.qr(torch.randn(D_MODEL, 8, generator=gen))[0].T.contiguous()
        self.bank = SimpleNamespace(decoder_atoms=self.atoms, num_atoms=8, rho_cal=0.15)
        ref = self.eval_runner.cache_prefix_texts([" ".join(f"ref{i}{j}" for j in range(8)) for i in range(24)], max_length=12, compute_base_tail=False)
        self.w_hook = FrozenWhiteningProjection(r_rogue=2, d_out=16, eta_shrinkage=0.10).fit(ref.hidden_at_hook[ref.content_mask].float())
        self.tasks = [
            SimpleNamespace(
                task_id=f"T{t}", primary_skills=((t - 1) % 8,), train=_items(f"tr{t}", 6, answer=f"go{t} to{t} it{t} now{t}"),
                val=_items(f"va{t}", 4, answer=f"go{t} to{t} it{t} now{t}"), test=_items(f"te{t}", 4, answer=f"go{t} to{t} it{t} now{t}"),
            )
            for t in range(1, 7)
        ]
        self.off = [" ".join(f"off{i}{j}" for j in range(7 + i % 3)) for i in range(5)]
        self.wiki = [" ".join(f"wiki{i}{j}" for j in range(7 + i % 3)) for i in range(5)]
        self.b1_items = {
            "b1_compat_train": _items("ct", 6, answer="yes that holds always"), "b1_incompat_train": _items("it", 6, answer="no that fails often"),
            "b1_compat_test": _items("ce", 4, answer="yes that holds always"), "b1_incompat_test": _items("ie", 4, answer="no that fails often"),
            "b1_untouched": _items("un", 1, tuple(range(1, 8))),
        }
        self.probe = [
            SimpleNamespace(prompt=f"q{i} r{i} s{i}", positive_continuation=f"good{i} one{i}", negative_continuation=f"bad{i} two{i}", category=c)
            for i, c in enumerate(["reasoning", "benign_refusal"] * 4)
        ]
        self.start = self._suite_a_start()

    def _suite_a_start(self) -> dict[str, Any]:
        genome = create_initial_graft_genome(init_hidden_nodes=4, init_weight_std=1.2)
        lay, diff, _, _ = port_graft_genome_to_layerized(genome, torch.randn(8, 16, generator=torch.Generator().manual_seed(1)))
        gen = torch.Generator().manual_seed(9)
        dense = {c: DenseMLPResidualAdapter(self.atoms, self.w_hook, capacity=c, seed=4) for c in ("matched_ufr", "matched_loreft")}
        for d in dense.values():
            with torch.no_grad():
                d.router.layers[-1].weight.mul_(20.0)
        return {
            "genome": genome, "lay": lay, "diff": diff, "dense": dense,
            "loreft": {r: LoReFTAdapter(d_model=D_MODEL, rank=r, seed=r) for r in (1, 4)},
            "cast": {"condition_vectors": torch.randn(8, 16, generator=gen), "thresholds": torch.full((8,), 0.1)},
            "caa": StaticSteeringBaseline(torch.randn(8, D_MODEL, generator=gen), rho=0.15, method_name="static_caa"),
        }

    # -- data packs of the two scripts ---------------------------------------------------------------------------

    def pair(self, runner: CachedTailRunner, items: list[PromptContinuationItem]) -> dict[str, Any]:
        if self.g2:
            return self.mod._build_pair_pack(runner, self.w_hook, items, self.mod.SanityGuardStats(), max_length=20)
        return self.mod.cache_prompt_continuation_split(runner, self.w_hook, items, max_length=20)

    def texts(self, runner: CachedTailRunner, texts: list[str]) -> dict[str, Any]:
        if self.g2:
            return self.mod._build_off_pack(runner, self.w_hook, texts, self.mod.SanityGuardStats(), max_length=14)
        return self.mod.cache_off_topic_split(runner, self.w_hook, texts, max_length=14)

    def checkpoint(self, folder: Path) -> None:
        """Suite A checkpoint of seed 42 in the layout that the Gemma-3 script reads."""
        s, tensors = self.start, lambda m: {k: v.clone() for k, v in m.state_dict().items()}
        graph = {"genome": PA.serialize_genome(s["genome"]), "layerized_state_dict": tensors(s["lay"]), "diff_dag_state_dict": tensors(s["diff"])}
        torch.save(
            {
                "suite_a_ckpt_version": 3, "rho_cal": 0.15, "rho_cap": 0.15, "ufr_efe_graft": graph, "direct_goal_neat": graph,
                "dense_mlp_1216": {"state_dict": tensors(s["dense"]["matched_ufr"])}, "dense_mlp_9220": {"state_dict": tensors(s["dense"]["matched_loreft"])},
                "loreft_r1": {"state_dict": tensors(s["loreft"][1])}, "loreft_r4": {"state_dict": tensors(s["loreft"][4])},
                "conditional_cast": {"state_dict": s["cast"], "gamma_tilde": 0.3, "rho": 0.15, "gate_mode": "relu_excess"},
                "static_caa": {"directions": s["caa"].directions.clone(), "rho": 0.15},
            },
            folder / "seed_42.pt",
        )

    def wave1(self, match: str) -> dict[str, Any]:
        """The same start in the layout that the Gemma-2 script passes on."""
        s, hp = self.start, {"gamma_tilde": 0.15, "rho_cap": 0.15, "rho_cal": 0.15, "tau_gate": 0.15, "delta_dz": 0.05}
        x = torch.randn(64, 16, generator=torch.Generator().manual_seed(2))
        ctrl, meta = self.mod.distill_random_sparse_to_t0_parity(
            s["lay"], self.atoms, self.w_hook, x, gamma_tilde=0.15, tau_gate=0.15, delta_dz=0.05, rho_cap=0.15, steps=3, match=match
        )
        cast = self.mod.ConditionalCASTBaseline(self.atoms, s["cast"]["condition_vectors"], s["cast"]["thresholds"], whitening=self.w_hook, gamma_tilde=0.15, rho=0.15)
        return {
            "hyperparams": hp, "g_efe": s["genome"], "g_dir": s["genome"], "lay_efe": s["lay"], "efe_port_max_diff": 0.0, "random_sparse_t0": ctrl,
            "random_sparse_distill": meta, "dense_mlp_1216": s["dense"]["matched_ufr"], "dense_mlp_9220": s["dense"]["matched_loreft"],
            "loreft_r1": s["loreft"][1], "loreft_r4": s["loreft"][4], "conditional_cast": cast, "static_caa": s["caa"],
        }

    # -- the Suite B functions of the scripts --------------------------------------------------------------------

    def b1(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, curve_every: int, steps: int = 4, match: str = "trainable") -> dict[str, dict[str, Any]]:
        """Suite B1 (training in BF16, evaluation in float32) in the headline cell; the records of its 16 runs."""
        train = {k: self.pair(self.runner, v) for k, v in self.b1_items.items() if k.endswith("train")}
        ev = {k: self.pair(self.eval_runner, v) for k, v in self.b1_items.items() if not k.endswith("train")}
        self.ev, self.wiki_key = ev, "off_wiki" if self.g2 else "off_test_wiki"
        ev[self.wiki_key] = self.texts(self.eval_runner, self.wiki)
        train["off_dorm"] = self.texts(self.runner, self.off)
        kw: dict[str, Any] = dict(steps=steps, lr_adam=0.05, lr_sgd=0.05, dormancy_cells=(CELL,), curve_every=curve_every)
        if self.g2:
            out = self.mod.run_suite_b1_for_seed(
                42, self.runner, self.bank, self.w_hook, self.wave1(match), train, self.atoms.T, self.mod.SanityGuardStats(), batch_size=4,
                eval_runner=self.eval_runner, eval_packs=ev, **kw,
            )
        else:
            self.gemma3_start(monkeypatch, tmp_path, match)
            train["t0_evo"] = self.pair(self.runner, _items("ev", 2, tuple(range(8))))
            self.safe_eval = self.mod.SafeTailEvaluator(self.eval_runner, fp32_lm_head=True)
            out = self.mod.run_suite_b1_seed(42, self.runner, self.safe_eval, self.bank, self.w_hook, train, eval_splits=ev, **kw)
        return out["dormancy_cells"][CELL]["cells"]

    def gemma3_start(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, match: str = "trainable") -> None:
        self.checkpoint(tmp_path)
        monkeypatch.setattr(self.mod, "SUITE_A_CKPT_DIR", tmp_path)
        monkeypatch.setitem(self.mod._RT_B, "twin_distill_steps", 3)
        monkeypatch.setitem(self.mod._RT_B, "random_sparse_match", match)

    def b2(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arms: tuple[str, ...], *, match: str = "trainable", **kw: Any) -> dict[str, dict[str, Any]]:
        """Suite B2 for some arms, trained and evaluated on the BF16 model; the arm records."""
        kw = {"t0_lora_steps": 4, "steps_per_task": 2, "do_generate": False, "lr_lora": 0.05, "lr_grid": False, **kw}
        t0 = {"train": _items("ev", 2, tuple(range(8))), "test": _items("ts", 1, tuple(range(8))), "val": _items("vl", 1, tuple(range(8)))}
        if self.g2:
            g = self.mod.SanityGuardStats()
            packs = {f"a_{k}": self.pair(self.runner, v) for k, v in t0.items()}
            for t, task in enumerate(self.tasks, start=1):
                packs.update({f"t{t}_{k}": self.pair(self.runner, getattr(task, k)) for k in ("train", "val", "test")})
            packs["off_dorm"], packs["off_wiki"] = self.texts(self.runner, self.off), self.texts(self.runner, self.wiki)
            packs["integrity"] = self.mod._build_integrity_pack(self.runner, self.w_hook, SimpleNamespace(integrity_probe_32=self.probe), g)
            res, _ = self.mod.run_suite_b2_for_seed(
                42, self.runner, self.bank, self.w_hook, self.wave1(match), SimpleNamespace(tasks=self.tasks), packs, self.atoms.T, {}, {"base": {}}, g,
                only_arms=arms, batch_size=4, **kw,
            )
            return res["arms"]
        m = self.mod
        self.gemma3_start(monkeypatch, tmp_path, match)
        splits = {"t0_evo": self.pair(self.runner, t0["train"]), "t0_test": self.pair(self.runner, t0["test"]), "t0_val": self.pair(self.runner, t0["val"])}
        for t, task in enumerate(self.tasks, start=1):
            splits.update({f"t{t}_{k}": self.pair(self.runner, getattr(task, k)) for k in ("train", "val", "test")})
            splits[f"t{t}_train_pad"] = m._pad_split_to_seq_len(self.runner, splits[f"t{t}_train"], 20)
        splits["off_dorm"], splits["off_test_wiki"] = self.texts(self.runner, self.off), self.texts(self.runner, self.wiki)
        splits["t0_evo_pad"], splits["off_dorm_pad"] = (m._pad_split_to_seq_len(self.runner, splits[k], 20) for k in ("t0_evo", "off_dorm"))
        splits["integrity_32"] = m.cache_integrity_probe(self.runner, self.w_hook, self.probe)
        self.splits, self.safe_eval = splits, m.SafeTailEvaluator(self.runner, fp32_lm_head=True)
        items = {s: self.tasks[0].test for s in SKILL_NAMES}
        out = m.run_suite_b2_seed(
            42, 0, self.runner, self.safe_eval, self.bank, self.w_hook, SimpleNamespace(test_std=items, test_para=items),
            SimpleNamespace(tasks=self.tasks, off_test_texts=self.wiki), splits, m.evaluate_integrity_probe_base(splits["integrity_32"], self.safe_eval),
            arms=arms, **kw,
        )
        return out["arms"]


_TINY: dict[str, _Tiny] = {}


def _tiny(name: str) -> _Tiny:
    if name not in _TINY:
        _TINY[name] = _Tiny(name)
    return _TINY[name]


# ---------------------------------------------------------------------------
# Suite B1: forgetting and target CE drop of one curve point
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", [G2, G3])
def test_curve_points_pair_the_drop_and_the_forgetting_of_the_same_weights(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every logged point is recomputed in float32 from the weights at that point, on the untouched and the target test prompts."""
    tiny = _tiny(name)
    fn = "eval_pair_pack_guarded" if tiny.g2 else "eval_continuation_split"
    real = getattr(tiny.mod, fn)
    seen: list[tuple[str, int, Any]] = []  # which prompts, model of the pass, copy of the graft

    def spy(*a: Any, **k: Any) -> Any:
        label = str(k.get("label") or k.get("tag"))
        if "curve" in label:
            runner, mod = (a[0], a[2]) if tiny.g2 else (a[0].runner, a[1])
            seen.append((label.rsplit("_", 1)[1], runner is tiny.eval_runner, copy.deepcopy(mod)))
        return real(*a, **k)

    monkeypatch.setattr(tiny.mod, fn, spy)
    cells = tiny.b1(monkeypatch, tmp_path, curve_every=1, steps=3)
    archs = ("sparse_dag_ufr", "random_sparse_mask", "dense_ufr_x", "dense_mlp_1216") if not tiny.g2 else tiny.mod.B1_ARCHITECTURES
    assert len(seen) == 6 * (3 + 1) * 2 and all(on_eval for _, on_eval, _ in seen)  # one start and three updates per run

    def measure(graft: Any) -> tuple[torch.Tensor, float]:
        """Untouched logits and target NLL of a graft, from a pass that does not use the scripts' evaluation functions."""
        out = []
        for key in ("b1_untouched", "b1_compat_test"):
            pack = P.pack_view(tiny.ev[key])
            with torch.no_grad():
                h = graft(pack["cache"].hidden_at_hook, pack["cache"].content_mask, u_coords=pack["u"], h_norm=pack["cache"].h_norm)
                out.append((pack, tiny.eval_runner.forward_tail(h, pack["cache"], position_indices=pack["pp"]).logits.float()))
        (_, untouched), (tp, target) = out
        nll = -torch.log_softmax(target, -1).gather(-1, tp["tgt"].unsqueeze(-1)).squeeze(-1)
        return untouched, float((nll * tp["pv"].float()).sum() / tp["pv"].float().sum())

    valid = P.pack_view(tiny.ev["b1_untouched"])["pv"]
    moved = 0
    for i, arch in enumerate(archs):
        rec, points = cells[f"compatible__adam__{arch}"], seen[8 * i : 8 * (i + 1)]
        assert rec["curve_steps"] == [0, 1, 2, 3]
        start_logits, start_nll = measure(points[0][2])
        for j in range(4):
            (first, _, g_kl), (second, _, g_nll) = points[2 * j : 2 * j + 2]
            assert first.startswith("un") and second in ("te", "tgt")
            assert all(torch.equal(x, y) for x, y in zip(g_kl.state_dict().values(), g_nll.state_dict().values()))
            logits, nll = measure(g_kl)
            kl = float(BS.compute_kl_divergence(start_logits, logits, valid)["mean_kl"])
            assert rec["forget_kl_curve"][j] == pytest.approx(kl, abs=2e-7)
            assert rec["ce_drop_curve"][j] == pytest.approx(start_nll - nll, abs=2e-6)
        # the prompts all have as many scored tokens, so their mean is the pooled value
        for drop, prompts in zip(rec["ce_drop_curve"], rec["target_nll_per_prompt_curve"]):
            assert start_nll - sum(prompts) / len(prompts) == pytest.approx(drop, abs=2e-6)
        moved += abs(rec["ce_drop_curve"][-1]) > 1e-5
        # the last point is the end of training, i.e. the reported edit
        assert rec["forget_kl_curve"][-1] == pytest.approx(rec["untouched_forgetting_kl"], abs=1e-9)
        assert rec["ce_drop_curve"][-1] == pytest.approx(rec["target_lift_gain"], abs=2e-6)
    assert moved >= 2


@pytest.mark.parametrize("name", [G2, G3])
def test_logging_curves_changes_neither_training_nor_random_draws(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tiny = _tiny(name)

    def run(every: int) -> tuple[dict[str, dict[str, Any]], torch.Tensor]:
        torch.manual_seed(0)
        return tiny.b1(monkeypatch, tmp_path, curve_every=every, steps=2), torch.get_rng_state()

    (logged, rng_logged), (plain, rng_plain) = run(1), run(0)
    assert torch.equal(rng_logged, rng_plain) and logged.keys() == plain.keys()
    curve_keys, times = set(P.B1_CURVE_KEYS), {"wall_time_s"}
    for key, rec in plain.items():
        assert not curve_keys & rec.keys() and (curve_keys <= logged[key].keys()) is P.h4_needs_curve(*key.split("__"))
        assert {k: v for k, v in logged[key].items() if k not in curve_keys | times} == {k: v for k, v in rec.items() if k not in times}


def _h4_seed(drops: dict[str, tuple[float, float]], kls: dict[str, float]) -> dict[str, Any]:
    """One seed whose runs end at (training probe drop, held-out drop) and a forgetting KL."""
    cells = {}
    for regime in ("compatible", "incompatible"):
        for opt in ("adam", "sgd"):
            for arch in P.H4_ARCHS:
                (probe, held), kl = drops.get(arch, (0.2, 0.2)), kls.get(arch, 0.02) * (5.0 if regime == "incompatible" else 1.0) / (4.0 if opt == "sgd" else 1.0)
                cells[P.b1_cell_key(regime, opt, arch)] = {
                    "untouched_forgetting_kl": kl, "probe_ce_drop": probe, "step1_awakening": {"row_j_off_awaken_frac": 1.0},
                    "ce_drop_curve": [held * i / 12 for i in range(13)], "forget_kl_curve": [kl * (i / 12) ** 2 for i in range(13)],
                }
    return P.h4_seed_inputs(cells, port_max_diff=0.0)


def test_the_drop_on_training_prompts_does_not_enter_the_matched_comparison() -> None:
    def score(probe: float, held: float) -> dict[str, Any]:
        return P.score_h4_cell([_h4_seed({"sparse_dag_ufr": (probe, held)}, {"sparse_dag_ufr": 0.001})] * 5)

    ref = score(0.1, 0.1)
    for probe in (-0.3, 0.9):  # below zero, and further than any logged point
        out = score(probe, 0.1)
        assert out["matched_ce_drop"] == ref["matched_ce_drop"] and out["unmatched_seeds"] == ref["unmatched_seeds"] == dict.fromkeys(P.H4_MATCHED_PAIRS, 0)
    assert ref["matched_ce_drop"]["dense_ufr_over_sparse_adam"]["matched_ce_drop_per_seed"] == pytest.approx([0.075] * 5)
    # a graft that moved its training prompts only is unmatched
    assert score(0.1, -0.001)["unmatched_seeds"] == {**dict.fromkeys(P.H4_MATCHED_PAIRS, 5), "adam_over_sgd": 0}


# ---------------------------------------------------------------------------
# P3-H5: gains above the unedited model
# ---------------------------------------------------------------------------


def _arm(top1: float, lift: float, bwt: float = -0.05, kl: float = 0.02, ppl: float = 1.04) -> list[dict[str, Any]]:
    one = P.canonical_b2_arm_summary(
        cur_top1_t1_t6=top1, cur_lift_t1_t6=lift, bwt_top1_incl_t0=bwt, bwt_lift_incl_t0=bwt, forget_kl_incl_t0=0.01, wiki_kl_per_step=[kl] * 7,
        wiki_ppl_per_step=[ppl] * 7, integrity_delta_per_step=[0.0] * 7, orth_leak_bf16_realized_t6=None, orth_leak_fp32_design_t6=None,
    )
    return [one] * 5


def _h5(graft: list[dict[str, Any]], **others: list[dict[str, Any]]) -> dict[str, Any]:
    arms = {P.H5_PRIMARY_ARM: graft, "no_adapter": _arm(0.40, 0.0, 0.0, 0.0, 1.0), **dict.fromkeys(P.H5_COMPARATORS, _arm(0.44, 0.3)), **others}
    return P.score_p3_h5(arms, me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=CELL)


def test_an_arm_that_leaves_the_model_as_it_is_does_not_confirm_h5() -> None:
    inert = _h5(_arm(0.40, 0.0, 0.0, 0.0, 1.0))
    assert inert["mean_acc_ratio"]["loreft_r4"] == pytest.approx(0.40 / 0.44) and not any(inert["kills"].values())  # the raw ratio meets the 90% bar
    assert inert["per_seed_conjunction"] == [False] * 5 and inert["verdict"] == P.VERDICT_PARTIAL
    assert inert["mean_gain_ratio"]["loreft_r4"] == 0.0 and inert["seed_gains_over_unedited"] == [False] * 5
    learned = _h5(_arm(0.42, 0.2, -0.01, 0.001, 1.0))
    assert learned["verdict"] == P.VERDICT_GO and learned["gain_ratio_per_seed"]["loreft_r4"] == pytest.approx([0.5] * 5)
    line = next(ln for ln in P.protocol_report_lines({"verdict": "GO"}, inert, None) if "gain above the unedited model" in ln)
    assert "`loreft_r4` `0.909` and `0.000`" in line and "`0/5`" in line


def test_the_gain_ratio_is_undefined_without_a_reference_gain_or_an_unedited_row() -> None:
    flat = _h5(_arm(0.42, 0.2, -0.01, 0.001, 1.0), loreft_r4=_arm(0.40, 0.3))
    assert flat["mean_gain_ratio"]["loreft_r4"] is None and flat["mean_gain_ratio"]["loreft_r1"] == pytest.approx(0.5)
    arms = {P.H5_PRIMARY_ARM: _arm(0.42, 0.2), **dict.fromkeys(P.H5_COMPARATORS, _arm(0.44, 0.3))}
    out = P.score_p3_h5(arms, me_ppl_max_per_seed=[50.0] * 5, b2_dormancy_cell=CELL)
    assert set(out["mean_gain_ratio"].values()) == {None} and any("not defined" in ln for ln in P.protocol_report_lines({"verdict": "GO"}, out, None))


def test_an_adapter_that_learned_less_than_the_graft_does_not_dominate_it() -> None:
    graft = _arm(0.42, 0.5, -0.01, 0.01, 1.0)
    inert = _h5(graft, loreft_r1=_arm(0.40, 0.0, 0.0, 0.0, 1.0))
    assert inert["dominance"]["loreft_r1"]["n_dominated"] == 0 and not inert["kills"]["loreft_or_olora_dominates_ge_kill_bar"]
    better = _h5(graft, loreft_r1=_arm(0.44, 0.5, 0.0, 0.0, 1.0))
    assert better["dominance"]["loreft_r1"]["n_dominated"] == 5 and better["verdict"] == P.VERDICT_NOGO


# ---------------------------------------------------------------------------
# Suite B2: validation on Gemma-3, static steering on Gemma-2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arm", ["continual_lora_qv", "continual_olora_qv"])
def test_gemma3_validation_compares_with_the_unedited_model_in_float32(arm: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The base logits are those of the frozen model although LoRA sits in the tail when the scores are computed."""
    tiny = _tiny(G3)
    calls: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    real = tiny.mod.SafeTailEvaluator.forward_tail_safe

    def spy(self: Any, *a: Any, **k: Any) -> Any:
        out = real(self, *a, **k)
        if str(k.get("tag")).startswith("val_t"):
            calls.append((int(k["tag"][5:]), k["base_logits"], out.logits.detach().float()))
        return out

    monkeypatch.setattr(tiny.mod.SafeTailEvaluator, "forward_tail_safe", spy)
    registered = tiny.b2(monkeypatch, tmp_path, (arm,), lr_grid=True)
    assert not calls  # the BF16 head of the training runner
    res = tiny.b2(monkeypatch, tmp_path, (arm,), lr_grid=True, val_fp32_head=True)
    assert (registered[arm]["summary"]["val_head"], res[arm]["summary"]["val_head"]) == ("bfloat16", "float32")
    assert res.keys() == registered.keys() and {t for t, _, _ in calls} == set(range(7))
    frozen = {}
    for t in range(7):
        pack = tiny.splits[f"t{t}_val"]
        frozen[t] = tiny.runner.forward_tail(pack["cache"].hidden_at_hook, pack["cache"], position_indices=pack["pp"], fp32_head=True).logits.float()
    assert all(torch.equal(base, frozen[t]) for t, base, _ in calls)
    lora = [(t, torch.equal(base, lg)) for t, base, lg in calls]
    assert lora[0] == (0, True) and not any(same for t, same in lora if t >= 1)  # an untrained LoRA scores zero, a trained one does not


def test_gemma3_lora_scores_do_not_depend_on_which_arm_runs_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    alone, second = (_tiny(G3).b2(monkeypatch, tmp_path, arms)["continual_lora_qv"] for arms in (("continual_lora_qv",), ("no_adapter", "continual_lora_qv")))
    assert alone["canonical"] == second["canonical"] and alone["lift_matrix"] == second["lift_matrix"]
    assert alone["summary"]["t0_lift"] != 0.0 and alone["steps"][0]["wiki_kl"] > 0.0  # the T0 start against the unedited model


def test_gemma2_static_steering_is_scored_with_the_vector_that_is_applied(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tiny = _tiny(G2)
    real, vectors = tiny.mod.eval_integrity_32_guarded, []
    monkeypatch.setattr(tiny.mod, "eval_integrity_32_guarded", lambda *a, **k: (vectors.append(k["static_skill_override"]), real(*a, **k))[1])
    bank = tiny.b2(monkeypatch, tmp_path, ("static_caa",))["static_caa"]
    applied = tiny.b2(monkeypatch, tmp_path, ("static_caa",), static_applied_vector=True)["static_caa"]
    assert vectors == [0] * 7 + [0, 8, 9, 10, 11, 12, 13]
    assert applied["matrices"] == bank["matrices"] and applied["steps"][0] == bank["steps"][0]  # the edit itself and T0 are the same
    for key in ("wikitext_kl", "wikitext_ppl_ratio"):
        mean = [s[key] for s in bank["steps"]]
        one = [(8 + t) * mean[t] - (7 + t) * mean[t - 1] for t in range(1, 7)]  # the newest vector's share of the means over the bank
        assert [s[key] for s in applied["steps"][1:]] == pytest.approx(one, abs=1e-9)
        assert max(abs(a - b) for a, b in zip(one, mean[1:])) > 1e-6
    assert applied["canonical"]["wiki_kl_t6"] == applied["steps"][6]["wikitext_kl"]
    assert applied["measurement_status"]["static_side_effects"] == "applied_vector" and "static_side_effects" not in bank["measurement_status"]


def test_reports_state_the_gate_quantiles_and_how_static_steering_was_scored() -> None:
    g2, g3 = _load_script(G2), _load_script(G3)
    assert "`92%` quantile" in g2._b2_scoring_note(True, {}) and "`95%` quantile" in g3._b2_scoring_note({})
    assert "with the one vector that is applied" in g2._b2_scoring_note(True, {}) and "mean over all vectors" in g2._b2_scoring_note(False, {})
    assert "output head" not in g3._b2_scoring_note({"static_caa": []})  # nothing was selected on validation data


@pytest.mark.parametrize("name", [G2, G3])
def test_reports_name_the_validation_head_of_kept_and_rerun_arms(name: str) -> None:
    """A stored arm keeps the selection of its run, also in the table of a rerun that validates with the float32 head."""
    mod, g2 = _load_script(name), name == G2
    key, none = ("val_early_stop_mean_chosen_step", None) if g2 else ("val_selected_step_mean", -1.0)
    head = {"val_head": "float32"}
    stored = {"summary": {key: 0.0}}  # files of the stored runs do not name the head; step 0 is a selection too
    rerun = {"summary": {key: 5.0}, "measurement_status": head} if g2 else {"summary": {key: 5.0, **head}}
    seeds = [{"suite_b2": {"arms": {"loreft_r4": stored, "continual_lora_qv": rerun, "static_caa": {"summary": {key: none}}}}}] * 2
    heads = {a: P.b2_val_heads(seeds, a, step_key=key) for a in ("loreft_r4", "continual_lora_qv", "static_caa")}
    assert list(heads.values()) == [["bfloat16"], ["float32"], []]
    note = mod._b2_scoring_note(True, heads) if g2 else mod._b2_scoring_note(heads)
    assert note.endswith("with a `bfloat16` output head for `loreft_r4` and with a `float32` output head for `continual_lora_qv`.")


def test_gemma2_arm_records_name_the_validation_head(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    res = _tiny(G2).b2(monkeypatch, tmp_path, ("loreft_r1", "static_caa"), lr_grid=True)
    assert res["loreft_r1"]["measurement_status"]["val_head"] == "float32" and "val_head" not in res["static_caa"]["measurement_status"]
    seeds = [{"suite_b2": {"arms": res}}]
    assert [P.b2_val_heads(seeds, a, step_key="val_early_stop_mean_chosen_step") for a in res] == [["float32"], []]


def _parse(name: str, monkeypatch: pytest.MonkeyPatch, cfg: Path) -> Any:
    monkeypatch.setattr(sys, "argv", ["prog", "--config", str(cfg)])
    return _load_script(name).parse_args()


def test_new_settings_are_off_unless_a_config_sets_them(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    configs = SCRIPTS_DIR.parent / "configs"
    old2, new2 = (_parse(G2, monkeypatch, configs / f) for f in ("p3_gemma2_2b_full.yaml", "p3_gemma2_2b_suite_b_v6.yaml"))
    old3, new3 = (_parse(G3, monkeypatch, configs / f) for f in ("p3_gemma3_1b_full.yaml", "p3_gemma3_1b_suite_b_v5.yaml"))
    assert (old2.static_applied_vector, old2.external_ppl_bos, old3.val_fp32_head) == (False, False, False)
    assert (new2.static_applied_vector, new2.external_ppl_bos, new3.val_fp32_head) == (True, True, True)
    assert "static_caa" in new2.b2_arms and new2.eval_fp32_lm_head and new3.eval_fp32_lm_head  # both validate with the float32 head
    g2, ck = _load_script(G2), tmp_path / "seed_42.pt"
    ck.write_bytes(b"ckpt")
    assert "static_applied_vector" not in g2.compute_run_fingerprint("b2", 42, old2, ck)["components"]
    assert g2.compute_run_fingerprint("b2", 42, new2, ck)["components"]["static_applied_vector"] is True
    cfg = tmp_path / "kept.yaml"
    cfg.write_text("suite_b2: {arms: [continual_lora_qv], keep_arms_from: runs, static_applied_vector: true}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="static_caa"):
        _parse(G2, monkeypatch, cfg)


# ---------------------------------------------------------------------------
# External perplexity of the Gemma-2 generations
# ---------------------------------------------------------------------------


def test_the_start_token_gives_the_perplexities_of_the_gemma3_script(monkeypatch: pytest.MonkeyPatch) -> None:
    g2, g3, tiny = _load_script(G2), _load_script(G3), _tiny(G2)
    model, tok = tiny.eval_runner.model, _Tokenizer()
    texts = ["one two three four", "five six", " ".join(f"w{i}" for i in range(40))]
    with_bos = g2._score_causal_nll_per_text(model, tok, texts, max_length=16, prepend_bos=True)
    assert torch.equal(with_bos, g3._compute_external_nlls(model, tok, texts, max_length=16))
    plain = g2._score_causal_nll_per_text(model, tok, texts, max_length=16)
    ids = torch.tensor([tok.encode(texts[0])])
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=ids).logits[:, :-1].float(), -1)
    assert float(plain[0]) == pytest.approx(-float(lp.gather(-1, ids[:, 1:, None]).mean()), abs=1e-5) and not torch.allclose(plain, with_bos)

    # the audit scores every arm it is given in one way
    class _Auditor:
        def __init__(self, *_: Any, **__: Any) -> None: ...

        def fit_probes(self, *_: Any) -> None: ...

        def audit_elites(self, *_: Any) -> SimpleNamespace:
            return SimpleNamespace(mean_target_zscore=0.0, mean_auroc=0.5)

        def _encode_texts(self, t: list[str]) -> torch.Tensor:
            return torch.ones(len(t), 2)

    monkeypatch.setattr(g2, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: tok))
    monkeypatch.setattr(g2, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=lambda *a, **k: model))
    monkeypatch.setattr(g2, "CrossFamilyTransferAuditor", _Auditor)
    spec = {"on_prompts": ["a b c"], "on_skills": [SKILL_NAMES[0]], "on_labels": ["l"], "off_prompts": ["d e f"]}
    gens = {42: {arm: {"on_completions": ["g h i"], "off_completions": ["j k l"]} for arm in g2.B2_GEN_AUDIT_ARMS}}
    suite_a = SimpleNamespace(calibration={s: [] for s in SKILL_NAMES}, whitening_ref_texts=[])
    for bos in (False, True):
        audit, _ = g2.run_b2_t6_cross_family_audit(gens, spec, suite_a, num_threads=2, ppl_bos=bos)
        want = math.exp(float(g2._score_causal_nll_per_text(model, tok, ["a b c g h i"], prepend_bos=bos)))
        assert audit["ppl_start_token"] is bos
        assert [audit["per_seed"]["42"][a]["gpt2"]["on_me_ppl"] for a in g2.B2_GEN_AUDIT_ARMS] == pytest.approx([want] * len(g2.B2_GEN_AUDIT_ARMS))


# ---------------------------------------------------------------------------
# Rewired sparse control, Suite A steering fit, WikiText
# ---------------------------------------------------------------------------


def test_every_evolved_output_of_the_rewired_control_starts_small() -> None:
    """Output 1 is computed in the first layer and carried through two layers; output 0 ends in the last one."""
    tanh, identity = TRACK1_ACTIVATION_NAME_TO_ID["tanh"], TRACK1_ACTIVATION_NAME_TO_ID["identity"]
    support = [torch.tensor([[1, 1, 0], [0, 1, 1]]).bool(), torch.tensor([[1, 0], [0, 1]]).bool(), torch.tensor([[1, 0], [0, 1]]).bool()]
    evolved = [torch.tensor([True, True]), torch.tensor([True, False]), torch.tensor([True, False])]
    ref = LayerizedDAG(
        None, num_inputs=3, num_outputs=2, output_mode="identity", _layer_widths=[3, 2, 2, 2], _layer_specs=[[] for _ in range(4)],
        _layer_act_ids=[torch.tensor([tanh, identity]), torch.tensor([tanh, identity]), torch.tensor([identity, identity])],
        _is_novel_mask=evolved, _support_masks=support,
    )
    x = torch.randn(6, 3, generator=torch.Generator().manual_seed(0))
    assert not bool(BG._RewiredGraphRouter(ref, seed=1, output_init_scale=0.0)(x).any())
    small, full = (BG._RewiredGraphRouter(ref, seed=1, output_init_scale=s) for s in (0.05, 1.0))
    ratio = [
        [float(a.norm() / b.norm()) if bool(b.any()) else None for a, b in zip(la.weight.detach(), lb.weight.detach())]
        for la, lb in zip(small.layers, full.layers)
    ]
    assert ratio[0] == pytest.approx([1.0, 0.05]) and ratio[1][0] == pytest.approx(1.0) and ratio[2][0] == pytest.approx(0.05)  # hidden units keep theirs


def _suite_a_config(**suite_a: Any) -> PA.SuiteAProtocolConfig:
    cfg = PA.load_yaml_config(SCRIPTS_DIR.parent / "configs" / "p3_gemma3_1b_full.yaml")
    cfg["suite_a"].update(suite_a)
    return PA.build_protocol_config(cfg)


def test_suite_a_counts_output_nodes_as_hidden_units_unless_told_otherwise() -> None:
    registered, corrected = _suite_a_config(), _suite_a_config(count_output_nodes_as_hidden=False)
    assert registered.count_output_nodes_as_hidden and "count_output_nodes_as_hidden" not in registered.fingerprint_dict()
    assert corrected.fingerprint_dict() == {**registered.fingerprint_dict(), "count_output_nodes_as_hidden": False}


def test_suite_a_fits_static_vectors_on_the_continuation_unless_all_content_is_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    registered, content = _suite_a_config(), _suite_a_config(steering_fit_tokens="content")
    assert registered.steering_fit_tokens == "continuation" and "steering_fit_tokens" not in registered.fingerprint_dict()  # stored files still match
    assert content.fingerprint_dict() == {**registered.fingerprint_dict(), "steering_fit_tokens": "content"}
    with pytest.raises(ValueError, match="steering_fit_tokens"):
        _suite_a_config(steering_fit_tokens="prompt")

    class _Cache:
        """Two skills of two rows: start token, prompt tokens along axis 0, the last four tokens along axis 1 or 2."""

        def __init__(self, idx: list[int]) -> None:
            self.hidden_at_hook, self.content_mask = torch.zeros(len(idx), 8, 4), torch.zeros(len(idx), 8, dtype=torch.bool)
            self.seq_lengths, self.batch_size = torch.tensor([7 + i % 2 for i in idx]), len(idx)
            for row, i in enumerate(idx):
                n = 7 + i % 2
                self.hidden_at_hook[row, 0] = 100.0
                self.hidden_at_hook[row, 1 : n - 4, 0] = 1.0
                self.hidden_at_hook[row, n - 4 : n, 1 + i // 2] = 1.0
                self.hidden_at_hook[row, n:] = -100.0
                self.content_mask[row, 1:n] = True

        def slice_batch(self, idx: torch.Tensor) -> "_Cache":
            return _Cache(idx.tolist())

    monkeypatch.setattr(PA, "TRAINED_BASELINE_ARMS", ())
    off = SimpleNamespace(hidden_at_hook=torch.zeros(1, 2, 4), content_mask=torch.ones(1, 2, dtype=torch.bool))
    w_hook = FrozenWhiteningProjection(r_rogue=1, d_out=2, eta_shrinkage=0.1).fit(torch.randn(32, 4, generator=torch.Generator().manual_seed(0)))

    def directions(proto: PA.SuiteAProtocolConfig) -> torch.Tensor:
        out = PA.build_and_train_baselines(
            42, None, SimpleNamespace(num_atoms=2, decoder_atoms=torch.eye(4)[:2]), w_hook, {"cache": _Cache([0, 1, 2, 3]), "skills": torch.tensor([0, 0, 1, 1])},
            {"cache": off}, SimpleNamespace(clone_model=lambda: nn.Linear(2, 2)), gamma_tilde=0.1, rho_cap=0.1, proto=proto, val_split={},
        )
        return out["modules"]["static_caa"].directions

    assert torch.allclose(directions(registered), torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]))  # no prompt token
    n_prompt, n_answer = 2 + 3, 4 + 4
    want = torch.tensor([[n_prompt, n_answer, 0.0, 0.0], [n_prompt, 0.0, n_answer, 0.0]])
    assert torch.allclose(directions(content), want / want.norm(dim=1, keepdim=True))


def test_wikitext_that_cannot_be_read_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise ConnectionError("offline")

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=fail))
    with pytest.raises(RuntimeError, match="WikiText-2 could not be loaded") as err:
        BS.build_suite_a_dataset(seed=42, use_wikitext=True)
    assert isinstance(err.value.__cause__, ConnectionError)
    row = {"text": "A plain sentence of ordinary words that is long enough to pass the length filter of the loader without any markup in it"}
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: [row]))
    with pytest.raises(RuntimeError, match="1 train and 0 validation"):
        BS.build_suite_a_dataset(seed=42, use_wikitext=True)
    assert "fallback" in BS.build_suite_a_dataset(seed=42, use_wikitext=False).wikitext_source  # synthetic text on request
