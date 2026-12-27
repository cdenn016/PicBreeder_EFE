r"""Suite A of Paper 3 (P3-H2): static steering that is not told the skill of a prompt, against the evolved graft.

Stored Suite A gives the static arms the true skill of every prompt. This script takes the stored checkpoints of both
models, evaluates the evolved grafts, the two dense networks on the same span, the CAST-style gate and the static arms in
one float32 model on the same prompts, and sweeps the static arms over strengths. Nothing is evolved or trained.

Static arms. ``caa_labeled`` and ``clamp_labeled`` apply the vector of each prompt's true skill, as the stored runs do
(both vectors for a dual-skill prompt; only single-skill test prompts enter the lift). ``caa_blend`` and ``clamp_blend``
apply the equal blend of the eight CAA vectors or of the eight atom decoders to every prompt. ``caa_best`` applies to
every prompt the one CAA vector with the highest lift on the validation split at strength $\rho_{cal}$. Off-topic KL of a
labeled arm is the mean over its eight vectors, of the other arms that of their one vector.

Reading (docs/hypotheses_2026-12-21_protocols.md, section 7; the choices that the plan leaves open were written down
before the run). The KL of a static arm at the lift of a graft is read by log-log interpolation on the lower envelope of
that arm's (lift, KL) points, never extrapolated below them; above the highest point the KL there is used as a lower
bound, and a graft read in this way can count toward "refuted" but not toward "supported". The primary quantity is
$\ln(\mathrm{KL}_{\mathrm{blend}}/\mathrm{KL}_{\mathrm{graft}})$ over the ten grafts (two models, five seeds): the claim
that label-free steering costs less than five times the graft is supported if the upper limit of the 95% t interval of
the ratio lies below 5, refuted if the lower limit lies above 5, and undecided otherwise. The exact two-sided sign-flip
test of the log ratio against $\ln 5$ is given beside it. The same interval per model, the reading of the static arm at
half the graft's lift (over the graft's KL at its own lift), the other label-free arms (Holm) and the registered clause
(ratio below 5 on two of five seeds) are described.

Checks before the result is read: on Gemma-2-2B the labeled CAA sweep returns the stored float32 KL at strengths 1 and
0.25 (within 1%), and the part of each graft's edit outside its span is below 1e-6 of its norm.

Usage (the stored files lie in another checkout)::

    python llm_efe_picbreeder/scripts/eval_suite_a_fp32.py --paper3-root <folder with p3_suite_a_*> --models gemma3_1b gemma2_2b
    python llm_efe_picbreeder/scripts/eval_suite_a_fp32.py --paper3-root <folder> --stage analyze
    python llm_efe_picbreeder/scripts/eval_suite_a_fp32.py --paper3-root <folder> --dry-run
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path
from statistics import fmean
from typing import Any, Callable, Mapping, Sequence

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "6")
os.environ["USE_TF"] = "0"
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch  # noqa: E402
import yaml  # noqa: E402

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.provenance import build_provenance, file_sha256, json_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import exact_sign_flip_test, paired_t_interval  # noqa: E402
from llm_efe_picbreeder.grafting import p3_suite_a_protocol as proto_mod  # noqa: E402
from llm_efe_picbreeder.grafting.baselines_graft import (  # noqa: E402
    ConditionalCASTBaseline,
    DenseMLPResidualAdapter,
    StaticSteeringBaseline,
)
from llm_efe_picbreeder.grafting.sae_span_graft import SAESpanResidualGraft, port_graft_genome_to_layerized  # noqa: E402

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent

MODELS: dict[str, Any] = {"gemma3_1b": proto_mod.GEMMA3_1B_SPEC, "gemma2_2b": proto_mod.GEMMA2_2B_SPEC}
LABELED = ("caa_labeled", "clamp_labeled")
LABEL_FREE = ("caa_blend", "caa_best", "clamp_blend")
ARMS = LABELED + LABEL_FREE
PRIMARY_ARM = "caa_blend"
CONTROLS = ("dense_mlp_1216", "dense_mlp_9220", "conditional_cast")
GRAFT = "ufr_efe_graft"
MULTS: tuple[float, ...] = tuple(2.0**k for k in range(-8, 3))  # 2^-8 .. 4
MIN_MULT = 2.0**-12
BOUND = 5.0  # P3-H2
CHECK_KL: dict[float, float] = {1.0: 0.006396254466380924, 0.25: 0.0003913677282980643}  # stored float32 labeled CAA, Gemma-2-2B
CHECK_TOL = 0.01
LEAK_MAX = 1e-6
MAX_THREADS = 8


# --- Reading ------------------------------------------------------------------------------------------------------------


def kl_at_lift(records: Sequence[Mapping[str, Any]], lift: float) -> tuple[float, str]:
    """KL of a static arm at ``lift`` and how it was obtained (``matched_lift_kl_with_status``, log-log)."""
    return proto_mod.matched_lift_kl_with_status(records, lift, power_law=True)


def interval_of_ratio(logs: Sequence[float]) -> dict[str, Any]:
    """Geometric mean and 95% t interval of ratios from their logarithms."""
    lo, hi = paired_t_interval(list(logs))
    return {"n": len(logs), "ratio": math.exp(fmean(logs)), "ci95": [math.exp(lo), math.exp(hi)]}


def decide(ci: Sequence[float], bounded_above: bool) -> str:
    """``supported`` (label-free costs less than five times), ``refuted`` or ``undecided``.

    ``bounded_above`` is True if some graft's KL was a lower bound of the static arm's, so that the ratio can only be larger.
    """
    low, high = float(ci[0]), float(ci[1])
    if low > BOUND:
        return "refuted"
    if high < BOUND and not bounded_above:
        return "supported"
    return "undecided"


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p values."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    out: dict[str, float] = {}
    running = 0.0
    for i, key in enumerate(order):
        running = max(running, (len(order) - i) * pvalues[key])
        out[key] = min(1.0, running)
    return out


def ratios(results: Mapping[str, Mapping[str, Any]], arm: str, share: float) -> list[dict[str, Any]]:
    """One row per graft: static KL at ``share`` of its lift, over its own KL."""
    rows = []
    for model, res in results.items():
        for seed, graft in sorted(res["grafts"].items(), key=lambda kv: int(kv[0])):
            kl, status = kl_at_lift(res["sweeps"][arm], share * float(graft["lift"]))
            ok = math.isfinite(kl) and kl > 0.0 and float(graft["kl"]) > 0.0
            rows.append({"model": model, "seed": int(seed), "lift": share * float(graft["lift"]), "static_kl": kl,
                         "graft_kl": float(graft["kl"]), "status": status, "ratio": kl / float(graft["kl"]) if ok else math.nan})
    return rows


def read_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled and per-model reading of one arm at one share of the lift."""
    finite = all(math.isfinite(r["ratio"]) for r in rows)
    out: dict[str, Any] = {"rows": list(rows), "complete": finite}
    if not finite:
        return out
    top = proto_mod.MATCHED_LIFT_TOP_BOUND
    logs = [math.log(r["ratio"]) for r in rows]
    out["pooled"] = interval_of_ratio(logs)
    out["pooled"]["p_two_sided_vs_5"] = exact_sign_flip_test([v - math.log(BOUND) for v in logs])["p_two_sided"]
    out["pooled"]["decision"] = decide(out["pooled"]["ci95"], any(r["status"] == top for r in rows))
    out["per_model"] = {}
    for model in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == model]
        block = interval_of_ratio([math.log(r["ratio"]) for r in mine]) if len(mine) > 1 else {"n": len(mine), "ratio": mine[0]["ratio"], "ci95": [math.nan, math.nan]}
        block["seeds_below_5"] = sum(r["ratio"] < BOUND for r in mine)
        out["per_model"][model] = block
    return out


def checks(results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The checks that are read before any result."""
    out: list[dict[str, Any]] = []
    if "gemma2_2b" in results:
        recs = {float(p["value"]): float(p["collateral_kl"]) for p in results["gemma2_2b"]["sweeps"]["caa_labeled"]}
        for m, want in CHECK_KL.items():
            got = recs.get(m, math.nan)
            out.append({"check": f"Gemma-2-2B labeled CAA KL at strength {m:g} is the stored float32 value", "holds": bool(abs(got - want) <= CHECK_TOL * want), "got": got, "stored": want})
    for model, res in results.items():
        worst = max(float(g["leak"]) for g in res["grafts"].values())
        out.append({"check": f"{model}: the part of each graft's edit outside its span is below {LEAK_MAX:g}", "holds": bool(worst < LEAK_MAX), "got": worst, "stored": None})
    return out


def analyze(results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Checks first; readings only if all of them hold."""
    found = checks(results)
    out: dict[str, Any] = {"checks": found, "all_checks_hold": all(c["holds"] for c in found), "models": list(results)}
    if not out["all_checks_hold"]:
        return out
    out["full_lift"] = {a: read_arm(ratios(results, a, 1.0)) for a in ARMS}
    out["half_lift"] = {a: read_arm(ratios(results, a, 0.5)) for a in ARMS}
    others = {a: out["full_lift"][a]["pooled"]["p_two_sided_vs_5"] for a in LABEL_FREE if a != PRIMARY_ARM and out["full_lift"][a]["complete"]}
    out["holm_of_the_other_label_free_arms"] = holm(others) if others else {}
    return out


def report(result: Mapping[str, Any], results: Mapping[str, Mapping[str, Any]]) -> str:
    """Markdown report; checks before results."""
    lines = ["# Suite A: static steering that is not told the skill (float32)", "", "## Checks", "", "| Check | Holds | Value | Stored |", "| :--- | :---: | :---: | :---: |"]
    lines += [f"| {c['check']} | {'yes' if c['holds'] else '**NO**'} | {c['got']:.3g} | {'' if c['stored'] is None else format(c['stored'], '.3g')} |" for c in result["checks"]]
    if not result["all_checks_hold"]:
        return "\n".join([*lines, "", "A check fails; no result is read."]) + "\n"
    head = "| Arm | Share of the graft's lift | Ratio [95%] over the grafts | p against 5 | Decision | Ratios below 5 per model |"
    lines += ["", "## Static KL at the graft's lift (or half of it) divided by the graft's KL at its own lift", "", head, "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    for share, block in (("1", result["full_lift"]), ("0.5", result["half_lift"])):
        for arm in ARMS:
            r = block[arm]
            if not r["complete"]:
                lines.append(f"| `{arm}` | {share} | not computed: a graft has no value on the curve | | | |")
                continue
            p = r["pooled"]
            per = ", ".join(f"{m} {v['seeds_below_5']}/{v['n']}" for m, v in r["per_model"].items())
            tag = " (primary)" if arm == PRIMARY_ARM and share == "1" else ""
            lines.append(f"| `{arm}`{tag} | {share} | {p['ratio']:.2f} [{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}] | {p['p_two_sided_vs_5']:.4f} | {p['decision']} | {per} |")
    lines += ["", "Holm over the other label-free arms at the full lift: " + (", ".join(f"{a} {v:.4f}" for a, v in result["holm_of_the_other_label_free_arms"].items()) or "none") + ".",
              "", "## Per model", "", "| Model | Arm | Ratio [95%], full lift | Read by |", "| :--- | :--- | :---: | :--- |"]
    for arm in ARMS:
        r = result["full_lift"][arm]
        if not r["complete"]:
            continue
        for model, v in r["per_model"].items():
            how = ", ".join(sorted({x["status"] for x in r["rows"] if x["model"] == model}))
            lines.append(f"| {model} | `{arm}` | {v['ratio']:.2f} [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] | {how} |")
    lines += ["", "## Grafts and networks on the same span (float32)", "", "| Model | Network | Seed | Lift | Off-topic KL |", "| :--- | :--- | :---: | :---: | :---: |"]
    for model, res in results.items():
        for name, table in (("graft", res["grafts"]), *((c, res["controls"][c]) for c in CONTROLS)):
            for seed, v in sorted(table.items(), key=lambda kv: int(kv[0])):
                lines.append(f"| {model} | {name} | {seed} | {v['lift']:.5f} | {v['kl']:.6g} |")
    lines += ["", "## Vector of `caa_best`", ""]
    lines += [f"- {m}: vector {res['best_vector']['index']} (validation lifts " + ", ".join(f"{v:.4f}" for v in res["best_vector"]["val_lifts"]) + ")." for m, res in results.items()]
    return "\n".join(lines) + "\n"


# --- Model side ---------------------------------------------------------------------------------------------------------


def static_apply(mod: StaticSteeringBaseline, arm: str, pack: Mapping[str, Any], vector: int | None = None) -> torch.Tensor:
    """Grafted hidden states of an on-topic pack under a static arm; ``vector`` picks one CAA vector for ``caa_best``."""
    c = pack["cache"]
    if arm in LABELED:
        h, _ = proto_mod._apply_arm_on_batch("static_caa", mod, c, skills=pack["skills"], sec_skills=pack["sec_skills"], is_decoy=pack["is_decoy"])
        return h
    if arm == "caa_best":
        if vector is None:
            raise ValueError("caa_best needs the index of its vector")
        return mod(c.hidden_at_hook, c.content_mask, skill_idx=int(vector), h_norm=c.h_norm)
    mod.set_active_skill(None)  # the equal blend of all vectors
    return mod(c.hidden_at_hook, c.content_mask, skill_idx=None, h_norm=c.h_norm)


def lift_of(runner: Any, packs: Sequence[Mapping[str, Any]], grafted: Callable[[Mapping[str, Any]], torch.Tensor]) -> float:
    """Mean lift over the prompts of ``packs``."""
    lifts = []
    for pack in packs:
        c = pack["cache"]
        out = runner.forward_tail(grafted(pack), c, position_indices=pack["pp"])
        lifts.append(proto_mod.compute_continuation_metrics(c.base_logits, out.logits, pack["tgt"], pack["pv"])["per_prompt_lift"])
    return float(torch.cat(lifts, dim=0).mean().item())


def kl_of(runner: Any, off: Mapping[str, Any], grafted: torch.Tensor) -> float:
    """Off-topic KL on the last valid positions of the off-topic passages."""
    c = off["cache"]
    out = runner.forward_tail(grafted, c, last_k=4, gather_valid_last_k=True)
    return float(proto_mod.compute_kl_divergence(c.base_logits, out.logits, c.valid_last_k_mask)["mean_kl"])


def static_point(runner: Any, mod: StaticSteeringBaseline, arm: str, splits: Mapping[str, Any], vector: int | None) -> dict[str, float]:
    """Test lift and off-topic KL of a static arm at the strength of ``mod``."""
    lift = lift_of(runner, [splits["test_std"], splits["test_para"]], lambda p: static_apply(mod, arm, p, vector))
    c = splits["off_test_wiki"]["cache"]
    if arm in LABELED:
        kls = [kl_of(runner, splits["off_test_wiki"], mod(c.hidden_at_hook, c.content_mask, skill_idx=k, h_norm=c.h_norm)) for k in range(mod.num_skills)]
        return {"lift": lift, "kl": float(sum(kls) / len(kls))}
    return {"lift": lift, "kl": kl_of(runner, splits["off_test_wiki"], static_apply(mod, arm, splits["off_test_wiki"], vector))}


def network_point(runner: Any, mod: Any, splits: Mapping[str, Any], q_basis: torch.Tensor) -> dict[str, float]:
    """Lift, off-topic KL and the part of the edit outside the span of a graft-like module (graft, dense network, gate)."""

    def grafted(pack: Mapping[str, Any]) -> torch.Tensor:
        h, _ = proto_mod._apply_arm_on_batch("graft", mod, pack["cache"])
        return h

    packs = [splits["test_std"], splits["test_para"]]
    lift = lift_of(runner, packs, grafted)
    kl = kl_of(runner, splits["off_test_wiki"], grafted(splits["off_test_wiki"]))
    leak = 0.0
    for pack in packs:
        c = pack["cache"]
        if isinstance(mod, SAESpanResidualGraft):
            dh = mod.forward_detailed(c.hidden_at_hook.float(), c.content_mask, h_norm=c.h_norm).delta_h.float()
        else:
            dh = (grafted(pack) - c.hidden_at_hook).float()
        top = float(dh.norm(dim=-1).max().item())
        if top > 1e-12:
            leak = max(leak, float((dh - (dh @ q_basis) @ q_basis.T).norm(dim=-1).max().item()) / top)
    return {"lift": lift, "kl": kl, "leak": leak}


def build_graft(ck: Mapping[str, Any], atom_bank: Any, w_hook: Any, coords: torch.Tensor) -> SAESpanResidualGraft:
    """The evolved graft of a stored checkpoint."""
    genome = proto_mod.Genome.from_dict(ck[GRAFT]["genome_dict"])
    _, diff, lay_d, diff_d = port_graft_genome_to_layerized(genome, coords, atol=1e-5)
    diff.load_state_dict(ck[GRAFT]["diff_dag_state_dict"])
    if max(lay_d, diff_d) > 1e-5:
        raise RuntimeError(f"port parity violated: {max(lay_d, diff_d):.3e}")
    return SAESpanResidualGraft(diff, atom_bank.decoder_atoms, w_hook, gamma_tilde=ck["gamma_tilde"], tau_gate=ck["tau_gate"],
                                delta_dz=ck["delta_dz"], rho=ck["rho_cap"], cap_mode="smooth")


def build_control(name: str, ck: Mapping[str, Any], atom_bank: Any, w_hook: Any, seed: int) -> Any:
    """A dense network on the same span or the CAST-style gate of a stored checkpoint."""
    if name == "conditional_cast":
        rec = ck["conditional_cast"]
        sd = rec["state_dict"]
        cast = ConditionalCASTBaseline(sd["atom_basis"], sd["condition_vectors"], sd["thresholds"], whitening=w_hook,
                                       gamma_tilde=rec["gamma_tilde"], rho=rec["rho"], gate_mode=rec["gate_mode"])
        cast.load_state_dict(sd)
        return cast
    net = DenseMLPResidualAdapter(atom_bank.decoder_atoms, w_hook, layer_widths=ck[name]["layer_widths"], gamma_tilde=ck["gamma_tilde"],
                                  tau_gate=ck["tau_gate"], delta_dz=ck["delta_dz"], rho=ck["rho_cap"], cap_mode="smooth",
                                  seed=seed + (11 if name == "dense_mlp_9220" else 0))
    net.load_state_dict(ck[name]["state_dict"])
    return net


def load_protocol(model: str) -> Any:
    """Protocol settings of the registered config of a model."""
    spec = MODELS[model]
    cfg = yaml.safe_load((PKG_ROOT / spec.default_config_rel).read_text(encoding="utf-8"))
    return proto_mod.build_protocol_config(cfg)


def stored_files(paper3_root: Path, model: str, seeds: Sequence[int]) -> dict[str, Path]:
    """Checkpoints and the Phase 0 artifact of a model; stops if one is missing."""
    files = {f"seed_{s}": paper3_root / f"p3_suite_a_{model}" / "checkpoints" / f"seed_{s}.pt" for s in seeds}
    files["phase0"] = paper3_root / "p3_phase0_sanity" / f"{model}_artifacts.pt"
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise SystemExit("missing stored files: " + ", ".join(missing))
    return files


def evaluate_model(model: str, paper3_root: Path, seeds: Sequence[int], out_dir: Path, num_threads: int, *, dry_run: bool = False) -> dict[str, Any]:
    """All points of one model; every finished point is saved, so an interrupted run continues."""
    spec = MODELS[model]
    protocol = load_protocol(model)
    files = stored_files(paper3_root, model, seeds)
    hashes = {k: file_sha256(p) for k, p in files.items()}
    fingerprint = json_sha256({"model": model, "protocol": protocol.fingerprint_dict(), "files": hashes, "mults": MULTS})
    path = out_dir / f"{model}.json"
    record: dict[str, Any] = {"fingerprint": fingerprint, "sweeps": {a: [] for a in ARMS}, "grafts": {}, "controls": {c: {} for c in CONTROLS}}
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("fingerprint") != fingerprint:
            raise SystemExit(f"{path} was made with other settings; choose another --output-dir")

    def save() -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    art = torch.load(files["phase0"], map_location="cpu", weights_only=False)
    atom_bank = proto_mod.CuratedAtomBank.from_state_dict(art["atom_bank"])
    w_hook = proto_mod.FrozenWhiteningProjection.from_state_dict(art["whitening_hook_state_dict"])
    deeper_layer = int(art["deeper_layer"])
    q_basis, _ = torch.linalg.qr(atom_bank.decoder_atoms.float().T, mode="reduced")
    ds = proto_mod.build_suite_a_dataset(seed=42, use_wikitext=True, paraphrase_items=protocol.paraphrase_items)
    proto_mod.verify_zero_leakage(ds, strict=True)

    t0 = time.perf_counter()
    runner = proto_mod.CachedTailRunner.from_pretrained(
        spec.model_id, hook_layer=int(art["hook_layer"]), hook_site=str(art["hook_site"]), deeper_layer=deeper_layer,
        dtype=torch.float32, local_files_only=True, num_threads=num_threads, **({"exact": True} if protocol.exact_model else {}),
    )

    def pc(items: Sequence[Any]) -> dict[str, Any]:
        return proto_mod.cache_prompt_continuation_split(runner, w_hook, items, max_length=proto_mod.MAX_LEN_PROMPT_PACK,
                                                         max_target_tokens=proto_mod.MAX_TARGET_TOKENS, deeper_layer=deeper_layer)

    splits = {
        "test_std": pc([it for s in proto_mod.SKILL_NAMES for it in ds.test_std[s]]),
        "test_para": pc([it for s in proto_mod.SKILL_NAMES for it in ds.test_para[s]]),
        "val": pc([it for s in proto_mod.SKILL_NAMES for it in ds.val[s]]),
        "off_test_wiki": proto_mod.cache_off_topic_split(runner, w_hook, ds.off_test_wikitext, max_length=proto_mod.MAX_LEN_OFF_PACK, deeper_layer=deeper_layer),
    }
    print(f"[{model}] float32 model and splits ready in {time.perf_counter() - t0:.0f} s", flush=True)

    cks = {s: torch.load(files[f"seed_{s}"], map_location="cpu", weights_only=False) for s in seeds}
    first = cks[seeds[0]]
    rho_cal = float(first["rho_cal"])
    caa = first["static_caa"]["directions"]
    for s in seeds[1:]:
        if not torch.allclose(cks[s]["static_caa"]["directions"], caa, atol=1e-6):
            raise RuntimeError(f"the CAA vectors of seed {s} differ from those of seed {seeds[0]}; one curve per model is assumed")

    def steer(directions: torch.Tensor, m: float, name: str) -> StaticSteeringBaseline:
        return StaticSteeringBaseline(directions.detach().clone(), rho=float(m) * rho_cal, cap_mode="smooth", method_name=name)

    with torch.no_grad():
        if "best_vector" not in record:
            val_lifts = [lift_of(runner, [splits["val"]], lambda p, k=k: static_apply(steer(caa, 1.0, "caa"), "caa_best", p, k)) for k in range(caa.shape[0])]
            record["best_vector"] = {"index": int(max(range(len(val_lifts)), key=lambda k: val_lifts[k])), "val_lifts": val_lifts, "strength": 1.0}
            save()
        best = int(record["best_vector"]["index"])

        coords = splits["test_std"]["u"][:16, :4, :].reshape(-1, w_hook.d_out)
        for s in seeds:
            if str(s) not in record["grafts"]:
                t1 = time.perf_counter()
                record["grafts"][str(s)] = network_point(runner, build_graft(cks[s], atom_bank, w_hook, coords), splits, q_basis)
                save()
                g = record["grafts"][str(s)]
                print(f"[{model}] graft {s}: lift {g['lift']:.5f}, KL {g['kl']:.6g}, outside span {g['leak']:.1e} ({time.perf_counter() - t1:.0f} s)", flush=True)
            for name in CONTROLS:
                if str(s) not in record["controls"][name]:
                    record["controls"][name][str(s)] = network_point(runner, build_control(name, cks[s], atom_bank, w_hook, int(s)), splits, q_basis)
                    save()
            if dry_run:
                break

        directions = {"caa_labeled": caa, "caa_blend": caa, "caa_best": caa, "clamp_labeled": atom_bank.decoder_atoms, "clamp_blend": atom_bank.decoder_atoms}

        def point(arm: str, m: float) -> None:
            if any(abs(p["value"] - m) < 1e-15 for p in record["sweeps"][arm]):
                return
            t1 = time.perf_counter()
            v = static_point(runner, steer(directions[arm], m, arm), arm, splits, best if arm == "caa_best" else None)
            record["sweeps"][arm].append(proto_mod.pareto_record(arm=arm, knob="strength_mult", value=float(m), lift=v["lift"], forget_kl=None,
                                                                 collateral_kl=v["kl"], extra={"rho": float(m) * rho_cal}))
            save()
            print(f"[{model}] {arm} strength {m:g}: lift {v['lift']:.5f}, KL {v['kl']:.6g} ({time.perf_counter() - t1:.0f} s)", flush=True)

        grid = MULTS if not dry_run else (1.0,)
        for arm in ARMS:
            for m in grid:
                point(arm, m)
            if dry_run:
                continue
            target = 0.5 * min(float(g["lift"]) for g in record["grafts"].values())  # the lowest reading
            m = min(MULTS)
            while target > 0.0:
                front = proto_mod.pareto_frontier(record["sweeps"][arm], metric="collateral_kl")
                if front and target >= front[0][0]:
                    break
                m *= 0.5
                if m < MIN_MULT:
                    break
                point(arm, m)
    return record


# --- Command line -------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper3-root", type=Path, default=PKG_ROOT / "outputs" / "paper3", help="folder with p3_suite_a_* and p3_phase0_sanity")
    parser.add_argument("--output-dir", type=Path, default=None, help="default: <paper3-root>/p3_suite_a_fp32_labelfree")
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=["gemma3_1b", "gemma2_2b"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 256, 512, 1024])
    parser.add_argument("--num-threads", type=int, default=6)
    parser.add_argument("--stage", choices=("run", "analyze", "all"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="first seed and strength 1 only; no analysis")
    args = parser.parse_args(argv)
    if not 1 <= args.num_threads <= MAX_THREADS:
        parser.error(f"--num-threads must lie between 1 and {MAX_THREADS}")
    root = args.paper3_root.resolve()
    out_dir = (args.output_dir or root / "p3_suite_a_fp32_labelfree").resolve()
    if any(out_dir.is_relative_to(root / f"p3_suite_a_{m}") for m in MODELS):
        parser.error("--output-dir lies in the folder of a stored run")
    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    if args.stage in ("run", "all"):
        out_dir.mkdir(parents=True, exist_ok=True)
        upstream = {f"{m}_{k}": file_sha256(p) for m in args.models for k, p in stored_files(root, m, args.seeds).items()}
        prov = build_provenance({"models": args.models, "seeds": args.seeds, "mults": MULTS, "dry_run": args.dry_run}, repo_root=REPO_ROOT, upstream=upstream)
        write_provenance(out_dir, prov, filename=f"provenance_{'_'.join(args.models)}.json")
        for model in args.models:
            evaluate_model(model, root, args.seeds, out_dir, args.num_threads, dry_run=args.dry_run)
    if args.stage == "run" or args.dry_run:
        return 0

    results = {}
    for model in MODELS:
        path = out_dir / f"{model}.json"
        if path.exists():
            results[model] = json.loads(path.read_text(encoding="utf-8"))
    if len(results) < len(MODELS):
        print(f"only {list(results)} are stored; the primary reading needs both models")
        return 1
    result = analyze(results)
    (out_dir / "summary.json").write_text(json.dumps(proto_mod._json_safe(result), indent=2), encoding="utf-8")
    text = report(result, results)
    (out_dir / "P3_SUITE_A_FP32_LABELFREE_REPORT.md").write_text(text, encoding="utf-8")
    print(text)
    return int(not result["all_checks_hold"])


if __name__ == "__main__":
    raise SystemExit(main())
