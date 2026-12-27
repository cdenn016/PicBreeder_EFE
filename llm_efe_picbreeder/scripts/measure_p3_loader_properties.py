"""What two properties of the model loader do to the unedited models of Papers 3 and 4.

The loader of the stored runs (``CachedTailRunner.from_pretrained``) uses SDPA attention, which leaves out the soft cap
that Gemma-2 places on its attention logits, and it converts the inverse frequencies of the rotary position encoding to the
dtype of the model, which rounds them in a bfloat16 model. The released models have the cap and float32 frequencies.
Every variant below is a pass of the unedited model over the validation prompts of Suites A and B2 and is compared with the
model as the runs load it: KL divergence of the next-token distributions, change of the cross-entropy of the reference
continuations, and share of positions whose most probable token changes.

Two controls give the numerical noise: a second, equal pass, and eager attention without the cap, which is the same function
as SDPA computed in another order. One unit is a model in one dtype; its result file is reused by a second start.

Usage::

    python llm_efe_picbreeder/scripts/measure_p3_loader_properties.py --paper3-root <folder with p3_phase0_sanity> --dry-run
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

import sys

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.provenance import STATUS_CURRENT, build_provenance, config_matches_ignoring_code, file_sha256, provenance_status
from llm_efe_picbreeder.grafting import SKILL_NAMES, CachedTailRunner, build_suite_a_dataset, build_suite_b2_stream
from llm_efe_picbreeder.grafting import p3_suite_a_protocol as P3A
from llm_efe_picbreeder.grafting.atom_curator import FrozenWhiteningProjection
from llm_efe_picbreeder.grafting.benchmark_suites import compute_continuation_metrics, compute_kl_divergence
from llm_efe_picbreeder.grafting.p3_suite_b_protocol import refuse_to_replace, repo_rel_posix

PAPER3 = P3A.PKG_ROOT / "outputs" / "paper3"
SPECS = {s.key: s for s in (P3A.GEMMA3_1B_SPEC, P3A.GEMMA2_2B_SPEC)}
DTYPES: dict[str, torch.dtype] = {"bfloat16": torch.bfloat16, "float32": torch.float32}
MAX_THREADS = 8
AS_RUN, REPEAT, OTHER_ORDER = "as_run", "equal_pass", "eager_without_cap"


@dataclass(frozen=True)
class Variant:
    """One way to compute the unedited model: loader options, and what is changed in the loaded model."""

    name: str
    loader: Mapping[str, Any] = field(default_factory=dict)
    remove_cap: bool = False
    round_rotary: bool = False


def variants(dtype: str, has_cap: bool) -> list[Variant]:
    """The passes of one unit, the model as the runs load it first."""
    cap = [Variant("soft_cap", {"attn_implementation": "eager"})] if has_cap else []
    if dtype == "bfloat16":
        rotary = [Variant("float32_rotary", {"keep_rotary_dtype": True})]
        released = [Variant("released_model", {"exact": True})] if has_cap else []  # both properties at once
    else:
        rotary, released = [Variant("bfloat16_rotary", round_rotary=True)], []
    return [Variant(AS_RUN), Variant(REPEAT), Variant(OTHER_ORDER, {"attn_implementation": "eager"}, remove_cap=True), *cap, *rotary, *released]


def rotary_buffers(runner: CachedTailRunner) -> dict[str, torch.Tensor]:
    """Inverse frequencies of the rotary encodings of the loaded model by buffer name."""
    return {n: b for n, b in runner.model.named_buffers() if n.endswith("inv_freq")}


def load_variant(spec: P3A.SuiteAModelSpec, variant: Variant, dtype: str, num_threads: int) -> CachedTailRunner:
    """The frozen model of a suite in ``dtype``, computed as ``variant`` says."""
    runner = CachedTailRunner.from_pretrained(
        spec.model_id, hook_layer=spec.expected_hook_layer, deeper_layer=spec.expected_deeper_layer, dtype=DTYPES[dtype],
        local_files_only=True, num_threads=num_threads, **variant.loader,
    )
    if variant.remove_cap:
        for module in runner.model.modules():
            if getattr(module, "attn_logit_softcapping", None) is not None:
                module.attn_logit_softcapping = None
    if variant.round_rotary:
        for freq in rotary_buffers(runner).values():
            freq.copy_(freq.to(torch.bfloat16).to(freq.dtype))
    return runner


def loaded_as(runner: CachedTailRunner) -> dict[str, Any]:
    """What the loaded model really uses, read from the model."""
    caps = {m.attn_logit_softcapping for m in runner.model.modules() if hasattr(m, "attn_logit_softcapping")}
    attention = str(runner.model.config._attn_implementation)
    return {
        "attention": attention,
        "soft_cap_applied": max((c for c in caps if c is not None), default=None) if attention == "eager" else None,
        "rotary_dtype": sorted({str(b.dtype).removeprefix("torch.") for b in rotary_buffers(runner).values()}),
        "rotary_rounded": all(torch.equal(b.float(), b.to(torch.bfloat16).float()) for b in rotary_buffers(runner).values()),
    }


def build_prompts(use_wikitext: bool = True) -> dict[str, list[Any]]:
    """Validation prompts by group: skills of Suite A, tasks of Suite B2, and off-topic WikiText."""
    suite_a = build_suite_a_dataset(seed=42, use_wikitext=use_wikitext)
    tasks = build_suite_b2_stream(suite_a).tasks
    return {"suite_a_val": [it for sn in SKILL_NAMES for it in suite_a.val[sn]], "suite_b2_val": [it for t in tasks for it in t.val], "off_topic_val": list(suite_a.off_val)}


def next_token_logits(runner: CachedTailRunner, w_hook: Any, spec: P3A.SuiteAModelSpec, group: str, items: Sequence[Any]) -> dict[str, Any]:
    """Next-token logits of the unedited model at the scored positions, through the functions of Suite A."""
    if group == "off_topic_val":
        cache = P3A.cache_off_topic_split(runner, w_hook, items, max_length=P3A.MAX_LEN_OFF_PACK, deeper_layer=spec.expected_deeper_layer)["cache"]
        return {"logits": cache.base_logits, "valid": cache.valid_last_k_mask, "target": None}
    pack = P3A.cache_prompt_continuation_split(
        runner, w_hook, items, max_length=P3A.MAX_LEN_PROMPT_PACK, max_target_tokens=P3A.MAX_TARGET_TOKENS, deeper_layer=spec.expected_deeper_layer
    )
    return {"logits": pack["cache"].base_logits, "valid": pack["pv"], "target": pack["tgt"]}


def compare(reference: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, float | int | bool]:
    """KL from the reference in nats, share of changed top-1 tokens, and the change of the cross-entropy where there is a target."""
    valid = reference["valid"].bool()
    kl = compute_kl_divergence(reference["logits"], other["logits"], valid)
    changed = (reference["logits"].argmax(-1) != other["logits"].argmax(-1))[valid]
    out: dict[str, float | int | bool] = {
        "positions": int(valid.sum()), "mean_kl": float(kl["mean_kl"]), "max_kl": float(kl["max_kl"]),
        "top1_changed": float(changed.float().mean()), "equal": bool(torch.equal(reference["logits"], other["logits"])),
    }
    if reference["target"] is not None:
        m = compute_continuation_metrics(reference["logits"], other["logits"], reference["target"], valid)
        rise = -m["per_prompt_lift"].double()
        out |= {
            "cross_entropy_as_run": float(m["base_nll"]), "cross_entropy": float(m["graft_nll"]), "cross_entropy_change": float(rise.mean()),
            "cross_entropy_change_se": float(rise.std(unbiased=True) / rise.numel() ** 0.5), "prompts": int(rise.numel()),
        }
    return out


def measure_unit(spec: P3A.SuiteAModelSpec, dtype: str, has_cap: bool, w_hook: Any, prompts: Mapping[str, Sequence[Any]], num_threads: int) -> dict[str, Any]:
    """All variants of one model in one dtype against the model as the runs load it."""
    reference: dict[str, dict[str, Any]] = {}
    out: dict[str, Any] = {}
    runner: CachedTailRunner | None = None
    for v in variants(dtype, has_cap):
        t0 = time.perf_counter()
        if v.name != REPEAT:  # the equal pass uses the model that is loaded
            runner = None
            gc.collect()
            runner = load_variant(spec, v, dtype, num_threads)
        assert runner is not None
        rows: dict[str, Any] = {}
        for group, items in prompts.items():
            now = next_token_logits(runner, w_hook, spec, group, items)
            if v.name == AS_RUN:
                reference[group] = {**now, "logits": now["logits"].clone()}
            else:
                rows[group] = compare(reference[group], now)
        out[v.name] = {"loaded_as": loaded_as(runner), "groups": rows, "wall_time_s": time.perf_counter() - t0}
        print(f"  {spec.key} {dtype} {v.name}: {out[v.name]['loaded_as']} ({out[v.name]['wall_time_s']:.0f} s)", flush=True)
    return out


def unit_checks(unit: Mapping[str, Any], dtype: str, cap: float | None) -> dict[str, bool]:
    """What must hold before a difference is read: equal passes are equal, and every variant loaded as its name says."""
    as_run, rotary = unit[AS_RUN]["loaded_as"], unit["float32_rotary" if dtype == "bfloat16" else "bfloat16_rotary"]["loaded_as"]
    checks = {
        "equal passes give equal logits": all(g["equal"] for g in unit[REPEAT]["groups"].values()),
        "the runs use SDPA without a cap": as_run["attention"] == "sdpa" and as_run["soft_cap_applied"] is None,
        "the frequencies of the runs have the dtype of the model": as_run["rotary_dtype"] == [dtype],
        "the control has no cap": unit[OTHER_ORDER]["loaded_as"]["attention"] == "eager" and unit[OTHER_ORDER]["loaded_as"]["soft_cap_applied"] is None,
        "the rotary variant differs in the frequencies only": rotary["attention"] == "sdpa" and rotary["rotary_rounded"] != as_run["rotary_rounded"],
    }
    if cap is not None:
        checks["the cap of the released configuration is applied"] = unit["soft_cap"]["loaded_as"]["soft_cap_applied"] == cap
    return checks


def report_lines(units: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Checks of all units first, then one table of differences."""
    lines = ["# Two properties of the model loader and the unedited models", "", "Checks", ""]
    lines += [f"- {key}: {'holds' if ok else 'DOES NOT HOLD'}: {name}" for key, u in units.items() for name, ok in u["checks"].items()]
    lines += [
        "", "Differences from the model as the runs load it. `eager_without_cap` is the same function computed in another order, i.e. numerical noise.", "",
        "| Model and dtype | Variant | Prompts | Mean KL (nats) | Largest KL | Change of cross-entropy (SE) | Top-1 changed |", "| :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for key, u in units.items():
        for name, v in u["variants"].items():
            for group, g in v["groups"].items():
                ce = f"{g['cross_entropy_change']:+.5f} ({g['cross_entropy_change_se']:.5f})" if "cross_entropy_change" in g else "not scored"
                lines.append(f"| {key} | `{name}` | {group} | {g['mean_kl']:.2e} | {g['max_kl']:.2e} | {ce} | {g['top1_changed']:.2%} of {g['positions']} |")
    return lines


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper3-root", type=Path, default=PAPER3, help="folder with p3_phase0_sanity/<model>_artifacts.pt")
    ap.add_argument("--output-dir", type=Path, default=PAPER3 / "p3_loader_properties")
    ap.add_argument("--models", nargs="+", choices=sorted(SPECS), default=list(SPECS))
    ap.add_argument("--dtypes", nargs="+", choices=list(DTYPES), default=list(DTYPES))
    ap.add_argument("--num-threads", type=int, default=MAX_THREADS)
    ap.add_argument("--allow-commit-mismatch", action="store_true", help="also reuse finished units of another commit with the same settings")
    ap.add_argument("--overwrite-stored", action="store_true", help="replace finished units that cannot be reused")
    ap.add_argument("--dry-run", action="store_true", help="read the inputs and configurations and print the plan; no model, no output")
    args = ap.parse_args(argv)
    if not 1 <= args.num_threads <= MAX_THREADS:
        ap.error(f"--num-threads must lie between 1 and {MAX_THREADS}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    from transformers import AutoConfig

    args = parse_args(argv)
    out, root = args.output_dir.resolve(), args.paper3_root.resolve()
    caps = {m: getattr(AutoConfig.from_pretrained(SPECS[m].model_id, local_files_only=True), "attn_logit_softcapping", None) for m in args.models}
    artifacts = {m: root / "p3_phase0_sanity" / f"{m}_artifacts.pt" for m in args.models}
    units, todo = {}, []
    for m in args.models:
        for dtype in args.dtypes:
            key, path = f"{m} {dtype}", out / "runs" / f"{m}_{dtype}.json"
            plan = [v.name for v in variants(dtype, caps[m] is not None)]
            record = build_provenance(
                {"model": SPECS[m].model_id, "dtype": dtype, "variants": plan, "soft_cap": caps[m], "num_threads": args.num_threads},
                repo_root=P3A.REPO_ROOT, upstream={"phase0": file_sha256(artifacts[m])},
            )
            if path.exists():
                stored = json.loads(path.read_text(encoding="utf-8"))
                status, why = provenance_status(stored.get("provenance"), record)
                print(f"{key}: finished, {why}")
                if status == STATUS_CURRENT or (args.allow_commit_mismatch and config_matches_ignoring_code(stored.get("provenance"), record)):
                    units[key] = stored
                    continue
            todo.append((key, m, dtype, path, record))
            print(f"{key}: {', '.join(plan)}")
    state = todo[0][4] if todo else next(iter(units.values()))["provenance"]
    print(f"Commit {state['git_commit']}, uncommitted changes {state['git_dirty']}, threads {args.num_threads}, output {repo_rel_posix(out, P3A.REPO_ROOT)}", flush=True)
    if args.dry_run:
        return 0
    refuse_to_replace([path for _, _, _, path, _ in todo], args.overwrite_stored)
    prompts = build_prompts() if todo else {}
    for key, m, dtype, path, record in todo:
        w_hook = FrozenWhiteningProjection.from_state_dict(torch.load(artifacts[m], map_location="cpu", weights_only=False)["whitening_hook_state_dict"])
        result = measure_unit(SPECS[m], dtype, caps[m] is not None, w_hook, prompts, args.num_threads)
        units[key] = {"provenance": record, "checks": unit_checks(result, dtype, caps[m]), "variants": result}
        P3A._atomic_write_json(path, units[key])
    units = {f"{m} {d}": units[f"{m} {d}"] for m in args.models for d in args.dtypes}
    report = "\n".join(report_lines(units)) + "\n"
    P3A._atomic_write_json(out / "summary.json", {k: {"checks": u["checks"], "variants": u["variants"]} for k, u in units.items()})
    (out / "P3_LOADER_PROPERTIES_REPORT.md").write_text(report, encoding="utf-8", newline="\n")
    print("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
