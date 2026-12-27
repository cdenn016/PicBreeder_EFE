r"""Track 3: forgetting at equal learning, and the XOR edit on channels that the routers have learned.

The corrected Track 3 run compares its networks after a fixed number of steps, at which the evolved router has learned
less of every edit than its dense copies, and its XOR edit takes channels 0 to 3, some of which the router never
learned. This script takes both evolved routers of every seed from that run, trains the twins again from the same seeds
and repeats all edits with the functions of ``run_phase7_shared_bridge.py``, with two changes:

1. every edit is also made at six learning rates and many step counts, so that the change of the other channels can be
   read where each network has learned the same share of the edit; only channels that both evolved routers have learned
   count, because an output that was never learned hardly moves;
2. the XOR edit takes the first four of these channels.

Reading rule. For every network the points (share of the edit learned, change of the other learned channels) of all
learning rates and step counts are reduced to their lower envelope. Between two points of it the change is interpolated
in the logarithms of both quantities, and below the first point it is taken proportional to the square of the share;
linear interpolation, the rule of the Track 1 table, is the second reading. The primary comparison is that of the evolved
router with its dense SGD twin after three successive Adam edits, on the learned channels that no edit names, where the
mean share learned over the three edits is one half. A lower change of the router counts as shown only if both
interpolation rules give it on every one of at least five seeds with a 95% interval of the mean log ratio above zero.

The rule for the XOR edit (the router leaves at least 90% of the error and more than every dense network on every seed)
is a confirmation. The share that the router leaves on the new channels was known on all five seeds when the rule was
written, about 0.99, and the dense networks were known wherever the channels are the stored ones. Open were the dense
networks on the seeds with new channels, and the largest share that the router learns at any setting: if that is above
10% on average, "hardly learns" holds for the fixed number of steps only.

The evolved routers and the corpus are read from the stored folders and nothing there is written. Each seed is stored on
its own and an interrupted run continues; a stored seed made with other settings is refused, not replaced. The checks
against the stored run are printed before any result, and the result is withheld if one of them fails. The twins need not
be the stored ones to the last digit: they must pass the parity thresholds over the learned channels, and whether they
return the stored values is printed as a note.

Usage (the inputs lie in another checkout)::

    python llm_efe_picbreeder/scripts/run_track3_equal_learning.py --root <checkout with the stored runs> --dry-run
    python llm_efe_picbreeder/scripts/run_track3_equal_learning.py --root <checkout with the stored runs>
    python llm_efe_picbreeder/scripts/run_track3_equal_learning.py --root <checkout with the stored runs> --stage analyze
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "8")

import torch  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_phase7_shared_bridge as phase7  # noqa: E402

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.provenance import build_provenance, file_sha256, json_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import exact_sign_flip_test, paired_t_interval  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "llm_efe_picbreeder" / "configs" / "phase7_shared_bridge_equal_learning.yaml"
CACHE_FILE = Path("cache") / "track3_gemma3_1b_bridge_cache.pt"

ROUTER = phase7.TRACK3_REFERENCE
PRIMARY_CONTROL = "dense_sgd_twin"
PRIMARY_CONDITION = "compat_seq3_adam:interference_learned"
PRIMARY_LEVEL = 0.5
SECOND_LEVEL = 0.25  # used if fewer than MIN_SEEDS reach the primary level
MIN_SEEDS = 5
CHANGE_FLOOR = 1e-6  # mean squared change of an output in (0, 1) below which two networks count as equal

FROM_GENOMES = ("efe_sparse_dag", "dense_ufr_plus_x", "direct_neat_sparse")  # networks that need no training of a twin
FIXED_STEP_FIELDS = ("target_adapt_ratio", "other_channels_forgetting_mse", "other_learned_forgetting_mse", "cumulative_untouched5_mse")


# --- Inputs -------------------------------------------------------------------------------------------------------------


def resolve(root: Path, value: str) -> Path:
    """An absolute path as it is, a relative one below ``root``."""
    p = Path(value)
    return p if p.is_absolute() else root / p


def load_corpus_cache(path: Path, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Encoded passages of the stored run; refused if they belong to other settings. No model is loaded."""
    cache = torch.load(path, map_location="cpu", weights_only=False)
    t = cfg["teacher"]
    want = {"model_id": t["model_id"], "hook_layer": t["hook_layer"], "sae_width": str(t["width"]), "sae_l0": t["l0"], "max_length": t["max_length"],
            "top_q": t["top_q"], "n_wiki_train": t["n_wiki_train"], "n_wiki_val": t["n_wiki_val"], "seeds": [int(s) for s in cfg["experiment"]["seeds"]]}
    other = {k: (cache["cache_config"].get(k), v) for k, v in want.items() if cache["cache_config"].get(k) != v}
    if other:
        raise SystemExit(f"{path} was made with other settings (stored, wanted): {other}")
    return cache


def dry_run_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The same edits with one or two training steps each."""
    out = copy.deepcopy(cfg)
    out["audit"].update(twin_steps=2, twin_polish_steps=0, twin_max_restarts=1, forgetting_steps_single=2, forgetting_steps_seq3=1)
    out["audit"]["matched_adaptation"].update(lrs_adam=[0.005], lrs_sgd=[0.08], steps=[1, 2])
    return out


# --- Checks against the stored run --------------------------------------------------------------------------------------


def _close(a: float | None, b: float | None, rel: float = 1e-3, floor: float = 1e-7) -> bool:
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= rel * abs(float(b)) + floor


def check_inputs(new: Mapping[str, Any], stored: Mapping[str, Any]) -> list[tuple[str, bool, str]]:
    """The routers, the passages and the edited channels are those of the stored run."""
    fits = all(
        _close(a, b, floor=1e-4)
        for arm in (ROUTER, "direct_multitask_neat")
        for a, b in zip(
            [new["real_generalization"][arm]["train_r2_mean"], *new["real_generalization"][arm]["val_r2_per_concept"]],
            [stored["real_generalization"][arm]["train_r2_mean"], *stored["real_generalization"][arm]["val_r2_per_concept"]],
            strict=True,
        )
    )
    keys = ("learned_slots_both_arms", "single_edit_slot", "seq3_slots")
    slots = {k: (new["forgetting"][k], stored["forgetting"][k]) for k in keys}
    return [
        ("the evolved routers fit the passages as stored", fits, ""),
        ("learned and edited channels are the stored ones", all(a == b for a, b in slots.values()), str(new["forgetting"]["seq3_slots"])),
        ("the XOR edit names learned channels only", not new["forgetting"]["unlearned_incompat4_slots"], str(new["forgetting"]["incompat4_slots"])),
    ]


def _differing_edits(new: Mapping[str, Any], stored: Mapping[str, Any], models: Sequence[str]) -> list[str]:
    """Edits at fixed steps whose outcome is more than 1% (or ``CHANGE_FLOOR``) from the stored one; the XOR edit only where its channels are the stored ones."""
    kinds = ["compat_single", "compat_seq3"]
    if new["forgetting"]["incompat4_slots"] == stored["forgetting"]["incompat4_slots"]:
        kinds.append("incompat_entangled")
    a, b = new["forgetting"]["results"], stored["forgetting"]["results"]
    keys = [f"{kind}_{opt}_{m}" for kind in kinds for opt in ("adam", "sgd") for m in models]
    return [f"{k}:{f}" for k in keys for f in FIXED_STEP_FIELDS if not _close(a[k].get(f), b[k].get(f), rel=0.01, floor=CHANGE_FLOOR)]


def check_fixed_steps(new: Mapping[str, Any], stored: Mapping[str, Any], audit: Mapping[str, Any]) -> list[tuple[str, bool, str]]:
    """The edits of the networks made from the stored routers return the stored values, and both twins pass parity."""
    off = _differing_edits(new, stored, FROM_GENOMES)
    parity = phase7.learned_channel_parity(new, dict(audit.get("parity_exclusion", {}) or {}))
    detail = ", ".join(f"{n}: R2 {t['r2']:.4f}, {t['psnr']:.1f} dB" for n, t in parity["twins"].items())
    return [
        ("edits at fixed steps return the stored values (router, dense port, direct network)", not off, f"{len(off)} differ {off[:3]}" if off else ""),
        ("the twins trained again reproduce the router on its learned channels", bool(parity["port_ok"]), detail),
    ]


def note_on_twins(new: Mapping[str, Any], stored: Mapping[str, Any]) -> str:
    """Whether the twins trained again are the stored ones; a difference withholds nothing."""
    psnr = [f"{t} {new['ports_and_parity'][f'{t}_twin_parity']['psnr']:.2f} / {stored['ports_and_parity'][f'{t}_twin_parity']['psnr']:.2f} dB" for t in ("sgd", "lora")]
    off = _differing_edits(new, stored, ("dense_sgd_twin", "dense_lora_twin"))
    return f"PSNR now / stored: {', '.join(psnr)}; {len(off)} edits at fixed steps differ from the stored ones"


def check_sweep(new: Mapping[str, Any], audit: Mapping[str, Any]) -> list[tuple[str, bool, str]]:
    """The sweep contains the edits at fixed steps, and every network has finite points at every setting."""
    ma = audit["matched_adaptation"]
    points = {(p["edit"], p["optimizer"], p["model_kind"], p["lr"], p["steps"]): p for p in new["adaptation_sweep"]["points"]}
    lrs = {"adam": ma["lrs_adam"], "sgd": ma["lrs_sgd"]}
    kinds = list(phase7.TRACK3_FG_MODEL.values())
    expected = {(e, o, m, float(lr), int(s)) for e, opts in ma["edits"].items() for o in opts for lr in lrs[o] for s in ma["steps"] for m in kinds}
    finite = all(math.isfinite(p["adaptation"]) and math.isfinite(p["interference"]) for p in points.values() if p["adaptation"] is not None)
    complete = set(points) == expected and all(p["adaptation"] is not None and p["interference"] is not None for p in points.values())
    wrong = []
    for edit, steps, field in (
        ("compat_single", audit["forgetting_steps_single"], "other_channels_forgetting_mse"),
        ("compat_seq3", audit["forgetting_steps_seq3"], "cumulative_untouched5_mse"),
    ):
        for m in kinds:
            p = points.get((edit, "adam", m, float(audit["forgetting_lr_adam"]), int(steps)))
            if p is None or m == "dense_lora_twin":  # the LoRA twin has a learning rate of its own at fixed steps
                continue
            r = new["forgetting"]["results"][f"{edit}_adam_{m}"]
            if not (_close(1.0 - p["adaptation"], r["target_adapt_ratio"]) and _close(p["interference"], r[field])):
                wrong.append(f"{edit}:{m}")
    return [
        ("every network has finite points at every learning rate and step count", bool(complete and finite), f"{len(points)} of {len(expected)}"),
        ("the sweep returns the edits at fixed steps", not wrong, ", ".join(wrong)),
    ]


# --- Readings ----------------------------------------------------------------------------------------------------------


def log_ratio_summary(router: Sequence[float], control: Sequence[float], seeds: Sequence[int]) -> dict[str, Any]:
    r"""Router against control on the seeds with both values: wins and $\log_{10}$ (control / router), floored at ``CHANGE_FLOOR``."""
    rows = [(s, a, b) for s, a, b in zip(seeds, router, control, strict=True) if math.isfinite(a) and math.isfinite(b)]
    if not rows:
        return {"n": 0, "seeds": [], "verdict": "no seed reaches the level"}
    logs = [math.log10(max(b, CHANGE_FLOOR) / max(a, CHANGE_FLOOR)) for _, a, b in rows]
    lo, hi = paired_t_interval(logs)
    wins = sum(v > 0.0 for v in logs)
    return {
        "n": len(rows),
        "seeds": [s for s, _, _ in rows],
        "router": [a for _, a, _ in rows],
        "control": [b for _, _, b in rows],
        "router_lower": wins,
        "mean_log10_ratio": sum(logs) / len(logs),
        "ci95": [lo, hi],
        "p_two_sided": exact_sign_flip_test(logs)["p_two_sided"],
        "lower_shown": bool(len(rows) >= MIN_SEEDS and wins == len(rows) and lo > 0.0),
        "higher_shown": bool(len(rows) >= MIN_SEEDS and wins == 0 and hi < 0.0),
    }


def equal_learning_reading(matched: Mapping[str, Any], condition: str, control: str, level: float, seeds: Sequence[int]) -> dict[str, Any]:
    """One comparison under both interpolation rules, and what counts as shown: both rules agree."""
    out: dict[str, Any] = {"condition": condition, "control": control, "level": level}
    for name, key in (("power", "comparison_power"), ("linear", "comparison")):
        per_arm = matched["conditions"][condition][key]["levels"][f"{level:.4g}"]["interference_per_seed"]
        out[name] = log_ratio_summary(per_arm[ROUTER], per_arm[control], seeds)
    both = [out["power"], out["linear"]]
    out["result"] = (
        "the router changes less" if all(r.get("lower_shown") for r in both)
        else "the router changes more" if all(r.get("higher_shown") for r in both)
        else "no difference shown"
    )
    return out


def primary_reading(matched: Mapping[str, Any], seeds: Sequence[int]) -> dict[str, Any]:
    """The primary comparison at one half of the edit learned, or at one quarter if fewer than ``MIN_SEEDS`` seeds get to one half."""
    res = equal_learning_reading(matched, PRIMARY_CONDITION, PRIMARY_CONTROL, PRIMARY_LEVEL, seeds)
    if res["power"]["n"] < MIN_SEEDS:
        res = {**equal_learning_reading(matched, PRIMARY_CONDITION, PRIMARY_CONTROL, SECOND_LEVEL, seeds), "seeds_at_one_half": res["power"]["n"]}
    return res


def xor_rows(runs: Sequence[Mapping[str, Any]], stored: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """XOR edit with Adam per network: share left and change at fixed steps, now and in the stored run, and the largest share learned in the sweep."""
    out: dict[str, dict[str, Any]] = {}
    for arm, kind in phase7.TRACK3_FG_MODEL.items():
        key = f"incompat_entangled_adam_{kind}"
        rows = {
            "share_left": [r["forgetting"]["results"][key]["target_adapt_ratio"] for r in runs],
            "share_left_stored": [r["forgetting"]["results"][key]["target_adapt_ratio"] for r in stored],
            "change_other": [r["forgetting"]["results"][key]["other_channels_forgetting_mse"] for r in runs],
            "change_other_stored": [r["forgetting"]["results"][key]["other_channels_forgetting_mse"] for r in stored],
            "change_other_learned": [r["forgetting"]["results"][key]["other_learned_forgetting_mse"] for r in runs],
            "largest_share_learned": [
                max(p["adaptation"] for p in r["adaptation_sweep"]["points"] if p["edit"] == "incompat_entangled" and p["model_kind"] == kind) for r in runs
            ],
        }
        out[arm] = {k: {"per_seed": v, "mean": sum(x for x in v if x is not None) / max(1, sum(x is not None for x in v))} for k, v in rows.items()}
    router = out[ROUTER]["share_left"]["per_seed"]
    dense = [out[a]["share_left"]["per_seed"] for a in ("dense_ufr_plus_x", "dense_sgd_twin", "dense_lora_twin")]
    out["_router_hardly_learns"] = {
        "holds": bool(out[ROUTER]["share_left"]["mean"] >= 0.90 and all(r > d for col in dense for r, d in zip(router, col, strict=True))),
        "rule": "the router leaves at least 90% of the error on average and more than every dense network on every seed",
        "seeds_with_new_channels": [r["seed"] for r, s in zip(runs, stored, strict=True) if r["forgetting"]["incompat4_slots"] != s["forgetting"]["incompat4_slots"]],
        "holds_for_the_fixed_steps_only": bool(out[ROUTER]["largest_share_learned"]["mean"] > 0.10),
    }
    return out


def analyze(runs: Sequence[dict[str, Any]], stored: Sequence[dict[str, Any]], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Checks first; readings only if all of them hold."""
    seeds = [int(r["seed"]) for r in runs]
    checks = [
        {"seed": int(r["seed"]), "check": name, "holds": ok, "detail": detail}
        for r, s in zip(runs, stored, strict=True)
        for name, ok, detail in (*check_inputs(r, s), *check_fixed_steps(r, s, cfg["audit"]), *check_sweep(r, cfg["audit"]))
    ]
    notes = {str(r["seed"]): note_on_twins(r, s) for r, s in zip(runs, stored, strict=True)}
    out: dict[str, Any] = {"seeds": seeds, "checks": checks, "twins_against_the_stored_ones": notes, "all_checks_hold": all(c["holds"] for c in checks)}
    if not out["all_checks_hold"]:
        return out
    matched = phase7.track3_matched_adaptation(runs, seeds, cfg["audit"]["matched_adaptation"])
    levels = [float(x) for x in cfg["audit"]["matched_adaptation"]["levels"]]
    out["primary"] = primary_reading(matched, seeds)
    out["all_comparisons"] = [
        equal_learning_reading(matched, cond, ctrl, lv, seeds)
        for cond, cd in matched["conditions"].items()
        if cond.endswith((":interference_learned", ":interference_prev_edited"))
        for lv in levels
        for ctrl in phase7.TRACK3_CONTROLS
        if ctrl in cd["curves"]
    ]
    out["xor_edit_on_learned_channels"] = xor_rows(runs, stored)
    out["matched_adaptation"] = matched
    return out


def report(result: Mapping[str, Any]) -> str:
    """Markdown report; checks before results."""
    lines = ["# Track 3 at equal learning", "", "## Checks", "", "| Seed | Check | Holds | Detail |", "| :---: | :--- | :---: | :--- |"]
    lines += [f"| {c['seed']} | {c['check']} | {'yes' if c['holds'] else '**NO**'} | {c['detail']} |" for c in result["checks"]]
    lines += ["", "Twins trained again:", "", *(f"- seed {s}: {note}" for s, note in result["twins_against_the_stored_ones"].items())]
    if not result["all_checks_hold"]:
        return "\n".join([*lines, "", "A check fails; no result is read."]) + "\n"

    def cell(r: Mapping[str, Any]) -> str:
        if not r["n"]:
            return "not reached | — | — | —"
        mean = [1e3 * sum(r[k]) / r["n"] for k in ("router", "control")]
        return f"{mean[0]:.3g} / {mean[1]:.3g} | {r['router_lower']}/{r['n']} | {r['mean_log10_ratio']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['p_two_sided']:.4f}"

    p = result["primary"]
    head = "| Edit and channels | Share learned | Control | Rule | Change, router / control (1e-3) | Router lower | log10 (control / router) [95%] | p | Result |"
    rule = "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |"

    def rows(r: Mapping[str, Any]) -> list[str]:
        return [f"| `{r['condition']}` | {r['level']:g} | `{r['control']}` | {k} | {cell(r[k])} | {r['result'] if k == 'power' else ''} |" for k in ("power", "linear")]

    lines += ["", "## Primary reading", "", f"Seeds that reach one half of the edit in both networks: {p.get('seeds_at_one_half', p['power']['n'])}.", "", head, rule, *rows(p)]
    lines += ["", f"Result: **{p['result']}**.", "", "## All comparisons (described)", "", head, rule]
    for r in result["all_comparisons"]:
        lines += rows(r)
    xor = result["xor_edit_on_learned_channels"]
    lines += [
        "", "## XOR edit on learned channels, Adam, fixed steps", "",
        "| Network | Share of the error left | stored run | Change of the four others (1e-3) | stored run | of them learned (1e-3) | Largest share learned at any setting |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in phase7.TRACK3_FG_MODEL:
        x = {k: v["mean"] for k, v in xor[arm].items()}
        lines.append(
            f"| `{arm}` | {x['share_left']:.3f} | {x['share_left_stored']:.3f} | {1e3 * x['change_other']:.3g} | {1e3 * x['change_other_stored']:.3g} "
            f"| {1e3 * x['change_other_learned']:.3g} | {x['largest_share_learned']:.3f} |"
        )
    r = xor["_router_hardly_learns"]
    lines += [
        "", f"Rule: {r['rule']}. **{'Holds' if r['holds'] else 'Does not hold'}.**", "",
        f"This is a confirmation: the share left by the router was known on every seed before the run. New are the dense networks on seeds {r['seeds_with_new_channels']} "
        f"and the last column, by which the router learns {'more than 10% at some setting, so that the statement is limited to the fixed number of steps' if r['holds_for_the_fixed_steps_only'] else 'at most 10% on average at every setting'}.",
        "",
    ]
    return "\n".join(lines)


# --- Command line -------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="folder below which the relative paths of the config lie")
    parser.add_argument("--output-dir", type=Path, default=None, help="replaces experiment.output_dir")
    parser.add_argument("--stage", choices=("run", "analyze", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="subset for the run stage; the analysis needs all of them")
    parser.add_argument("--dry-run", action="store_true", help="load the inputs, make one or two steps per edit for the first seed, write nothing")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = args.root.resolve()
    stored_dir = resolve(root, cfg["inputs"]["stored_run_dir"])
    texts_dir = resolve(root, cfg["teacher"]["phase3b_runs_dir"])
    out_dir = args.output_dir or resolve(root, cfg["experiment"]["output_dir"])
    all_seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    seeds = args.seeds or all_seeds
    if set(seeds) - set(all_seeds):
        parser.error(f"--seeds must be among {all_seeds}")
    if out_dir.resolve() == stored_dir.resolve():
        parser.error("the output folder is the folder of the stored run")
    torch.set_num_threads(int(cfg["experiment"]["num_threads"]) if not args.dry_run else 1)
    stored_files = {s: stored_dir / "runs" / f"seed{s}.json" for s in all_seeds}
    stored = {s: json.loads(p.read_text(encoding="utf-8")) for s, p in stored_files.items()}
    cache_path = stored_dir / CACHE_FILE

    if args.dry_run:
        cache = load_corpus_cache(cache_path, cfg)
        tiny = dry_run_config(cfg)
        run = phase7.run_single_seed(seeds[0], cache, tiny, phase3b_runs_dir=texts_dir, stored_run=stored[seeds[0]])
        run = json.loads(json.dumps(phase7._json_sanitize(run)))
        checks = [*check_inputs(run, stored[seeds[0]]), *check_sweep(run, tiny["audit"])]
        for name, ok, detail in checks:
            print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
        steps = sum(int(s) for s in cfg["audit"]["matched_adaptation"]["steps"])
        print(f"output folder of the real run: {out_dir}{' (exists)' if out_dir.exists() else ''}; seeds {seeds}; {steps} steps per learning rate and edit")
        return int(not all(ok for _, ok, _ in checks))

    runs_dir = out_dir / "runs"
    fingerprints = {s: json_sha256({"config": cfg, "stored_run": file_sha256(p), "seed": s}) for s, p in stored_files.items()}
    if args.stage in ("run", "all"):
        runs_dir.mkdir(parents=True, exist_ok=True)
        upstream = {f"seed{s}": file_sha256(p) for s, p in stored_files.items()}
        prov = build_provenance({"cfg": cfg, "seeds": seeds}, repo_root=REPO_ROOT, upstream=upstream)
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        write_provenance(out_dir, prov, filename=f"provenance_{started}.json")
        print(f"commit {prov['git_commit']} (uncommitted changes: {prov['git_dirty']}), settings in provenance_{started}.json", flush=True)
        cache = load_corpus_cache(cache_path, cfg)
        for s in seeds:
            path = runs_dir / f"seed{s}.json"
            if path.exists():
                if json.loads(path.read_text(encoding="utf-8")).get("fingerprint") != fingerprints[s]:
                    raise SystemExit(f"{path} was made with other settings; choose another --output-dir")
                print(f"seed {s}: stored, not repeated", flush=True)
                continue
            run = phase7.run_single_seed(s, cache, cfg, phase3b_runs_dir=texts_dir, stored_run=stored[s])
            phase7.atomic_write_json(path, {**run, "fingerprint": fingerprints[s], "git_commit": prov["git_commit"]})
            print(f"seed {s}: {run['wall_time_s']:.0f} s", flush=True)

    missing = [s for s in all_seeds if not (runs_dir / f"seed{s}.json").exists()]
    if missing:
        print(f"seeds {missing} are missing; the analysis reads all {len(all_seeds)}")
        return 0 if args.stage == "run" else 1
    if args.stage == "run":
        return 0
    runs = [json.loads((runs_dir / f"seed{s}.json").read_text(encoding="utf-8")) for s in all_seeds]
    stale = [r["seed"] for r in runs if r.get("fingerprint") != fingerprints[int(r["seed"])]]
    if stale:
        raise SystemExit(f"seeds {stale} were made with other settings or from other stored runs")
    result = analyze(runs, [stored[s] for s in all_seeds], cfg)
    phase7.atomic_write_json(out_dir / "summary.json", result)
    text = report(result)
    (out_dir / "TRACK3_EQUAL_LEARNING_REPORT.md").write_text(text, encoding="utf-8")
    print(text.split("## All comparisons")[0])
    return int(not result["all_checks_hold"])


if __name__ == "__main__":
    raise SystemExit(main())
