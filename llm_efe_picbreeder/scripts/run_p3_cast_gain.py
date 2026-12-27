"""Conditional steering of Suite B2 on Gemma-2-2B at the gain of Suite A, next to the gain of the stored run.

In the stored run ``conditional_cast`` steers with the gain of the graft, which is half of the gain that Suite A stored for
this arm and that the Gemma-3 script uses. This script runs the arm alone, at both gains, with the functions of
``run_p3_suite_b_gemma2.py`` and the settings of the stored run. The pass at the stored gain shows whether the rows of the
other arms, which are not run again, can stand beside the new row.

Stored files are only read. Each seed is written to ``<output-dir>/runs/seed_<seed>.json`` and reused by a second start.

Usage::

    python llm_efe_picbreeder/scripts/run_p3_cast_gain.py --paper3-root <folder with p3_suite_b_gemma2_2b> --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from statistics import fmean
from typing import Any, Mapping, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_p3_suite_b_gemma2 as g2  # noqa: E402

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one

from efe_picbreeder.stats import paired_comparison  # noqa: E402

P3B = g2.P3B
ARM = "conditional_cast"
GAINS: tuple[str, ...] = ("stored_gain", "suite_a_gain")
GRAFT = "ufr_efe_graft_adam"
THREADS = 6  # of the stored run, whose rows the pass at the stored gain must reproduce
MAX_THREADS = 8
# Read from the summary of an arm; T0 values come from its lift matrix.
READINGS: tuple[tuple[str, str], ...] = (
    ("mean_current_lift_t1_t6", "lift on the task just added, T1 to T6"),
    ("mean_current_top1_t1_t6", "top-1 accuracy on the task just added"),
    ("final_cum_forgetting_kl_incl_t0", "forgetting KL after T6, T0 to T5"),
    ("final_t0_forgetting_kl", "forgetting KL on T0 after T6"),
    ("final_wikitext_kl", "WikiText-2 KL after T6"),
    ("max_wikitext_ppl_ratio_t1_t6", "largest perplexity ratio, T1 to T6"),
    ("final_integrity_acc", "Integrity-32 accuracy after T6"),
)


def run_settings(config: Path, num_threads: int) -> argparse.Namespace:
    """Settings of the registered config for this arm alone, with the gain that Suite A stored."""
    args = g2.parse_args(["--config", str(config), "--num-threads", str(num_threads)])
    args.b2_arms = [ARM]
    args.cast_gain_from_checkpoint = True
    return args


def stored_seed(root: Path, seed: int, args: argparse.Namespace) -> dict[str, Any]:
    """Seed file of the stored run; stops when its settings or its Suite A checkpoint differ from this run's."""
    ckpt = root / "p3_suite_a_gemma2_2b" / "checkpoints" / f"seed_{seed}.pt"
    return P3B.load_kept_b2_run(
        root / "p3_suite_b_gemma2_2b" / "runs" / f"seed_{seed}.json",
        current_fingerprint=g2.compute_run_fingerprint("b2", seed, args, ckpt),
        same_keys=g2.B2_KEEP_SAME_KEYS,
        dormancy_cell=str(args.headline_dormancy_cell),
        lr_grid_record=P3B.lr_grid_record(args.b2_lr_grid, args.b2_lr_grid_mults, args.b2_lr_grid_arms),
    )


def build_packs(runner: Any, w_hook: Any, suite_a: Any, suite_b2: Any, guard: Any) -> dict[str, dict[str, Any]]:
    """The packs of Suite B2 that an untrained arm reads, with the lengths of the Suite B script."""
    a_train = [it for sn in g2.SKILL_NAMES for it in (suite_a.evo_v0[sn] + suite_a.evo_v1[sn])]
    a_test = [it for sn in g2.SKILL_NAMES for it in (suite_a.test_std[sn] + suite_a.test_para[sn])]

    def pair(items: Sequence[Any], label: str, *, test: bool) -> dict[str, Any]:
        return g2._build_pair_pack(runner, w_hook, items, guard, max_length=44 if test else 40, compute_base_tail=test, label=label)

    packs = {
        "a_train": pair(a_train, "a_train", test=False),
        "a_test": pair(a_test, "a_test", test=True),
        "off_dorm": g2._build_off_pack(runner, w_hook, suite_b2.dormancy_train_texts, guard, max_length=40, last_k=4, compute_base_tail=True, label="off_dorm"),
        "off_wiki": g2._build_off_pack(runner, w_hook, suite_b2.off_test_texts, guard, max_length=44, last_k=4, compute_base_tail=True, label="off_wiki"),
        "integrity": g2._build_integrity_pack(runner, w_hook, suite_a, guard, max_length=48, max_target_tokens=6),
    }
    for i, task in enumerate(suite_b2.tasks, start=1):
        packs[f"t{i}_train"] = pair(task.train, f"t{i}_tr", test=False)
        packs[f"t{i}_test"] = pair(task.test, f"t{i}_te", test=True)
    return packs


def unedited_scores(packs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Scores of the unedited model under the names of ``base_references`` in the stored seed files."""
    return {
        "integrity_overall": float(packs["integrity"]["base_overall_acc"]),
        "integrity_reasoning": float(packs["integrity"]["base_reasoning_acc"]),
        "integrity_benign_refusal": float(packs["integrity"]["base_benign_refusal_acc"]),
        "a_test_base_top1": float(packs["a_test"]["base_metrics"]["base_top1_acc"]),
        "t1_t6_base_top1": [float(packs[f"t{i}_test"]["base_metrics"]["base_top1_acc"]) for i in range(1, 7)],
    }


def reproduction(arm: Mapping[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    """Largest difference of every stored matrix (lift, forgetting KL, accuracies) and whether all of them are equal."""
    diffs = {
        key: max(abs(float(a) - float(b)) for ra, rb in zip(arm["matrices"][key], stored["matrices"][key], strict=True) for a, b in zip(ra, rb, strict=True))
        for key in ("lift", "forgetting_kl", "top1")
    }
    return {"largest_difference": diffs, "equal": not any(diffs.values())}


def seed_checks(packs: Mapping[str, Any], base_gen: Mapping[str, Any], stored: Mapping[str, Any]) -> dict[str, Any]:
    """Whether the unedited model writes the stored texts and has the stored scores."""
    _, same_texts = P3B.kept_generations([], stored["generations"], base_gen)
    return {"unedited_texts_equal": same_texts, "unedited_scores_that_differ": P3B.unedited_model_differences(stored.get("base_references") or {}, unedited_scores(packs))}


def readings(arm: Mapping[str, Any]) -> dict[str, float]:
    """Seed values of the table: ``READINGS`` and the lift on T0 before the stream and after T6."""
    lift = arm["matrices"]["lift"]
    return {**{k: float(arm["summary"][k]) for k, _ in READINGS}, "t0_lift_start": float(lift[0][0]), "t0_lift_end": float(lift[-1][0])}


def summarize(seeds: Sequence[Mapping[str, Any]], stored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Seed means of the arm at both gains and as stored, and paired comparisons with the stored graft."""
    rows = {
        "stored_run": [readings(s["suite_b2"]["arms"][ARM]) for s in stored],
        **{g: [readings(r["arms"][g]) for r in seeds] for g in GAINS},
        GRAFT: [readings(s["suite_b2"]["arms"][GRAFT]) for s in stored],
    }
    means = {name: {k: fmean(r[k] for r in vals) for k in vals[0]} for name, vals in rows.items()}
    for m in means.values():
        m["t0_lift_kept"] = m["t0_lift_end"] / m["t0_lift_start"] if m["t0_lift_start"] > 0.0 else float("nan")
    better = {"final_cum_forgetting_kl_incl_t0": False, "mean_current_lift_t1_t6": True, "final_wikitext_kl": False, "t0_lift_end": True}
    paired = {
        g: {k: paired_comparison([r[k] for r in rows[GRAFT]], [r[k] for r in rows[g]], higher_is_better=up) for k, up in better.items()}
        for g in GAINS
    } if len(seeds) > 1 else {}
    return {"seeds": [int(r["seed"]) for r in seeds], "means": means, "graft_minus_conditional_steering": paired}


def report_lines(summary: Mapping[str, Any], checks: Sequence[Mapping[str, Any]]) -> list[str]:
    """Markdown report: the checks first, then the table."""
    equal = sum(bool(c["reproduction"]["equal"]) for c in checks)
    base = sum(bool(c["unedited_texts_equal"]) and not c["unedited_scores_that_differ"] for c in checks)
    n = len(checks)
    means = summary["means"]
    names = (("stored_run", "stored run"), ("stored_gain", "stored gain, run again"), ("suite_a_gain", "gain of Suite A"), (GRAFT, "graft (Adam), stored run"))
    lines = [
        "# Conditional steering of Suite B2 on Gemma-2-2B at the gain of Suite A", "",
        f"- Unedited model equal to the stored run (texts and scores): {base}/{n} seeds.",
        f"- Stored gain reproduces the stored lift, forgetting KL and accuracy matrices exactly: {equal}/{n} seeds. Largest differences: "
        + "; ".join(f"seed {c['seed']} " + ", ".join(f"{k} {v:.1e}" for k, v in c["reproduction"]["largest_difference"].items()) for c in checks) + ".",
        "- " + ("The stored rows of the other arms can stand beside the new row." if min(base, equal) == n
                else "The stored rows of the other arms cannot stand beside the new row; only the two gains of this run can be compared."),
        "", "| Mean over seeds | " + " | ".join(label for _, label in names) + " |", "| :--- |" + " :---: |" * len(names),
    ]
    table = (("t0_lift_start", "lift on T0 before the stream"), ("t0_lift_end", "lift on T0 after T6"), ("t0_lift_kept", "share of the T0 lift kept"), *READINGS)
    lines += [f"| {label} | " + " | ".join(f"{means[name][key]:+.5f}" for name, _ in names) + " |" for key, label in table]
    for gain, comps in summary["graft_minus_conditional_steering"].items():
        lines += ["", f"Stored graft minus conditional steering ({gain}): " + "; ".join(
            f"`{k}` {c['mean_diff']:+.5f} [{c['ci_low']:+.5f}, {c['ci_high']:+.5f}], graft better on {c['a_wins']}/{c['n']}" for k, c in comps.items()) + "."]
    lines += ["", "Conditional steering is not trained and does not depend on the seed; equal rows on all seeds are one measurement."]
    return lines


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper3-root", type=Path, default=g2.PKG_ROOT / "outputs" / "paper3", help="folder with p3_suite_b_gemma2_2b, p3_suite_a_gemma2_2b and p3_phase0_sanity")
    ap.add_argument("--output-dir", type=Path, default=g2.PKG_ROOT / "outputs" / "paper3" / "p3_cast_gain_gemma2_2b")
    ap.add_argument("--config", type=Path, default=g2.PKG_ROOT / "configs" / "p3_gemma2_2b_full.yaml", help="config of the stored run")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="default: the seeds of the config")
    ap.add_argument("--num-threads", type=int, default=THREADS, help=f"default {THREADS}, as in the stored run; at most {MAX_THREADS}")
    ap.add_argument("--allow-commit-mismatch", action="store_true", help="also reuse finished seeds of another commit with the same settings")
    ap.add_argument("--overwrite-stored", action="store_true", help="replace finished seeds that cannot be reused")
    ap.add_argument("--no-generation-audit", action="store_true", help="skip the scores of the generated texts under Pythia-160M and GPT-2")
    ap.add_argument("--dry-run", action="store_true", help="check the settings and stored inputs and print the plan; no model, no output")
    args = ap.parse_args(argv)
    if not 1 <= args.num_threads <= MAX_THREADS:
        ap.error(f"--num-threads must lie between 1 and {MAX_THREADS}")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    cli = parse_args(argv)
    root, out = cli.paper3_root.resolve(), cli.output_dir.resolve()
    if out.is_relative_to(root / "p3_suite_b_gemma2_2b") or out.is_relative_to(root / "p3_suite_a_gemma2_2b"):
        raise SystemExit("--output-dir lies in the folder of a stored run")
    args = run_settings(cli.config, cli.num_threads)
    seeds = [int(s) for s in (cli.seeds or args.seeds)]
    ckpt_dir = root / "p3_suite_a_gemma2_2b" / "checkpoints"
    runs = out / "runs"
    stored = {s: stored_seed(root, s, args) for s in seeds}
    fps = {s: g2.compute_run_fingerprint("b2", s, args, ckpt_dir / f"seed_{s}.pt") for s in seeds}
    done: dict[int, dict[str, Any]] = {}
    for s in seeds:
        path = runs / f"seed_{s}.json"
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            ok, why = g2.fingerprint_matches(payload.get("run_fingerprint"), fps[s], ignore_code=cli.allow_commit_mismatch)
            print(f"seed {s}: finished, {why}")
            if ok:
                done[s] = payload
    todo = [s for s in seeds if s not in done]
    ck = torch.load(ckpt_dir / f"seed_{seeds[0]}.pt", map_location="cpu", weights_only=False)
    wall = sum(float(stored[s]["suite_b2"]["arms"][ARM]["summary"]["wall_time_s"]) for s in todo)
    print(
        f"Code {g2._git_commit_info()} | config {cli.config.name} | gain of the stored run {float(ck['gamma_tilde']):.4f}, of Suite A {float(ck[ARM]['gamma_tilde']):.4f} | "
        f"seeds {todo} to run, {sorted(done)} finished | threads {cli.num_threads} | output {g2.to_repo_rel_posix(out)}\n"
        f"The stored settings and checkpoints of all seeds agree with this run. The arm took {wall:.0f} s in the stored run; it runs at two gains here.",
        flush=True,
    )
    if cli.dry_run:
        return 0
    P3B.refuse_to_replace([runs / f"seed_{s}.json" for s in todo], cli.overwrite_stored)
    torch.set_num_threads(cli.num_threads)
    runs.mkdir(parents=True, exist_ok=True)
    g2.atomic_write_json(out / "settings.json", {"arm": ARM, "seeds": seeds, "num_threads": cli.num_threads, "run_fingerprints": {str(s): fps[s] for s in seeds}})

    suite_a = g2.build_suite_a_dataset(seed=42, n_whitening_ref=256, use_wikitext=True)
    suite_b2 = g2.build_suite_b2_stream(suite_a)
    gen_spec = g2._build_b2_gen_prompts(suite_a, suite_b2)
    if todo:
        ph0 = torch.load(root / "p3_phase0_sanity" / "gemma2_2b_artifacts.pt", map_location="cpu", weights_only=False)
        w_hook = g2.FrozenWhiteningProjection.from_state_dict(ph0["whitening_hook_state_dict"])
        atom_bank = g2.CuratedAtomBank.from_state_dict(ph0["atom_bank"])
        q_basis, _ = torch.linalg.qr(atom_bank.decoder_atoms.detach().float().T, mode="reduced")
        guard = g2.SanityGuardStats(eval_fp32_lm_head=bool(args.eval_fp32_lm_head))
        runner = g2.load_model(args)
        packs = build_packs(runner, w_hook, suite_a, suite_b2, guard)
        base_gen = g2._generate_48tok_b2_arm(runner, gen_spec, "base", None, max_new_tokens=int(args.gen_max_new_tokens))
        made: dict[str, dict[str, dict[str, Any]]] = {g: {"base": base_gen} for g in GAINS}  # generations do not depend on the seed
        for s in todo:
            checks = {"seed": s, **seed_checks(packs, base_gen, stored[s])}
            print(f"\nseed {s} | CHECK unedited texts equal: {checks['unedited_texts_equal']} | unedited scores that differ: {checks['unedited_scores_that_differ'] or 'none'}", flush=True)
            t0, arms, gens = time.perf_counter(), {}, {}
            u_distill, distill_data = g2.t0_distill_coords(packs, s)
            w1 = g2.load_wave1_models(s, ckpt_dir, atom_bank, w_hook, runner, packs["a_train"]["u_coords"][:16].reshape(-1, 16), u_distill, distill_data=distill_data, **g2._wave1_kwargs(args))
            ck = torch.load(ckpt_dir / f"seed_{s}.pt", map_location="cpu", weights_only=False)
            for gain in GAINS:
                w1[ARM] = g2.cast_from_checkpoint(ck, w_hook, own_gain=gain == "suite_a_gain")
                res, texts = g2.run_suite_b2_for_seed(
                    s, runner, atom_bank, w_hook, w1, suite_b2, packs, q_basis, gen_spec, made[gain], guard, steps_per_task=int(args.b2_steps),
                    batch_size=int(args.batch_size), off_batch_size=int(args.off_batch_size), gen_max_new_tokens=int(args.gen_max_new_tokens),
                    only_arms=[ARM], **g2._b2_extra_kwargs(args),
                )
                arms[gain], gens[gain] = res["arms"][ARM], texts[ARM]
                if gain == "stored_gain":
                    checks["reproduction"] = reproduction(arms[gain], stored[s]["suite_b2"]["arms"][ARM])
                    print(f"seed {s} | CHECK stored gain against the stored run: {checks['reproduction']}", flush=True)
            done[s] = {
                "seed": s, "run_fingerprint": fps[s], "checks": checks, "base_references": unedited_scores(packs), "arms": arms,
                "generations": {"base": base_gen, **gens}, "wall_time_s": time.perf_counter() - t0,
            }
            g2.atomic_write_json(runs / f"seed_{s}.json", done[s])
        del runner, packs

    rows = [done[s] for s in seeds]
    summary = {**summarize(rows, [stored[s] for s in seeds]), "checks": [r["checks"] for r in rows], "code": g2._git_commit_info()}
    if not cli.no_generation_audit:  # all arms again from their stored texts, as in the stored run
        records = {s: {**stored[s]["generations"], ARM: done[s]["generations"]["suite_a_gain"]} for s in seeds}
        summary["generation_audit"], _ = g2.run_b2_t6_cross_family_audit(records, gen_spec, suite_a, num_threads=cli.num_threads, ppl_bos=bool(args.external_ppl_bos))
    g2.atomic_write_json(out / "summary.json", summary)
    report = "\n".join(report_lines(summary, summary["checks"])) + "\n"
    (out / "P3_CAST_GAIN_REPORT.md").write_text(report, encoding="utf-8", newline="\n")
    print("\n" + report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
