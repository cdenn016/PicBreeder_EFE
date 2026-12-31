r"""Experiment E9 (``docs/reading-rules_2026-12-30_e9.md``): the router of protocol 11's streams without its anchors.

The stopped streams of ``run_p4_stopped_stream.py`` are built again from their stored modules and read behind the
stored router, behind the same router with ``t0_anchor_gamma = 0`` and with every module held open on every token.
Nothing is trained. A unit is one stream (``units/seed_<split>/<arm>.json``).

For each edit the primary ratio is $\rho = K_{\text{no anchors}} / \tfrac16 \sum_{i=1}^{6} K_i$, where $K$ is the KL on
the 128 T0 prompts after the sixth task and $K_i$ that with module $i$ held open and no router.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

if __name__ == "__main__":  # before NumPy and PyTorch are imported
    _n = re.search(r"--num-threads[= ](\d+)", " ".join(sys.argv))
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = str(min(8, int(_n.group(1)) if _n else 6))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p4_stopped_stream as ss  # noqa: E402  (puts the src folders of this checkout first in sys.path)

import torch  # noqa: E402

eg, core = ss.eg, ss.core

EXPERIMENT = "p4_router_anchors"
BAR = 0.5  # the router without anchors at least halves the change
TOLERANCE = 1e-6  # relative difference by which the anchored reading may miss the stored values
DEFAULT_CONFIGS = [f"llm_efe_picbreeder/configs/{ss.EXPERIMENT}_{m}.yaml" for m in ss.MODELS]


def model_of(cfg: dict[str, Any]) -> str:
    return str(cfg["experiment"]["name"]).replace(f"{ss.EXPERIMENT}_", "")


def source_folder(cfg: dict[str, Any]) -> Path:
    return core._resolve_repo_path(cfg["experiment"]["output_root"])


def output_folder(cfg: dict[str, Any]) -> Path:
    """Beside the source campaign, under this experiment's name."""
    src = source_folder(cfg)
    return src.parent.parent / EXPERIMENT / src.name


def plan(cfg: dict[str, Any]) -> list[tuple[int, str]]:
    """(split, arm) of every stream; the registered split has no stopped stream."""
    return [(int(s), a) for s in cfg["experiment"]["splits"] if int(s) != ss.CHECK_SPLIT for a in cfg["experiment"]["arms"]]


def unit_path(out_dir: Path, split: int, arm: str) -> Path:
    return out_dir / f"units/seed_{split}/{arm}.json"


def missing_sources(cfg: dict[str, Any], units: Sequence[tuple[int, str]]) -> list[str]:
    """Stored training units and streams that are absent or were made under other settings."""
    src, out = source_folder(cfg), []
    for split, arm in units:
        need = [ss.Unit(split, arm, i, "train") for i in range(1, ss.N_TASKS + 1)] + [ss.Unit(split, arm, 0, "stopped")]
        out += [u.stem for u in need if ss.unit_status(cfg, u, src) != "current"]
    return out


@torch.no_grad()
def _routing(router: Any, pack: dict[str, Any]) -> torch.Tensor:
    """Task that each content token goes to, -1 where the router is closed."""
    c = pack["cache"]
    task = torch.cat([router.route(h).best_task_idx for h in c.hidden_at_hook.split(64)])
    return torch.where(c.content_mask, task, -1)


def evaluate(bench: Any, split: int, arm: str, pack: Callable[[int, str], dict[str, Any]], source_dir: Path) -> dict[str, Any]:
    """The three readings of one stored stopped stream."""
    for i in range(1, ss.N_TASKS + 1):  # cached before a LoRA is attached
        pack(i, "train")
        pack(i, "test")
    core._reset_safe_eval(bench.safe_eval)
    router = bench.new_router()
    graft = bench.new_graft(eg.ARMS[arm], "c1", router)
    steps: list[int] = []
    with eg.attached(graft):
        for i in range(1, ss.N_TASKS + 1):
            router.register_task(core._gather_pred_h(pack(i, "train"), bench.layer), bench.bg)
            steps.append(ss.restore_module(bench, ss.Unit(split, arm, i, "train"), graft, source_dir, "stopped"))
    gamma = float(router.t0_anchor_gamma)
    result: dict[str, Any] = {"split": split, "arm": arm, "steps": steps, "anchor_gamma": gamma}
    routed: dict[str, torch.Tensor] = {}
    try:
        for name, g in (("anchors", gamma), ("no_anchors", 0.0)):
            router.t0_anchor_gamma = g
            with eg.attached(graft):
                lifts = [
                    float(core.eval_continuation_split(bench.safe_eval, pack(i, "test"), single_mod=graft, tag=f"t{i}")[0]["mean_logprob_lift"])
                    for i in range(1, ss.N_TASKS + 1)
                ]
            routed[name] = _routing(router, bench.t0_snapshot)
            result[name] = {
                **ss.t0_change(bench, graft),
                "lift": lifts,
                "mean_lift": sum(lifts) / ss.N_TASKS,
                "opened": ss.open_tokens(router, bench.t0_snapshot),
            }
    finally:
        router.t0_anchor_gamma = gamma
    was_open = routed["anchors"] >= 0
    result["superset"] = bool((routed["no_anchors"][was_open] == routed["anchors"][was_open]).all())
    with eg.attached(graft):  # the adapter's reading re-attaches it, and this detaches it again
        result["held_open"] = [float(bench._t0_kl_float32(graft, slot)) for slot in range(ss.N_TASKS)]
    return result


def run(bench: Any, streams: dict[int, Any], units: Sequence[tuple[int, str]], source_dir: Path, out_dir: Path, *, code: dict[str, Any] | None = None) -> None:
    """Every unit that is not on disk, one file each, written atomically."""
    packs: dict[tuple[int, int, str], dict[str, Any]] = {}
    for n, (split, arm) in enumerate(units, start=1):
        path = unit_path(out_dir, split, arm)
        if path.exists():
            continue
        tasks = streams[split].tasks("c1")

        def _pack(step: int, part: str) -> dict[str, Any]:
            key = (split, step, part)
            if key not in packs:
                packs[key] = bench.prompt_pack(getattr(tasks[step - 1], part), "c1", base_tail=part != "train", tag=f"c1_t{step}_{part}")
            return packs[key]

        t0 = time.perf_counter()
        result = evaluate(bench, split, arm, _pack, source_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        core.atomic_write_json(path, {**result, "code": code or {}, "wall_time_s": time.perf_counter() - t0})
        print(f"[{EXPERIMENT}] {n}/{len(units)} split {split} {arm} ({time.perf_counter() - t0:.1f} s)", flush=True)
        for key in [k for k in packs if k[0] != split]:
            del packs[key]


def decide(ci95_by_arm: Sequence[Sequence[float] | None]) -> str:
    """The primary reading of the three edits' ratios; a refutation wins."""
    if any(ci is None for ci in ci95_by_arm):
        return "undecided"
    if any(ci[0] > BAR for ci in ci95_by_arm):
        return "refuted"
    return "supported" if all(ci[1] < BAR for ci in ci95_by_arm) else "undecided"


def analyze(cfgs: Sequence[dict[str, Any]], out: Path) -> dict[str, Any]:
    """Checks first, then the outcome; printed and written to ``out``."""
    import analyze_p4_equal_gain as ana

    lines: list[str] = []

    def say(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    rows: dict[tuple[str, int, str], dict[str, Any]] = {}
    stored: dict[tuple[str, int, str], dict[str, Any]] = {}
    absent: list[str] = []
    for cfg in cfgs:
        m = model_of(cfg)
        for split, arm in plan(cfg):
            row = core._read_json_or_none(unit_path(output_folder(cfg), split, arm))
            src = core._read_json_or_none(source_folder(cfg) / f"{ss.Unit(split, arm, 0, 'stopped').stem}.json")
            if row is None or src is None:
                absent.append(f"{m} split {split} {arm}")
            else:
                rows[m, split, arm], stored[m, split, arm] = row, src["final"]
    models = [model_of(c) for c in cfgs]
    splits = sorted({s for _, s, _ in rows})
    arms = [a for a in ss.ARM_NAMES if any(k[2] == a for k in rows)]
    worst = max(
        (
            max(abs(r["anchors"]["kl_t0"] / stored[k]["kl_t0"] - 1.0), abs(r["anchors"]["mean_lift"] - stored[k]["mean_lift"]) / max(abs(stored[k]["mean_lift"]), 1e-12))
            for k, r in rows.items()
        ),
        default=math.inf,
    )
    not_superset = [f"{m} split {s} {a}" for (m, s, a), r in rows.items() if not r["superset"]]
    differing = sorted(
        {f"{m} split {s}" for m, s, a in rows if len({rows[m, s, b]["no_anchors"]["opened"]["sha256"] for b in arms if (m, s, b) in rows}) > 1}
    )
    checks = {
        "complete": {"ok": not absent and bool(rows), "streams": len(rows), "absent": absent},
        "reproduction": {"ok": bool(rows) and worst <= TOLERANCE, "largest_relative_difference": worst},
        "superset": {"ok": bool(rows) and not not_superset and not differing, "not_superset": not_superset, "differing_between_edits": differing},
    }
    say("## Checks")
    say(f"Check 1, all streams read: {ana._mark(checks['complete']['ok'])} ({len(rows)} of {sum(len(plan(c)) for c in cfgs)}, models {', '.join(models)})")
    say(f"Check 2, the anchored reading returns the stored KL and lift: {ana._mark(checks['reproduction']['ok'])} (largest relative difference {worst:.2e})")
    say(f"Check 3, without anchors the router only opens more, alike for the three edits: {ana._mark(checks['superset']['ok'])} "
        f"({len(not_superset)} streams lose a token, {len(differing)} splits differ between edits)")
    if not (checks["complete"]["ok"] and checks["reproduction"]["ok"]):
        raise SystemExit("no outcome: a check that guards the outcome failed")

    def by_split(value: Callable[[str, int], float]) -> list[float]:
        return [sum(value(m, s) for m in models) / len(models) for s in splits]

    def kl(m: str, s: int, a: str, mode: str) -> float:
        return float(rows[m, s, a][mode]["kl_t0"])

    def held(m: str, s: int, a: str) -> float:
        return sum(rows[m, s, a]["held_open"]) / ss.N_TASKS

    say()
    say("## Outcome")
    primary = {a: ana.infer(by_split(lambda m, s, a=a: math.log(kl(m, s, a, "no_anchors") / held(m, s, a))), BAR) for a in arms}
    verdict = decide([primary[a]["ci95"] for a in arms])
    mark = "" if checks["superset"]["ok"] else " [not read: check 3 failed]"
    holm = ana.holm_adjust({a: primary[a]["p_two_sided"] for a in arms})

    def fmt(r: dict[str, Any]) -> str:
        return f"{r['ratio']:.3f}, 95% CI [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}], {r['n_clusters']} splits"

    for a in arms:
        say(f"PRIMARY {a}: KL without anchors over KL held open: {fmt(primary[a])}, p = {primary[a]['p_two_sided']:.4f} against {BAR:g} (Holm over {len(arms)} {holm[a]:.4f}){mark}")
    say(f"VERDICT, the router without anchors at least halves the change: {verdict}{mark}")
    say()
    say("## Described, not tested")
    described: dict[str, Any] = {}
    for a in arms:
        described[a] = {
            "without_over_with_anchors": ana.infer(by_split(lambda m, s, a=a: math.log(kl(m, s, a, "no_anchors") / kl(m, s, a, "anchors"))), None),
            "with_anchors_over_held": ana.infer(by_split(lambda m, s, a=a: math.log(kl(m, s, a, "anchors") / held(m, s, a))), None),
        }
        say(f"{a}: KL without anchors over with them {fmt(described[a]['without_over_with_anchors'])}; with anchors over held open {fmt(described[a]['with_anchors_over_held'])}")
        for m in models:
            mine = [rows[m, s, a] for s in splits]
            mean = lambda f: sum(f(r) for r in mine) / len(mine)  # noqa: E731
            share = lambda r, mode: r[mode]["opened"]["open_tokens"] / r[mode]["opened"]["content_tokens"]  # noqa: E731
            say(
                f"  {m}: KL on T0 with anchors {mean(lambda r: r['anchors']['kl_t0']):.4f}, without {mean(lambda r: r['no_anchors']['kl_t0']):.4f}, "
                f"held open {mean(lambda r: sum(r['held_open']) / ss.N_TASKS):.4f}; tokens open with {100 * mean(lambda r: share(r, 'anchors')):.1f}%, "
                f"without {100 * mean(lambda r: share(r, 'no_anchors')):.1f}%; lift with {mean(lambda r: r['anchors']['mean_lift']):.3f}, "
                f"without {mean(lambda r: r['no_anchors']['mean_lift']):.3f}"
            )
    span = ss.SPAN
    for name, a in (("unconfined over span", ss.FREE), ("LoRA over span", ss.LORA)):
        if a in arms and span in arms:
            for mode in ("anchors", "no_anchors"):
                r = ana.infer(by_split(lambda m, s: math.log(kl(m, s, a, mode) / kl(m, s, span, mode))), None)
                described[f"{name}, {mode}"] = r
                say(f"{name}, {mode.replace('_', ' ')}: {fmt(r)}")

    result = {"experiment": EXPERIMENT, "checks": checks, "primary": primary, "holm_p": holm, "verdict": verdict, "described": described}
    out.mkdir(parents=True, exist_ok=True)
    core.atomic_write_json(out / "analysis.json", result)
    body = "\n".join(f"- {x.strip()}" if x and not x.startswith("##") else x for x in lines)
    (out / "E9_REPORT.md").write_text(f"# The router without its anchors on the base skills (E9)\n\n{body}\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=None, help="a stopped-stream config; with --analyze both, which is the default there")
    ap.add_argument("--num-threads", type=int, default=eg.DEFAULT_THREADS, help=f"at most {eg.MAX_THREADS}")
    ap.add_argument("--dry-run", action="store_true", help="check the source units and print the plan; loads no model")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args(argv)
    if not (1 <= args.num_threads <= eg.MAX_THREADS):
        raise SystemExit(f"--num-threads must lie between 1 and {eg.MAX_THREADS}, got {args.num_threads}")
    if args.analyze:
        cfgs = [eg.load_config(c) for c in args.config or DEFAULT_CONFIGS]
        analyze(cfgs, output_folder(cfgs[0]).parent)
        return
    if args.config is None or len(args.config) != 1:
        raise SystemExit("a run takes one --config")

    cfg = eg.load_config(args.config[0])
    exp, mcfg = cfg["experiment"], cfg["model"]
    eg.check_config(cfg)
    units, src, out_dir = plan(cfg), source_folder(cfg), output_folder(cfg)
    lacking = missing_sources(cfg, units)
    done = sum(unit_path(out_dir, s, a).exists() for s, a in units)
    print(f"[{EXPERIMENT}] {model_of(cfg)}: {len(units)} streams, {done} on disk, output {core._repo_rel_posix(out_dir)}; "
          f"source units absent or stale: {len(lacking)}", flush=True)
    if lacking:
        raise SystemExit(f"the stored campaign lacks {len(lacking)} units, e.g. {lacking[0]}")
    suite_a = ss.build_suite_a_dataset(seed=42, use_wikitext=bool(exp["use_wikitext"]))
    streams = {
        s: eg.with_answer_openings(cfg, eg.build_streams(suite_a, s, int(cfg["equal_gain"]["registered_split_seed"])))
        for s in dict.fromkeys(s for s, _ in units)
    }
    if args.dry_run:
        print(f"[{EXPERIMENT}] DRY RUN: no model loaded, nothing written")
        return

    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(int(exp["num_interop_threads"]))
    except RuntimeError:
        pass
    eg.write_provenance(out_dir, eg.build_provenance({"experiment": EXPERIMENT, "model_id": mcfg["model_id"], "cfg": cfg}, repo_root=eg.REPO_ROOT))
    runner = ss.CachedTailRunner.from_pretrained(
        str(mcfg["model_id"]),
        hook_layer=int(mcfg["hook_layer"]),
        hook_site=str(mcfg["hook_site"]),
        deeper_layer=int(mcfg["deeper_layer"]),
        cpu_bf16=bool(exp["cpu_bf16"]),
        local_files_only=bool(exp["local_files_only"]),
        num_threads=args.num_threads,
    )
    saes, _ = core.load_model_saes_from_cfg(cfg, need_multilayer=False, need_controls=False)
    code = {"git_commit": eg.git_commit(eg.REPO_ROOT), "code_diff_sha256": eg.code_diff_sha256(eg.REPO_ROOT), "num_threads": torch.get_num_threads()}
    t0 = time.perf_counter()
    run(ss.StreamBench(cfg, runner, saes[int(mcfg["hook_layer"])], suite_a), streams, units, src, out_dir, code=code)
    print(f"[{EXPERIMENT}] done in {(time.perf_counter() - t0) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
