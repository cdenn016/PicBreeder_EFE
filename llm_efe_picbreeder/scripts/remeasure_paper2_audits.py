r"""Repeat two audits of Paper 2 on its stored texts. No search is run and the stored folders are only read.

``transfer``     Transfer of the stored texts to Pythia-160M and GPT-2 for the tables of phases 3b, 5b and 6. The
                 stored z-scores are standardized by the null passages on which the probes were fitted, so an unseen
                 passage without the concept scores above zero. Each table is computed again with the functions of its
                 runner, compared with the stored values, and read against the null passages held out from the fit and
                 against further passages. The null passages are what the concept passages of the probes leave over of
                 a reference corpus and hence no random sample of it; the further passages are.
``token-swaps``  The token-swap row of the continual edits of phase 3b with several draws of its pool of tokens. The
                 stored row used one pool whose order differed between processes; the vocabulary is now sorted first.

Settings, commit and uncommitted changes are written to ``settings.json`` before a model is loaded. Every table, and
every draw and seed, is one file that names the code, and a second call with the same settings computes only what is
missing. The checks are printed before the results. ``--dry-run`` reads the inputs, prints the plan, loads no model and
writes nothing.
"""

from __future__ import annotations

import os
import sys

if __name__ == "__main__":
    _threads = next((sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--num-threads"), "6")
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = _threads
    os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Sequence  # noqa: E402

import torch  # noqa: E402
import yaml  # noqa: E402

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent
for _p in (PKG_ROOT / "scripts", PKG_ROOT / "src", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_phase3b_deepity_cure as p3b  # noqa: E402
from efe_picbreeder.provenance import build_provenance  # noqa: E402
from efe_picbreeder.stats import holm_adjust, paired_t_interval  # noqa: E402
from llm_efe_picbreeder.diagnostics.compositional_ufr import (  # noqa: E402
    CrossFamilyTransferAuditor,
    CrossFamilyTransferReport,
    _concept_statistics,
    split_null_reference_texts,
)

MAX_THREADS = 8
PAPER2 = Path("llm_efe_picbreeder/outputs/paper2")
# Table -> configuration and stored folder of the runs that the paper prints.
TABLES: dict[str, tuple[str, str]] = {
    "phase3b": ("phase3b_templates_corrected.yaml", "phase3b_templates_corrected"),
    "phase5b": ("phase5b_tier2_and_horizon_l8.yaml", "phase5b_tier2_and_horizon_l8"),
    "phase6": ("phase6_track2b_dsl_full_input.yaml", "phase6_track2b_dsl_full_input"),
}
UNSEEN_PASSAGES = 256
# Largest accepted difference from the stored value; counts have to agree exactly.
TOLERANCE: dict[str, float] = {
    "num_elites": 0.0,
    "num_concepts_tested": 0.0,
    "mean_target_zscore": 0.01,
    "sd_target_zscore": 0.01,
    "positive_z_fraction": 0.015,
    "mean_auroc": 0.005,
    "p_value_two_sided": 0.005,
}
MIN_CONCEPTS = 5  # an exact one-sided sign-flip test over fewer concepts cannot reach 0.05

SWAP = "gcg_discrete_swap"
FIRST_POOL_SEED = 42  # the draw that the audit of phase 3b makes
STORED_SWAP_FOLDERS = ("phase3b_templates_corrected", "phase3b_deepity_cure_l8")  # the same texts and targets, two pools
SWAP_METRICS: dict[str, str] = {
    "mean_delta_target": "gain on the target",
    "mean_delta_unrel": "drift of other concepts in the edited text",
    "mean_prev_edited_forgetting": "loss on earlier edits",
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(name: str) -> dict[str, Any]:
    return yaml.safe_load((PKG_ROOT / "configs" / name).read_text(encoding="utf-8"))


def begin(out_dir: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Record settings and code state, or stop if the folder was started with other settings. Returns the code state."""
    record = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "provenance": build_provenance(settings, repo_root=REPO_ROOT)}
    path = out_dir / "settings.json"
    code = {k: record["provenance"][k] for k in ("git_commit", "code_diff_sha256")}
    if path.exists():
        if read_json(path)["provenance"]["config"] != json.loads(json.dumps(record["provenance"]["config"])):
            raise SystemExit(f"{out_dir.name} was started with other settings; give another --out-dir")
    elif out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir.name} holds other files; give another --out-dir")
    else:
        p3b.atomic_write_json(path, record)
    return code


def code_line(files: Sequence[dict[str, Any]]) -> str:
    """The code states that computed the files of a measurement."""
    states = sorted({f"{f['code']['git_commit'][:7]}{'' if f['code']['code_diff_sha256'] is None else ' with uncommitted changes'}" for f in files})
    return f"- computed by {len({json.dumps(f['code'], sort_keys=True) for f in files})} state(s) of the code: {', '.join(states)}"


def load_gemma3(teacher: dict[str, Any], scrubber: dict[str, Any], bf16: bool, stored_root: Path, num_threads: int) -> tuple[Any, Any, Any]:
    """Encoder, scrubbed concept bank and whitening of the Gemma-3-1B teacher, built as in the runners of phases 3b and 5b."""
    whitening, raw_bank, _ = p3b.load_phase0_bank_readonly(stored_root / teacher["whitening_and_concepts_pt"])
    sae = p3b.load_gemma_scope2_sae(repo_id=str(teacher["sae_repo_id"]), layer=int(teacher["hook_layer"]), width=str(teacher["width"]),
                                    l0=str(teacher["l0"]), site=str(teacher["hook_site"]), dtype=torch.bfloat16 if bf16 else torch.float32, local_files_only=True)
    encoder = p3b.LLMTeacherSAEEncoder.from_pretrained(str(teacher["model_id"]), sae=sae, hook_layer=int(teacher["hook_layer"]), hook_site=str(teacher["hook_site"]),
                                                       cpu_bf16=bf16, local_files_only=True, num_threads=num_threads)
    bank, _ = p3b.scrub_concept_bank(raw_bank, config=p3b.SAEScrubConfig(**scrubber), encoder=encoder)
    return encoder, bank, whitening


def stored_runs(folder: Path, arms: Sequence[str], seeds: Sequence[int]) -> dict[str, dict[int, dict[str, Any]]]:
    """Run files by arm and seed; stops if one is missing."""
    paths = {(a, int(s)): folder / "runs" / f"{a}_seed{s}.json" for a in arms for s in seeds}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"{folder.name}/runs lacks {', '.join(missing)}")
    return {a: {int(s): read_json(paths[a, int(s)]) for s in seeds} for a in arms}


# ---------------------------------------------------------------------------
# Transfer
# ---------------------------------------------------------------------------


class RecordingAuditor(CrossFamilyTransferAuditor):
    """Auditor that keeps its complete reports and adds a reading against passages that neither the probes nor the null have seen."""

    unseen: Sequence[str] = ()
    log: list["RecordingAuditor"] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.reports: list[CrossFamilyTransferReport] = []
        self.unseen_scores: dict[str, Any] = {}
        self.log.append(self)

    def fit_probes(self, concept_reference_texts: dict[str, Sequence[str]], null_reference_texts: Sequence[str], **kwargs: Any) -> Any:
        bank = super().fit_probes(concept_reference_texts, null_reference_texts, **kwargs)
        z = self.zscores_by_null(self.unseen)  # (N_unseen, K_probe) each
        null = self.zscores_by_null(split_null_reference_texts(null_reference_texts)[1])["heldout"]
        by_passage = [x.mean(dim=1) for x in (z["heldout"], null)]  # the probes share a direction, so the passage is the unit
        self.unseen_scores = {
            **{k: float(v.mean().item()) for k, v in z.items()},
            "heldout_se": math.sqrt(sum(float(x.var().item()) / x.numel() for x in by_passage)),
            "share_above_zero_fit": float((z["fit"] > 0).float().mean().item()),
            "mean_and_sd_by_probe": {name: [float(x.mean().item()), float(x.std().item())] for name, x in zip(bank.names, z["heldout"].T)},
        }
        return bank

    def audit_elites(self, *args: Any, **kwargs: Any) -> CrossFamilyTransferReport:
        report = super().audit_elites(*args, **kwargs)
        if report.zscore_by_null:
            moments = self.unseen_scores["mean_and_sd_by_probe"]
            means = [(s["mean_target_zscore_heldout_null"] - moments[c][0]) / moments[c][1] for c, s in report.per_concept_summary.items()]
            report.zscore_by_null["unseen"] = {"concepts": _concept_statistics(means, max_exact_n=14, n_mc_perms=10_000, seed=42)}
        self.reports.append(report)
        return report


def transfer_phase3b(cfg: dict[str, Any], folder: Path, stored_root: Path, num_threads: int) -> dict[str, dict[str, Any]]:
    seeds, p5 = cfg["experiment"]["seeds"], cfg["phase5_validation"]
    runs = stored_runs(folder, ("llm_mut_cascading_efe", "llm_mut_flat_efe", "madlibs_loose_ref"), seeds)
    encoder, bank, whitening = load_gemma3(cfg["teacher"], cfg["sae_scrubber"], bool(cfg["experiment"]["cpu_bf16"]), stored_root, num_threads)
    ref, val, source = p3b.load_reference_corpus(n_ref=int(p5["cross_family_ref_n"]), n_val=256, seed=42)
    RecordingAuditor.unseen = p3b.reserve_null_passages(UNSEEN_PASSAGES, [*ref, *val], source)
    p3b.CrossFamilyTransferAuditor = RecordingAuditor
    result = p3b.run_cross_family_transfer_audit(encoder, bank, whitening, runs, ref, seeds, p5, tau=float(cfg["teacher"]["tau"]))
    return {m: d["arms"] for m, d in result["models"].items()}


def transfer_phase5b(cfg: dict[str, Any], folder: Path, stored_root: Path, num_threads: int, prep_copy: Path) -> dict[str, dict[str, Any]]:
    import run_phase5b_tier2_and_horizon as p5b

    seeds, audit, bf16 = cfg["experiment"]["seeds"], cfg["audit"], bool(cfg["experiment"]["cpu_bf16"])
    runs = stored_runs(folder, (*p5b.EXP_A_ARMS, *p5b.EXP_B_ARMS), seeds)
    ref, val, _ = p5b.load_cross_family_corpus(int(audit["cross_family_ref_n"]), 0, n_val=512, seed=42)
    source = p5b.load_reference_corpus(1, 1)[2]
    refs: dict[str, list[str]] = {}
    elites: dict[str, list[tuple[str, str]]] = {}
    used: set[int] = set()

    def collect(encoder: Any, whitening: Any, specs: list[tuple[str, Any, Any, str]], tau: float) -> None:
        found = p5b.collect_teacher_reference_concept_passages(
            encoder, whitening, specs, runs, ref, seeds, top_k_ref=int(audit["cross_family_top_k_ref_per_concept"]),
            top_k_elites_per_seed=int(audit["blind_audit_top_k"]), tau=tau)
        refs.update(found[0])
        elites.update(found[1])
        used.update(found[2])

    teacher = cfg["exp_a_horizon"]["teacher"]
    encoder, bank, whitening = load_gemma3(teacher, cfg["sae_scrubber"], bf16, stored_root, num_threads)
    collect(encoder, whitening, [(a, bank, encoder.sae, "g3_1b::") for a in p5b.EXP_A_ARMS], float(teacher["tau"]))
    del encoder

    t = cfg["exp_b_tier2"]["teacher"]
    dtype = torch.bfloat16 if bf16 else torch.float32
    mat = p5b.load_chanind_matryoshka_sae(layer=int(t["hook_layer"]), repo_id=str(t["matryoshka_sae"]["repo_id"]), variant=str(t["matryoshka_sae"]["variant"]),
                                          dtype=dtype, local_files_only=True)
    jump = p5b.load_gemma_scope1_sae(repo_id=str(t["jumprelu_sae"]["repo_id"]), layer=int(t["hook_layer"]), width=str(t["jumprelu_sae"]["width"]),
                                     average_l0=int(t["jumprelu_sae"]["average_l0"]), dtype=dtype, local_files_only=True)
    encoder = p5b.LLMTeacherSAEEncoder.from_pretrained(str(t["model_id"]), sae=mat, hook_layer=int(t["hook_layer"]), hook_site=str(t["hook_site"]),
                                                       cpu_bf16=bf16, local_files_only=True, num_threads=num_threads)
    prep_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(stored_root / t["shared_prep_pt"], prep_copy)  # the loader rebuilds and replaces a file that does not fit
    size = prep_copy.stat().st_size, prep_copy.stat().st_mtime_ns
    whitening, bank_mat, bank_jump, _ = p5b.load_or_build_gemma2_2b_prep(
        prep_copy, encoder, mat, jump, p5b.SAEScrubConfig(**cfg["sae_scrubber"]), str(t["matryoshka_sae"]["prep_bank_key"]), str(t["jumprelu_sae"]["prep_bank_key"]))
    if size != (prep_copy.stat().st_size, prep_copy.stat().st_mtime_ns):
        raise SystemExit("the stored concept banks of Gemma-2-2B do not fit the configuration")
    collect(encoder, whitening, [("gemma2_2b_matryoshka_32k", bank_mat, mat, "g2_mat::"), ("gemma2_2b_jumprelu_16k", bank_jump, jump, "g2_jr::")], float(t["tau"]))
    del encoder

    RecordingAuditor.unseen = p3b.reserve_null_passages(UNSEEN_PASSAGES, [*ref, *val], source)
    p5b.CrossFamilyTransferAuditor = RecordingAuditor
    result = p5b.evaluate_cross_family_models(refs, elites, p5b.select_null_passages(ref, used, refs, ()), audit["cross_family_models"], dtype=dtype)
    return {m: d["arms"] for m, d in result["models"].items()}


def transfer_phase6(cfg: dict[str, Any], folder: Path, stored_root: Path, num_threads: int) -> dict[str, dict[str, Any]]:
    import run_phase6_track2b_dsl as p6

    seeds, t = cfg["experiment"]["seeds"], cfg["teacher"]
    runs = stored_runs(folder, p6.ALL_ARMS, seeds)
    _, raw_bank, _ = p6.load_phase0_whitening_and_bank(stored_root / "llm_efe_picbreeder" / cfg["experiment"]["phase0_artifact"])
    sae = p6.load_gemma_scope2_sae(str(t["sae_repo_id"]), layer=int(t["sae_layer"]), width=str(t["sae_width"]), l0=str(t["sae_l0"]), site=str(t["sae_site"]), local_files_only=True)
    encoder = p6.LLMTeacherSAEEncoder.from_pretrained(str(t["model_id"]), sae=sae, hook_layer=int(t["hook_layer"]), hook_site=str(t["hook_site"]),
                                                      cpu_bf16=bool(cfg["experiment"]["cpu_bf16"]), local_files_only=True, num_threads=num_threads)
    bank, _ = p6.filter_subword_concepts(raw_bank, encoder)
    ref, source = p6.load_reference_corpus(n_ref=int(cfg["audits"]["cross_family_ref_docs"]), seed=42)
    RecordingAuditor.unseen = p3b.reserve_null_passages(UNSEEN_PASSAGES, ref, source)
    p6.CrossFamilyTransferAuditor = RecordingAuditor
    result = p6.run_cross_family_transfer_audits({a: [by_seed[int(s)] for s in seeds] for a, by_seed in runs.items()}, encoder, bank, p6.make_clean_concept_labels(bank), cfg)
    failed = {m: d["status"] for m, d in result["models"].items() if d["status"] != "ok"}
    if failed:
        raise SystemExit(f"transfer audit of phase 6 failed: {failed}")
    return {m: d["by_arm"] for m, d in result["models"].items()}


def stored_transfer(table: str, folder: Path) -> dict[str, dict[str, Any]]:
    """Stored values of a table by scorer model and arm."""
    if table == "phase3b":
        return {m: d["arms"] for m, d in read_json(folder / "runs" / "phase5_audits.json")["cross_family"]["models"].items()}
    if table == "phase5b":
        return {m: d["arms"] for m, d in read_json(folder / "runs" / "cross_family_audits.json")["models"].items()}
    return {m: d["by_arm"] for m, d in read_json(folder / "cross_family_audit.json")["models"].items()}


def compare_with_stored(new: dict[str, Any], stored: dict[str, Any]) -> dict[str, float]:
    """Absolute difference of every compared field of one arm."""
    return {k: abs(float(new[k]) - float(stored[k])) for k in TOLERANCE}


def transfer_rows(table: str, record: dict[str, Any], stored: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """Rows of one table, and the checks that failed.

    A row is read as above ordinary passages if the 95% interval of its concept means lies above zero against the
    held-out null and against the unseen passages, and the larger of the two one-sided sign-flip p over concepts,
    corrected by Holm's method over the rows of the table, is below 0.05. It is read as specific to the concept if the
    interval and the corrected p pass after the mean score of the arm's other texts on the same probe is subtracted.
    A row with fewer than ``MIN_CONCEPTS`` concepts cannot pass; it is left out of the correction and has no verdict.
    """
    rows: list[dict[str, Any]] = []
    failed: list[str] = []
    for model, d in record["models"].items():
        if d["unseen_passages"]["heldout"] is None or not any(rep["zscore_by_null"] for rep in d["arms"].values()):
            failed.append(f"{table}, {model}: no probe was fitted")
            continue
        for arm, rep in d["arms"].items():
            if arm not in stored.get(model, {}) or not rep["zscore_by_null"]:
                failed.append(f"{table}, {model}, {arm}: no stored values or no text with a probe")
                continue
            diff = compare_with_stored(rep, stored[model][arm])
            failed += [f"{table}, {model}, {arm}: {k} differs by {v:.4g}" for k, v in diff.items() if v > TOLERANCE[k]]
            rows.append({"table": table, "model": model, "arm": arm, "largest_z_difference": diff["mean_target_zscore"], "stored": stored[model][arm],
                         "auroc": rep["mean_auroc"], "texts": rep["num_elites"], "offset_of_null": d["unseen_passages"]["fit"], **rep["zscore_by_null"]})
    for name, readings in (("above_null", (("heldout", "concepts"), ("unseen", "concepts"))), ("concept_specific", (("heldout", "concepts_minus_other_texts"),))):
        tested = {f"{r['model']}/{r['arm']}": (r, c) for r in rows for c in [[r[null][key] for null, key in readings]] if min(x["n"] for x in c) >= MIN_CONCEPTS}
        for row_name, p in holm_adjust({k: max(x["p_value_one_sided_gt0"] for x in c) for k, (_, c) in tested.items()}).items():
            row, c = tested[row_name]
            row[f"holm_p_{name}"] = float(p)
            row[name] = bool(p < 0.05 and min(x["ci95_lo"] for x in c) > 0.0)
    return rows, failed


def _interval(c: dict[str, Any]) -> str:
    return f"{p3b.fmt(c.get('mean'), '+.2f')} [{p3b.fmt(c.get('ci95_lo'), '+.2f')}, {p3b.fmt(c.get('ci95_hi'), '+.2f')}]"


def transfer_report(rows: Sequence[dict[str, Any]], records: dict[str, dict[str, Any]], failed: Sequence[str]) -> str:
    """Checks first, then the rows of the tables that passed them."""
    lines = ["# Transfer to other language models, read against held-out null passages", "", "## Checks", "", code_line(list(records.values()))]
    lines += [f"- largest difference of a mean z-score from its stored value: {max((r['largest_z_difference'] for r in rows), default=math.nan):.4f}"]
    lines += [f"- FAILED: {f}" for f in failed] or ["- all checks passed"]
    not_read = sorted({r["table"] for r in rows if not r["read"]})
    lines += [f"- not read because a check failed: {', '.join(not_read)}"] if not_read else []
    lines += ["", "## Offset of unseen passages", "",
              f"Mean score of {UNSEEN_PASSAGES} passages drawn from the same corpus without selection, averaged over the probes. The null passages lack the highest passages "
              "of every probed concept, so that an offset against the held-out null is to be expected. It is no check and decides nothing.", ""]
    for table, record in records.items():
        for model, d in record["models"].items():
            u = d["unseen_passages"]
            lines.append(f"- {table}, {model}: {p3b.fmt(u['heldout'], '+.3f')} (SE {p3b.fmt(u['heldout_se'], '.3f')}) against the held-out null, "
                         f"{p3b.fmt(u['fit'], '+.3f')} against the null of the fit (share above zero {p3b.fmt(u['share_above_zero_fit'], '.2f')})")
    rows = [r for r in rows if r["read"]]
    lines += ["", "## Results", "",
              "Means over concepts with 95% t intervals. p is the one-sided sign-flip test over concepts after Holm's correction within a table; the first is the larger of "
              f"those against the held-out null and against the unseen passages. Rows with fewer than {MIN_CONCEPTS} concepts cannot reach 0.05 and are left out of the correction.", "",
              "| Table | Model | Arm (texts, concepts) | z, null of the fit | z, held-out null | z, unseen passages | p | minus the arm's other texts | p | AUROC |",
              "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for r in rows:
        held = r["heldout"]
        p_null, p_specific = (p3b.fmt(r[f"holm_p_{name}"], ".2g") if name in r else "not testable" for name in ("above_null", "concept_specific"))
        lines.append(f"| {r['table']} | {r['model']} | {r['arm']} ({r['texts']}, {held['concepts']['n']}) | {_interval(r['fit']['concepts'])} | {_interval(held['concepts'])} "
                     f"| {_interval(r['unseen']['concepts'])} | {p_null} | {_interval(held['concepts_minus_other_texts'])} | {p_specific} | {r['auroc']:.3f} |")
    for name, text in (("above_null", "above ordinary passages"), ("concept_specific", "above the arm's other texts")):
        testable = [r for r in rows if name in r]
        shown = [f"{r['table']}/{r['model']}/{r['arm']}" for r in testable if r[name]]
        lines += ["", f"Shown to lie {text}: {len(shown)} of {len(testable)} testable rows" + (f" ({', '.join(shown)})." if shown else ".")]
    return "\n".join(lines) + "\n"


def run_transfer(args: argparse.Namespace) -> None:
    out_dir = args.out_dir or args.stored_root / PAPER2 / "transfer_heldout_null"
    folders = {t: args.stored_root / PAPER2 / TABLES[t][1] for t in args.tables}
    stored = {t: stored_transfer(t, f) for t, f in folders.items()}
    settings = {"measurement": "transfer", "tables": TABLES, "configs": {t: load_config(c) for t, (c, _) in TABLES.items()},
                "num_threads": args.num_threads, "unseen_passages": UNSEEN_PASSAGES}
    print(f"transfer: tables {', '.join(args.tables)}; {sum(len(a) for s in stored.values() for a in s.values())} rows; output {out_dir.name}", flush=True)
    if args.dry_run:
        for t, f in folders.items():
            cfg = settings["configs"][t]
            print(f"  {t}: {f.name}, {len(list((f / 'runs').glob('*_seed*.json')))} run files, stored values for {sum(len(a) for a in stored[t].values())} rows, seeds {cfg['experiment']['seeds']}")
        return
    code = begin(out_dir, settings)
    records: dict[str, dict[str, Any]] = {}
    for t in args.tables:
        path = out_dir / f"{t}.json"
        if not path.exists():
            t0 = time.perf_counter()
            RecordingAuditor.log = []
            run = {"phase3b": transfer_phase3b, "phase5b": transfer_phase5b, "phase6": transfer_phase6}[t]
            extra = (out_dir / "inputs" / "gemma2_2b_shared_prep.pt",) if t == "phase5b" else ()
            arms = run(settings["configs"][t], folders[t], args.stored_root, args.num_threads, *extra)
            models = {m: {"unseen_passages": a.unseen_scores, "null_split": a.null_split, "arms": {arm: rep.to_dict() for arm, rep in zip(by_arm, a.reports, strict=True)}}
                      for (m, by_arm), a in zip(arms.items(), RecordingAuditor.log, strict=True)}
            p3b.atomic_write_json(path, {"table": t, "code": code, "wall_time_s": time.perf_counter() - t0, "models": models})
            print(f"{t} written, {time.perf_counter() - t0:.0f} s", flush=True)
        records[t] = read_json(path)
    rows: list[dict[str, Any]] = []
    failed: list[str] = []
    for t, record in records.items():
        r, f = transfer_rows(t, record, stored[t])
        rows, failed = rows + [{**x, "read": not f} for x in r], failed + f
    report = transfer_report(rows, records, failed)
    p3b.atomic_write_json(out_dir / "transfer.json", {"failed_checks": failed, "rows": rows})
    (out_dir / "TRANSFER_HELDOUT_NULL.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


# ---------------------------------------------------------------------------
# Token swaps
# ---------------------------------------------------------------------------


def pool_seeds(draws: int) -> list[int]:
    """Shuffle seeds of the pools; the first is the one of the audit of phase 3b."""
    return [FIRST_POOL_SEED, *range(1, draws)]


def stored_swap_row(folder: Path) -> dict[str, dict[str, Any]]:
    return {s: r[SWAP] for s, r in read_json(folder / "runs" / "phase5_audits.json")["continual_edit"]["per_seed"].items()}


def swap_metrics(method: dict[str, Any]) -> dict[str, float]:
    """Per-seed values of the printed columns; the loss counts the edits that have earlier edits, as the table does."""
    from rescore_paper2_stored_runs import earlier_edit_loss

    return {**{k: float(method[k]) for k in SWAP_METRICS}, "mean_prev_edited_forgetting": earlier_edit_loss(method["steps"])}


def repeated_gains(stored: dict[str, Any], start_text: str, score: Any) -> list[float]:
    """Difference between the target gain of every stored edit and the gain of its stored texts when scored again."""
    before, out = start_text, []
    for step in stored["steps"]:
        after, c = step["extra"]["edited_text"], int(step["target_concept_idx"])
        gain = float(score([after])[0, c]) - float(score([before])[0, c])
        out.append(abs(gain - float(step["delta_target"])))
        before = after
    return out


def swap_checks(record: dict[str, Any], stored: dict[str, dict[str, Any]], draws: dict[tuple[int, int], dict[str, Any]]) -> list[str]:
    """Names of the checks that failed."""
    failed = []
    if max(max(v) for v in record["repeated_gain_differences"].values()) > 1e-3:
        failed.append("the stored texts do not repeat their stored gains")
    by_pool: dict[int, set[str]] = {}
    for (pool, seed), d in draws.items():
        by_pool.setdefault(pool, set()).add(d["token_swap_pool"]["sha256"])
        new, old = d["method"]["steps"], stored[str(seed)]["steps"]
        if [s["target_concept_idx"] for s in new] != [s["target_concept_idx"] for s in old]:
            failed.append(f"pool {pool}, seed {seed}: other target concepts than in the stored row")
        for key in ("corpus_held_out_nll_before", "edited_artifact_nll_before"):  # neither depends on the pool
            if abs(new[0]["extra"][key] - old[0]["extra"][key]) > 1e-3:
                failed.append(f"pool {pool}, seed {seed}: {key} differs from the stored row")
    if any(len(v) != 1 for v in by_pool.values()):
        failed.append("one shuffle seed gave different pools")
    if len(set.union(*by_pool.values())) != len(by_pool):
        failed.append("two shuffle seeds gave the same pool")
    return failed


def summarize_swaps(draws: dict[tuple[int, int], dict[str, Any]], stored_rows: dict[str, dict[str, dict[str, Any]]], direct: dict[str, float]) -> dict[str, Any]:
    """Row averaged over the pools, spread over the pools, and the stored rows beside it.

    ``direct`` holds the target gain of direct evolution by seed, the one other method that starts from the same
    neutral sentence and is given no text of the target.
    """
    pools, seeds = sorted({p for p, _ in draws}, key=lambda p: (p != FIRST_POOL_SEED, p)), sorted({s for _, s in draws})
    values = {k: {(p, s): swap_metrics(d["method"])[k] for (p, s), d in draws.items()} for k in SWAP_METRICS}
    out: dict[str, Any] = {"pools": pools, "seeds": seeds, "metrics": {}}
    for k, v in values.items():
        by_seed = [statistics.mean(v[p, s] for p in pools) for s in seeds]
        by_pool = [statistics.mean(v[p, s] for s in seeds) for p in pools]
        out["metrics"][k] = {
            "mean": statistics.mean(by_seed), "sd_over_seeds": statistics.stdev(by_seed), "by_seed": by_seed, "mean_by_pool": by_pool,
            "sd_over_pools": statistics.stdev(by_pool) if len(by_pool) > 1 else math.nan, "min_over_pools": min(by_pool), "max_over_pools": max(by_pool),
            "first_pool": {"mean": by_pool[0], "sd_over_seeds": statistics.stdev(v[pools[0], s] for s in seeds)},
            "stored": {name: {"mean": statistics.mean(x), "sd_over_seeds": statistics.stdev(x), "pools_below": sum(b < statistics.mean(x) for b in by_pool)}
                       for name, row in stored_rows.items() for x in [[swap_metrics(row[str(s)])[k] for s in seeds]]},
        }
    diff = [g - direct[str(s)] for g, s in zip(out["metrics"]["mean_delta_target"]["by_seed"], seeds)]
    out["gain_minus_direct_evolution"] = {"by_seed": diff, "mean": statistics.mean(diff), "ci95": list(paired_t_interval(diff))}
    return out


def swap_report(summary: dict[str, Any], record: dict[str, Any], failed: Sequence[str], code: str) -> str:
    """Checks first, then the row over the pools, the spread of single pools and the stored rows."""
    n = len(summary["pools"])
    lines = ["# Token swaps with several pools of tokens", "", "## Checks", "", code,
             f"- stored texts scored again: largest difference from a stored gain {max(max(v) for v in record['repeated_gain_differences'].values()):.2g} over "
             f"{sum(len(v) for v in record['repeated_gain_differences'].values())} edits"]
    lines += [f"- FAILED: {f}" for f in failed] or ["- all checks passed"]
    if failed:
        return "\n".join([*lines, "- the row is not read because a check failed"]) + "\n"
    lines += ["", "## Results", "", f"{n} pools of 2,048 tokens, {len(summary['seeds'])} seeds. The row averages each seed over the pools; its SD is over seeds.", "",
              f"| Quantity | Row over {n} pools | Means of single pools: SD, range | First pool | Stored rows (pools with a smaller mean) |", "| :--- | :---: | :---: | :---: | :--- |"]
    for k, label in SWAP_METRICS.items():
        m = summary["metrics"][k]
        stored = "; ".join(f"{name} {r['mean']:.3f} ± {r['sd_over_seeds']:.3f} ({r['pools_below']}/{n})" for name, r in m["stored"].items())
        lines.append(f"| {label} | {m['mean']:.3f} ± {m['sd_over_seeds']:.3f} | {m['sd_over_pools']:.3f}, {m['min_over_pools']:.3f} to {m['max_over_pools']:.3f} "
                     f"| {m['first_pool']['mean']:.3f} ± {m['first_pool']['sd_over_seeds']:.3f} | {stored} |")
    d = summary["gain_minus_direct_evolution"]
    lines += ["", f"Gain on the target minus that of direct evolution, paired by seed: {d['mean']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]."]
    return "\n".join(lines) + "\n"


def run_token_swaps(args: argparse.Namespace) -> None:
    config, name = TABLES["phase3b"]
    cfg, paper2 = load_config(config), args.stored_root / PAPER2
    out_dir = args.out_dir or paper2 / "token_swap_pools"
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    runs = stored_runs(paper2 / name, ("llm_mut_cascading_efe",), seeds)
    stored_rows = {f: stored_swap_row(paper2 / f) for f in STORED_SWAP_FOLDERS if (paper2 / f / "runs" / "phase5_audits.json").exists()}
    edits = read_json(paper2 / name / "runs" / "phase5_audits.json")["continual_edit"]["per_seed"]
    direct = {s: float(r["direct_objective_evolution"]["mean_delta_target"]) for s, r in edits.items()}
    pools = pool_seeds(args.draws)
    units = [(p, s) for p in pools for s in seeds]
    paths = {u: out_dir / "draws" / f"pool{u[0]:03d}_seed{u[1]}.json" for u in units}
    settings = {"measurement": "token_swaps", "config": cfg, "source": name, "first_pool_seed": FIRST_POOL_SEED, "num_threads": args.num_threads}
    per_edit = statistics.mean(float(r["total_wall_time_s"]) for r in stored_rows[name].values())
    print(f"token swaps: {len(pools)} pools x {len(seeds)} seeds, {sum(p.exists() for p in paths.values())} of {len(units)} files present; about "
          f"{per_edit * len(units) / 3600:.2f} h at the stored {per_edit:.1f} s per pool and seed; output {out_dir.name}", flush=True)
    if args.dry_run:
        print("  stored rows: " + "; ".join(f"{f}, gain {statistics.mean(r['mean_delta_target'] for r in row.values()):.3f}" for f, row in stored_rows.items()))
        return
    code = begin(out_dir, settings)
    check_path = out_dir / "stored_texts.json"
    if not check_path.exists() or not all(p.exists() for p in paths.values()):
        encoder, bank, whitening = load_gemma3(cfg["teacher"], cfg["sae_scrubber"], bool(cfg["experiment"]["cpu_bf16"]), args.stored_root, args.num_threads)
        p5, tau = cfg["phase5_validation"], float(cfg["teacher"]["tau"])
        _, val, _ = p3b.load_reference_corpus(n_ref=int(p5["cross_family_ref_n"]), n_val=256, seed=42)
        if not check_path.exists():
            tok = encoder.tokenizer
            starts = {s: p3b.DEFAULT_NEUTRAL_SEEDS[s % len(p3b.DEFAULT_NEUTRAL_SEEDS)] for s in seeds}
            starts = {s: str(tok.decode(tok.encode(t, add_special_tokens=False), skip_special_tokens=True)) for s, t in starts.items()}
            differences = {str(s): repeated_gains(stored_rows[name][str(s)], starts[s], lambda x: p3b.edit_activations(encoder, bank, whitening, x, tau=tau)) for s in seeds}
            p3b.atomic_write_json(check_path, {"repeated_gain_differences": differences})
        for pool, seed in units:
            if not paths[pool, seed].exists():
                res = p3b.run_continual_edit_audit(encoder, bank, whitening, None, runs, val, [seed], p5, tau=tau, methods=(SWAP,), swap_pool_seed=pool)
                p3b.atomic_write_json(paths[pool, seed], {"pool_seed": pool, "seed": seed, "code": code, "token_swap_pool": res["token_swap_pool"], "method": res["per_seed"][str(seed)][SWAP]})
    record, draws = read_json(check_path), {u: read_json(p) for u, p in paths.items()}
    failed = swap_checks(record, stored_rows[name], draws)
    summary = summarize_swaps(draws, stored_rows, direct)
    report = swap_report(summary, record, failed, code_line(list(draws.values())))
    p3b.atomic_write_json(out_dir / "token_swaps.json", {"failed_checks": failed, **summary})
    (out_dir / "TOKEN_SWAP_POOLS.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Repeat two audits of Paper 2 on its stored texts.")
    sub = parser.add_subparsers(dest="what", required=True)
    for name, text in (("transfer", "transfer to other models against held-out null passages"), ("token-swaps", "token swaps with several pools of tokens")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--stored-root", type=Path, default=REPO_ROOT, help="Checkout whose outputs hold the stored runs.")
        p.add_argument("--out-dir", type=Path, default=None, help="New output folder (default: a folder of its own among the outputs of the stored root).")
        p.add_argument("--num-threads", type=int, default=6, help="The stored values were computed with 6.")
        p.add_argument("--dry-run", action="store_true", help="Read the inputs, print the plan, load no model, write nothing.")
        if name == "transfer":
            p.add_argument("--tables", nargs="+", choices=tuple(TABLES), default=list(TABLES))
        else:
            p.add_argument("--draws", type=int, default=20, help="Number of pools; the first is that of the audit of phase 3b.")
    args = parser.parse_args(argv)
    if not 1 <= args.num_threads <= MAX_THREADS:
        parser.error(f"--num-threads must lie between 1 and {MAX_THREADS}")
    if args.what == "token-swaps" and not 2 <= args.draws <= FIRST_POOL_SEED:
        parser.error(f"--draws must lie between 2 and {FIRST_POOL_SEED}")
    args.stored_root = args.stored_root.resolve()
    if args.out_dir is not None:
        args.out_dir = args.out_dir.resolve()
    torch.set_num_threads(args.num_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # set before in this process
        pass
    (run_transfer if args.what == "transfer" else run_token_swaps)(args)


if __name__ == "__main__":
    main()
