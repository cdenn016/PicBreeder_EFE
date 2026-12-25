r"""Recompute three results of Paper 2 from the stored runs, without repeating a search. The stored folders are only read.

``retention``      share of the bursts whose refined text, or a descendant, still heads its niche. A burst without gain
                   refined nothing, so its text is the source, which the stored count overlooked. Prints a table.
``earlier-edits``  loss on the concepts edited before, over the edits that have such concepts. Prints a table.
``composition``    ``Delta_comp`` of the best texts recorded in phase 3 against every content word that they print.
                   Loads the teacher and writes one JSON file into a new folder; ``--dry-run`` only counts the words.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent
for _p in (PKG_ROOT / "scripts", PKG_ROOT / "src", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_ROOT = PKG_ROOT / "outputs" / "paper2"
MAX_THREADS = 8
FULL, NULL = "full_curated_sae_eot", "random_madlibs_null"


def _runs(root: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    """Folder name and content of every stored run file below ``root``."""
    for path in sorted(root.glob("*/runs/*_seed*.json")):
        yield path.parents[1].name, json.loads(path.read_text(encoding="utf-8"))


def _mean_sd(values: Sequence[float]) -> str:
    sd = statistics.stdev(values) if len(values) > 1 else math.nan
    return f"{statistics.mean(values):.3f} +/- {sd:.3f}"


# ---------------------------------------------------------------------------
# Burst retention
# ---------------------------------------------------------------------------


def _burst_blocks(run: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Burst records and cascade summary of a run; phase 6 stores them under names of its own."""
    return run.get("burst_records", run.get("bursts", [])), run.get("cascade_summary", run.get("cascades", {}))


def recount_retention(run: dict[str, Any]) -> tuple[int, int, int]:
    """``(bursts, retained as stored, retained when the leading source of a burst without gain counts)`` of one run.

    The records do not show whether another text that leads the niche descends from such a source, so the last number
    is a lower bound.
    """
    bursts, cascades = _burst_blocks(run)
    records = {r["burst_id"]: r for r in bursts}
    per_burst = cascades["burst_top1_retention"]["per_burst"]
    source_leads = [
        records[b["burst_id"]]["u_detail_eot_gain"] <= 0.0
        and b["final_top1_genome_id"] == records[b["burst_id"]]["source_genome_id"]
        for b in per_burst
    ]
    stored = [bool(b["retained"]) for b in per_burst]
    return len(per_burst), sum(stored), sum(a or b for a, b in zip(stored, source_leads))


def print_retention(root: Path) -> None:
    counts: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    for folder, run in _runs(root):
        if _burst_blocks(run)[0]:
            counts.setdefault((folder, run["arm"]), []).append(recount_retention(run))
    print("folder, arm: bursts retained as stored -> recounted; mean rate +/- SD over seeds")
    for (folder, arm), rows in counts.items():
        n, stored, now = (sum(r[k] for r in rows) for k in range(3))
        rates = [_mean_sd([r[k] / r[0] for r in rows]) for k in (1, 2)]
        print(f"{folder}, {arm}: {stored}/{n} -> {now}/{n}; {rates[0]} -> {rates[1]}")


# ---------------------------------------------------------------------------
# Loss on earlier edits
# ---------------------------------------------------------------------------


def earlier_edit_loss(steps: Sequence[dict[str, Any]]) -> float:
    """Mean loss on the concepts edited before, over the edits that follow an edit of another concept."""
    targets = [s["target_concept_idx"] for s in steps]
    later = [s["prev_edited_forgetting_mean"] for i, s in enumerate(steps) if set(targets[:i]) - {targets[i]}]
    return statistics.mean(later) if later else math.nan


def print_earlier_edits(root: Path) -> None:
    print("folder, method: loss on earlier edits as stored -> over the edits that have earlier edits; mean +/- SD over seeds")
    for path in sorted(root.glob("*/runs/phase5_audits.json")):
        per_seed = json.loads(path.read_text(encoding="utf-8"))["continual_edit"]["per_seed"]
        for method in next(iter(per_seed.values())):
            stored = [seed[method]["mean_prev_edited_forgetting"] for seed in per_seed.values()]
            now = [earlier_edit_loss(seed[method]["steps"]) for seed in per_seed.values()]
            print(f"{path.parents[1].name}, {method}: {_mean_sd(stored)} -> {_mean_sd(now)}")


# ---------------------------------------------------------------------------
# Gain from composition
# ---------------------------------------------------------------------------


def rescore_elites(
    elites: Sequence[dict[str, Any]],
    words_of: Callable[[str], list[str]],
    activation: Callable[[str, int], tuple[float, float]],
) -> list[dict[str, Any]]:
    """``Delta_comp`` of recorded elites against the words they print.

    ``activation(word, feature)`` gives the activation of a word alone in the training views and in the held-out
    views. The activation of the whole text is the recorded one. ``leaf_check`` is the difference between the maximum
    over the recorded leaves now and as recorded; it is zero if teacher and concept bank are those of the run. A text
    of function words only has no word to compare with, so its gain is ``None`` and it enters no mean.
    """
    rows = []
    for e in elites:
        fid, words = int(e["sae_feature_id"]), words_of(e["realized_text"])
        scores = {w: activation(w, fid) for w in {*words, *e["leaves"]}}
        row: dict[str, Any] = {"rank": e["rank"], "sae_feature_id": fid, "realized_text": e["realized_text"], "words": words,
                               "words_not_in_leaves": [w for w in words if w not in e["leaves"]]}
        for k, view in enumerate(("v2", "v5")):
            top = max(words, key=lambda w: scores[w][k], default=None)
            row[f"top_word_{view}"] = top
            row[f"delta_comp_{view}"] = None if top is None else e[f"composed_s_pos_{view}"] - scores[top][k]
            row[f"delta_comp_{view}_stored"] = e[f"delta_comp_{view}"]
            row[f"leaf_check_{view}"] = max((scores[w][k] for w in e["leaves"]), default=0.0) - e[f"max_leaf_s_pos_{view}"]
        rows.append(row)
    return rows


def mean_of_defined(rows: Sequence[dict[str, Any]], key: str) -> float:
    """Mean of ``key`` over the rows that have a value; NaN if none has."""
    values = [r[key] for r in rows if r[key] is not None]
    return statistics.mean(values) if values else math.nan


def load_auditor(cfg: dict[str, Any], num_threads: int) -> tuple[Any, list[int]]:
    """The auditor of phase 3 and the feature ids of its concept bank, built as in ``run_phase3_sae_eot_ablation.main``."""
    import run_phase3_sae_eot_ablation as p3
    import torch

    torch.set_num_threads(num_threads)
    t = cfg["teacher"]
    bf16 = bool(cfg["experiment"]["cpu_bf16"])
    whitening, bank, _ = p3.load_phase0_whitening_and_bank((REPO_ROOT / t["whitening_and_concepts_pt"]).resolve())
    sae = p3.load_gemma_scope2_sae(repo_id=t["sae_repo_id"], layer=int(t["hook_layer"]), width=t["width"], l0=t["l0"], site=t["hook_site"],
                                   dtype=torch.bfloat16 if bf16 else torch.float32, local_files_only=True)
    encoder = p3.LLMTeacherSAEEncoder.from_pretrained(t["model_id"], sae=sae, hook_layer=int(t["hook_layer"]), hook_site=t["hook_site"],
                                                      cpu_bf16=bf16, local_files_only=True, num_threads=num_threads)
    auditor = p3.UniformPhase3Auditor(encoder, bank, whitening, realizer=None, nat_cfg=p3.NaturalnessConfig(**cfg["naturalness"]),
                                      tau=float(t["tau"]), top_q=float(t["top_q"]), max_length=int(t["max_length"]))
    return auditor, [int(x) for x in bank.pos_sae_indices.tolist()]


def run_composition(root: Path, out_dir: Path, config: Path, num_threads: int, dry_run: bool) -> None:
    from llm_efe_picbreeder.substrates.track2_concept_dag.lexicon import extract_content_words

    source = root / "phase3_sae_eot"
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((source / "runs").glob("*_seed*.json"))]
    runs = [r for r in runs if r.get("top_elites")]
    if not runs:
        raise SystemExit(f"no recorded texts in {source.name}/runs")
    elites = [e for r in runs for e in r["top_elites"]]
    words = sorted({w for e in elites for w in (*extract_content_words(e["realized_text"]), *e["leaves"])})
    empty = sum(not extract_content_words(e["realized_text"]) for e in elites)
    print(f"{len(elites)} texts of {len(runs)} runs, {len(words)} distinct words; output {out_dir.name}", flush=True)
    print(f"{empty} of these texts have no content word and enter no mean of the rescored gain", flush=True)
    target = out_dir / "delta_comp.json"
    if target.exists():
        raise SystemExit(f"{out_dir.name}/{target.name} exists; give another --out-dir")
    if dry_run:
        return

    import run_phase3_sae_eot_ablation as p3
    import yaml
    from efe_picbreeder.provenance import build_provenance

    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    auditor, feature_ids = load_auditor(cfg, num_threads)
    auditor._ensure_leaves_cached(words)

    def activation(word: str, fid: int) -> tuple[float, float]:
        c = feature_ids.index(fid)  # a rebuilt bank holds the same features in another order
        return float(auditor._leaf_cache_v2[word][c]), float(auditor._leaf_cache_v5[word][c])

    rows: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for r in runs:
        rows.setdefault(r["regime"], {})[int(r["seed"])] = rescore_elites(r["top_elites"], extract_content_words, activation)
    seeds = sorted({s for by_seed in rows.values() for s in by_seed})
    keys = ("delta_comp_v2_stored", "delta_comp_v2", "delta_comp_v5_stored", "delta_comp_v5")
    means = {arm: {k: [mean_of_defined(by_seed[s], k) for s in sorted(by_seed)] for k in keys} for arm, by_seed in rows.items()}
    summary = {arm: {k: p3.summarize_seeds(v) for k, v in m.items()} for arm, m in means.items()}
    versus_null = {k: p3.paired_seed_stats(means[FULL][k], means[NULL][k], higher_is_better=True, seed=42).to_dict() for k in keys}
    leaf_check = max(abs(x[f"leaf_check_{v}"]) for by_seed in rows.values() for xs in by_seed.values() for x in xs for v in ("v2", "v5"))
    p3.atomic_write_json(target, {
        "source": f"{root.name}/{source.name}", "config": config.name, "seeds": seeds,
        "provenance": build_provenance({"config": cfg, "num_threads": num_threads}, repo_root=REPO_ROOT),
        "texts": "the recorded best texts of each run: 16 for seed 42 and 8 for the other seeds",
        "texts_without_content_words": [
            {"arm": arm, "seed": s, "rank": x["rank"], "realized_text": x["realized_text"]}
            for arm, by_seed in rows.items() for s in sorted(by_seed) for x in by_seed[s] if not x["words"]],
        "largest_leaf_check": leaf_check, "summary": summary, "full_vs_null": versus_null, "rows": rows})
    print(f"largest difference between recorded and repeated leaf maxima: {leaf_check:.4f}")
    for arm, m in means.items():
        print(f"{arm}: two views {_mean_sd(m['delta_comp_v2_stored'])} -> {_mean_sd(m['delta_comp_v2'])}; "
              f"held-out views {_mean_sd(m['delta_comp_v5_stored'])} -> {_mean_sd(m['delta_comp_v5'])}")
    full = versus_null["delta_comp_v2"]
    print(f"full above null on {full['a_wins']} of {full['n']} seeds, {full['a_mean']:.3f} against {full['b_mean']:.3f}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Recompute results of Paper 2 from the stored runs.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Folder that holds the stored run folders.")
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("retention", help="burst retention")
    sub.add_parser("earlier-edits", help="loss on the concepts edited before")
    comp = sub.add_parser("composition", help="gain from composition of the recorded best texts (loads the teacher)")
    comp.add_argument("--out-dir", type=Path, default=None, help="New output folder (default: phase3_delta_comp_printed_words below --root).")
    comp.add_argument("--config", type=Path, default=PKG_ROOT / "configs" / "phase3_sae_eot_ablation.yaml")
    comp.add_argument("--num-threads", type=int, default=6)
    comp.add_argument("--dry-run", action="store_true", help="Count texts and words, load no model and write nothing.")
    args = parser.parse_args(argv)
    if args.what == "retention":
        print_retention(args.root)
    elif args.what == "earlier-edits":
        print_earlier_edits(args.root)
    else:
        if not 1 <= args.num_threads <= MAX_THREADS:
            parser.error(f"--num-threads must lie between 1 and {MAX_THREADS}")
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[var] = str(args.num_threads)
        os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"
        out_dir = args.out_dir or args.root / "phase3_delta_comp_printed_words"
        run_composition(args.root, out_dir, args.config, args.num_threads, args.dry_run)


if __name__ == "__main__":
    main()
