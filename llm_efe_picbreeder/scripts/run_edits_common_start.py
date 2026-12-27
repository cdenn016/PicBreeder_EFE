"""Continual edits of phase 3b from a common start. No search is run.

In the stored audit the text library refines the target text itself, while the other three methods start from a neutral
sentence. This script runs the library both ways on the stored texts: ``stored_setting`` must return the stored values,
and ``common_start`` starts it where the others start (``continual_edit_cold_start``). The other methods do not read the
key, so their stored values stand beside both. The stored folder is only read.

From the common start the library still scores 7 new texts per edit and direct evolution 35. ``--settings
common_start_35_tries direct_restarted`` gives both 35 from the same sentence: the library in one round, and direct
evolution in five rounds of 7 that begin anew for every edit (``continual_edit_direct_restart``).
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

for _src in (Path(__file__).resolve().parents[2] / "src", Path(__file__).resolve().parents[1] / "src"):
    sys.path.insert(0, str(_src))  # this checkout, not the installed one
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import remeasure_paper2_audits as audits  # noqa: E402

p3b = audits.p3b
LIBRARY, DIRECT = "track2_concept_dag", "direct_objective_evolution"
SETTINGS: dict[str, tuple[str, dict[str, Any]]] = {
    "stored_setting": (LIBRARY, {"continual_edit_cold_start": False}),
    "common_start": (LIBRARY, {"continual_edit_cold_start": True}),
    # The entry's own sentence is one of the candidates, so 36 candidates are 35 new texts.
    "common_start_35_tries": (LIBRARY, {"continual_edit_cold_start": True, "continual_edit_track2_candidates": 36}),
    "direct_restarted": (DIRECT, {"continual_edit_direct_restart": True}),
}


def load_mutator(m: dict[str, Any], num_threads: int) -> Any:
    """The Gemma-3-270M mutator, built as in the runner of phase 3b."""
    cls = p3b.UnifiedBatchLLMMutator if bool(m.get("unified_batch", False)) else p3b.BaseLLMMutator
    ints = {k: int(m[k]) for k in ("max_new_tokens", "min_words", "max_words", "soft_min_words", "max_retries")}
    return cls.from_pretrained(p3b.LLMMutatorConfig(
        model_id=str(m["model_id"]), local_files_only=True, cpu_bf16=bool(m.get("cpu_bf16", True)), num_threads=num_threads,
        temperature=float(m["temperature"]), top_p=float(m["top_p"]), use_prefix_kv_cache=bool(m.get("use_prefix_kv_cache", True)),
        unified_sentence_stop=bool(m.get("unified_sentence_stop", False)), **ints))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stored-root", type=Path, default=audits.REPO_ROOT, help="Checkout whose outputs hold the stored runs.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Default: outputs/paper2/phase3b_edits_common_start under --stored-root.")
    parser.add_argument("--settings", nargs="+", choices=tuple(SETTINGS), default=["stored_setting", "common_start"])
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--num-threads", type=int, default=6)
    args = parser.parse_args(argv)
    if not 1 <= args.num_threads <= 8:
        parser.error("--num-threads must lie between 1 and 8")
    torch.set_num_threads(args.num_threads)

    config, name = audits.TABLES["phase3b"]
    cfg = audits.load_config(config)
    paper2 = args.stored_root / "llm_efe_picbreeder/outputs/paper2"
    out_dir = args.out_dir or paper2 / "phase3b_edits_common_start"
    seeds = args.seeds or [int(s) for s in cfg["experiment"]["seeds"]]
    runs = audits.stored_runs(paper2 / name, ("llm_mut_cascading_efe",), seeds)
    encoder, bank, whitening = audits.load_gemma3(
        cfg["teacher"], cfg["sae_scrubber"], bool(cfg["experiment"].get("cpu_bf16", True)), args.stored_root, args.num_threads)
    p5 = cfg["phase5_validation"]
    _, val, _ = p3b.load_reference_corpus(n_ref=int(p5.get("cross_family_ref_n", 1024)), n_val=256, seed=42)
    mutator = load_mutator(cfg["mutator"], args.num_threads)
    out_dir.mkdir(parents=True, exist_ok=True)
    for label in args.settings:
        method, keys = SETTINGS[label]
        t0 = time.perf_counter()
        res = p3b.run_continual_edit_audit(
            encoder, bank, whitening, mutator, runs, val, seeds, {**p5, **keys},
            tau=float(cfg["teacher"]["tau"]), methods=(method,))
        p3b.atomic_write_json(out_dir / f"continual_edit_{label}.json", {
            "source_runs": name, "config": config, "seeds": seeds, "settings": keys, "code": p3b.code_version(),
            "wall_time_s": time.perf_counter() - t0, "continual_edit": res})
        gain = res["summary_5seed"][method]["mean_delta_target"]["mean"]
        print(f"{label}: target gain {gain:.4f}, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
