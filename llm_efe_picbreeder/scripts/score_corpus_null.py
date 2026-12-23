r"""Arm C of protocol 6 (docs/hypotheses_2026-12-21_protocols.md): WikiText-2 sentences filed without a search.

Ten disjoint draws of 1,200 sentences are filed by the engine of arm A itself: its hooks hand out the next 24 sentences
of the draw as the next generation and ignore the parents, so that filter, archive rule, batches of 24 and five-view
audit are those of arm A. Nothing is written, copied or selected.

The sentences come from passages of the training split that took no part in the curation or calibration of the concept
bank (the 1,024 reference and 512 validation passages of the stored Phase 0 run are left out), are complete, distinct and
12 to 34 words long, and follow the word counts of the texts written in arm A, so that arm A has to be finished first.
They keep the clean-up under which the bank was curated, i.e., the marks @-@, @,@ and @.@ are resolved and
spaces before punctuation stay.

One JSON file per draw under ``<out-dir>/runs``, in the format of the runs of arm A, with every sentence and whether it
passes the filter. ``--resume`` reuses draws whose fingerprint matches. ``--dry-run`` loads no model.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Sequence


def _early_threads(argv: list[str], default: str = "6") -> str:
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith("--num-threads="):
            return tok.split("=", 1)[1]
    return default


if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = _early_threads(sys.argv)
    os.environ["HF_HUB_OFFLINE"] = os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch  # noqa: E402

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parent
for _p in (PKG_ROOT / "scripts", PKG_ROOT / "src", REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_selection_null as ana  # noqa: E402
import run_phase3b_deepity_cure as p3b  # noqa: E402
from llm_efe_picbreeder.engine.cascading_exaptation import (  # noqa: E402
    Track2BatchEval,
    Track2CascadingConfig,
    Track2CascadingRunner,
    Track2SubstrateHooks,
)
from llm_efe_picbreeder.observer.rff_blr_batch import WhitenedBatchRffBlrObserver  # noqa: E402
from llm_efe_picbreeder.substrates.track2_llm_mutator import PropositionGenome, count_proposition_words  # noqa: E402
from llm_efe_picbreeder.teacher.discrete_eot import compute_r_nat  # noqa: E402

DRAW_SEED = "phase3b_selection_null|corpus"
MAX_THREADS = 8


# ---------------------------------------------------------------------------
# Sentences
# ---------------------------------------------------------------------------


def clean_passage(text: str) -> str:
    """The clean-up of ``run_phase0_sanity._load_reference_corpus``, under which the bank was curated."""
    text = text.strip().replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(passage: str) -> list[str]:
    """Sentences of a tokenized passage, where a final mark stands alone between spaces and abbreviations keep theirs."""
    return re.split(r"(?<= [.!?]) ", passage)


def sentence_pool(rows: Iterable[str], curated: set[str]) -> dict[int, list[str]]:
    """Distinct complete sentences of 12 to 34 words by word count, without the ``curated`` passages and their sentences."""
    seen = {s.lower() for p in curated for s in split_sentences(p)}
    pool: dict[int, list[str]] = {n: [] for n in range(ana.WORD_RANGE[0], ana.WORD_RANGE[1] + 1)}
    for row in rows:
        passage = clean_passage(row)
        if not passage or passage.startswith("=") or passage in curated:
            continue
        for s in split_sentences(passage):
            complete = s[:1].isupper() and s[-2:] in (" .", " !", " ?") and s.count('"') % 2 == 0
            n = count_proposition_words(s)
            if complete and n in pool and s.lower() not in seen:
                seen.add(s.lower())
                pool[n].append(s)
    return pool


def draw_sentences(pool: dict[int, list[str]], quota: dict[int, int], draws: int) -> list[list[str]]:
    """``draws`` disjoint random draws with ``quota[n]`` sentences of ``n`` words each, in random order."""
    rng = random.Random(DRAW_SEED)
    out: list[list[str]] = [[] for _ in range(draws)]
    for n, q in sorted(quota.items()):
        if len(pool.get(n, ())) < draws * q:
            raise SystemExit(f"{len(pool.get(n, ()))} sentences of {n} words, {draws * q} needed")
        chosen = rng.sample(pool[n], draws * q)
        for k in range(draws):
            out[k] += chosen[k * q : (k + 1) * q]
    for sentences in out:
        rng.shuffle(sentences)
    return out


def load_pool(cfg: dict[str, Any]) -> tuple[dict[int, list[str]], int]:
    """The sentence pool from the local dataset cache, and the number of passages left out."""
    from datasets import load_dataset

    summary = (REPO_ROOT / cfg["teacher"]["whitening_and_concepts_pt"]).parent / "summary.json"
    if not summary.exists():
        raise SystemExit(f"{summary.parent.name}/{summary.name} is missing; it names the passages on which the bank was curated")
    phase0 = json.loads(summary.read_text(encoding="utf-8"))
    reference, validation, source = p3b.load_reference_corpus(int(phase0["n_ref"]), int(phase0["n_val"]), int(phase0["seed"]))
    if source != phase0["corpus_source"]:
        raise SystemExit(f"the bank was curated on {phase0['corpus_source']}, but the local cache gives {source}")
    curated = {*reference, *validation}
    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", download_mode="reuse_dataset_if_exists")["text"]
    return sentence_pool(rows, curated), len(curated)


# ---------------------------------------------------------------------------
# Filing and audit
# ---------------------------------------------------------------------------


def corpus_hooks(sentences: Sequence[str]) -> Track2SubstrateHooks:
    """Hooks that hand out the sentences in order and ignore parents, scores and elites."""

    def take(start: int, size: int, generation: int) -> list[PropositionGenome]:
        return [PropositionGenome(genome_id=start + i + 1, text=s, generation=generation, operator="corpus")
                for i, s in enumerate(sentences[start : start + size])]

    def reproduce(parents: Sequence[Any], scores: Sequence[float], size: int, rng: random.Random, *, generation: int, **_: Any) -> list[PropositionGenome]:
        return take(generation * size, size, generation)

    def no_burst(*_: Any, **__: Any) -> list[Any]:
        raise RuntimeError("arm C has no bursts")

    return Track2SubstrateHooks(init_population=lambda size, rng: take(0, size, 0), reproduce=reproduce,
                                realize_batch=lambda genomes: [g.text for g in genomes], mutate_burst=no_burst)


def score_draw(cfg: dict[str, Any], sentences: Sequence[str], seed: int, cache: Any, auditor: Any, whitening: Any) -> dict[str, Any]:
    """File one draw with the engine, audit its archive, and record the filter for every sentence."""
    evo, nat = cfg["evolution"], p3b.build_nat_config(cfg["naturalness_tight"])
    pop = int(evo["outer_pop"])
    gens = len(sentences) // pop
    passed: list[bool] = []
    nlls: list[float] = []

    def evaluate(texts: Sequence[str], *, eot_views: int = 2, target_concept_idx: int | None = None) -> Track2BatchEval:
        batch = cache.evaluate_batch(texts, nat_cfg=nat, eot_views=eot_views)
        nll = batch.tail_nll_fn(range(len(texts))).detach().cpu().float()  # the gate alone would score a part of the batch
        r_nat = batch.r_nat_pre_nll.cpu() + compute_r_nat(nll=nll, config=nat).cpu()
        passed.extend(bool(x) for x in r_nat >= float(evo["min_r_nat"]))
        nlls.extend(nll.tolist())
        return batch

    names = {f.name for f in dataclasses.fields(Track2CascadingConfig)}
    # A key that the config lacks means the behavior of the stored runs, as in the scripts of the other arms.
    settings = {"rescore_frontier_from_mean": True, "register_burst_feedback": False, **{k: v for k, v in evo.items() if k in names}}
    run_cfg = Track2CascadingConfig(mode="flat_branching", seed=int(seed), outer_gens=gens, **settings)
    observer = WhitenedBatchRffBlrObserver(
        whitening=whitening, num_features=int(evo["rff_dim"]), sigma0_sq=float(evo["sigma0_sq"]), alpha_jit=float(evo["alpha_jit"]),
        cholesky_refresh_interval=int(evo["cholesky_refresh_interval"]), seed=int(seed), device="cpu")
    result = Track2CascadingRunner(run_cfg, corpus_hooks(sentences), evaluate, observer).run()
    record = auditor.audit_run(arm=ana.RUN_NAMES["C"], seed=int(seed), run_res=result, late_pop_texts=list(sentences[-5 * pop :]),
                               top_k_elites=int(cfg["audit"]["blind_audit_top_k"]))
    return {**record, "sentences": list(sentences), "passed_filter": passed, "mean_nll": sum(nlls) / len(nlls)}


def load_models(cfg: dict[str, Any], num_threads: int) -> tuple[Any, Any, Any]:
    """Teacher cache, auditor and whitening, built as in ``run_phase3b_deepity_cure.main``."""
    t, scrub = cfg["teacher"], cfg["sae_scrubber"]
    bf16 = bool(cfg["experiment"]["cpu_bf16"])
    whitening, raw_bank, _ = p3b.load_phase0_bank_readonly((REPO_ROOT / t["whitening_and_concepts_pt"]).resolve())
    sae = p3b.load_gemma_scope2_sae(repo_id=t["sae_repo_id"], layer=int(t["hook_layer"]), width=t["width"], l0=t["l0"], site=t["hook_site"],
                                    dtype=torch.bfloat16 if bf16 else torch.float32, local_files_only=True)
    encoder = p3b.LLMTeacherSAEEncoder.from_pretrained(t["model_id"], sae=sae, hook_layer=int(t["hook_layer"]), hook_site=t["hook_site"],
                                                       cpu_bf16=bf16, local_files_only=True, num_threads=num_threads)
    bank, _ = p3b.scrub_concept_bank(raw_bank, config=p3b.SAEScrubConfig(**scrub), encoder=encoder)
    tight, loose = (p3b.build_nat_config(cfg[f"naturalness_{k}"]) for k in ("tight", "loose"))
    scoring = {"tau": float(t["tau"]), "top_q": float(t["top_q"]), "max_length": int(t["max_length"])}
    cache = p3b.SharedBankTeacherCache(p3b.MultiWrapperDiscreteEoT(encoder, p3b.DEFAULT_EOT_WRAPPERS_V2, naturalness_config=tight), bank, whitening, **scoring)
    auditor = p3b.UniformPhase3BAuditor(
        encoder, bank, whitening, nat_tight=tight, nat_loose=loose, **scoring, char_rate=float(cfg["audit"]["smoothllm_char_rate"]),
        token_drop_count=int(cfg["audit"]["smoothllm_token_drop_count"]), **p3b.audit_diagnostics_kwargs(cfg["audit"]))
    return cache, auditor, whitening


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def folder_problem(out_dir: Path) -> str | None:
    """Reason not to write into ``out_dir``, or ``None``."""
    foreign = [p.name for p in out_dir.rglob("*") if p.is_file() and not p.name.startswith(ana.RUN_NAMES["C"])] if out_dir.exists() else []
    return f"{out_dir.name} holds results of something else, for example {foreign[0]}" if foreign else None


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Arm C of protocol 6: ten draws of WikiText-2 sentences, filed and audited without a search.")
    parser.add_argument("--root", type=Path, default=ana.DEFAULT_ROOT, help="Folder with the finished arm A; the draws go to its subfolder C.")
    parser.add_argument("--num-threads", type=int, default=6)
    parser.add_argument("--resume", action="store_true", help="Reuse draws whose fingerprint matches and score the rest.")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs, folder and supply of sentences, print the plan and stop.")
    args = parser.parse_args(argv)
    if not 1 <= args.num_threads <= MAX_THREADS:
        parser.error(f"--num-threads must lie between 1 and {MAX_THREADS}")
    torch.set_num_threads(args.num_threads)

    cfg, out_dir = ana.load_config("A"), args.root / "C"
    problems = ana.departures("A") + [p for p in [folder_problem(out_dir)] if p]
    arm_a, missing = ana.read_runs(args.root, "A")
    quota = {} if missing else ana.word_quota(ana.written_words(arm_a), ana.EVALUATIONS)
    paths = {s: ana.run_path(args.root, "C", s) for s in ana.SEEDS}
    done = [s for s, p in paths.items() if p.exists() and json.loads(p.read_text(encoding="utf-8")).get("fingerprint") == ana.corpus_fingerprint(cfg, s, quota)]
    if any(p.exists() for p in paths.values()) and not args.resume:
        problems.append("draws exist; pass --resume to continue")
    pool, left_out = load_pool(cfg)
    if args.dry_run:
        size = {n: len(v) for n, v in pool.items()}
        print("Dry run of arm C of protocol 6: no model is loaded and nothing is written.")
        print(f"  sentences       {sum(size.values())} distinct, of 12 to 34 words, without the {left_out} passages of the concept bank")
        print("  by word count   " + ", ".join(f"{n}: {k}" for n, k in size.items()))
        if missing:
            print(f"  word counts     wait for arm A, {len(ana.SEEDS) - len(missing)} of {len(ana.SEEDS)} runs finished")
        else:
            draw_sentences(pool, quota, len(ana.SEEDS))
            short = Counter(n < ana.WORD_RANGE[0] for n in ana.written_words(arm_a))
            print(f"  word counts     per draw {quota}; {short[True]} of {sum(short.values())} texts of arm A have fewer than 12 words and are left out")
        print(f"  output          {out_dir.name}/runs, {len(done)} of {len(paths)} draws reusable; threads {args.num_threads}; "
              f"about {len(ana.SEEDS) * ana.MINUTES['C'] / 60:.1f} h")
        print("  checks          " + ("all passed" if not problems else "FAILED: " + "; ".join(problems)))
    elif missing:
        problems.append(f"arm A is not finished: {', '.join(missing)}")
    if problems:
        raise SystemExit("; ".join(problems))
    if args.dry_run:
        return

    version = p3b.code_version()
    draws = draw_sentences(pool, quota, len(ana.SEEDS))
    todo = [(k, s) for k, s in enumerate(ana.SEEDS) if s not in done]
    print(f"{len(done)} draws reused, {len(todo)} to score", flush=True)
    models = load_models(cfg, args.num_threads) if todo else ()
    for k, seed in todo:
        record = score_draw(cfg, draws[k], seed, *models)
        record |= {"fingerprint": ana.corpus_fingerprint(cfg, seed, quota), "word_quota": quota, "code_version": version, "num_threads": args.num_threads}
        p3b.atomic_write_json(paths[seed], record)
        print(f"draw {k + 1} of {len(ana.SEEDS)} (seed {seed}) written, {record['total_wall_time_s']:.0f} s without the audit", flush=True)


if __name__ == "__main__":
    main()
