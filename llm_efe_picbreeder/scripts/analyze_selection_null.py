r"""What selection adds to sampling the language-model mutator (protocol 6 of docs/hypotheses_2026-12-21_protocols.md).

Reads the runs of arms A (Flat with the full score), B (random parents) and C (corpus sentences, no search) and, if
present, of the locating arms D1 (random number in place of the novelty term) and D2 (uniform draw over niches).
Outcome of a run: valid niches under the tight filter after the five-view audit (``valid_niches_v5_tight42``).

With $\Delta = \bar A - \bar B$ over ten runs each, not paired by seed, and Welch intervals: refuted if the upper limit
of the 90% interval of $\Delta$ lies below 5; supported if the lower limit of the 95% interval lies above 0 and
$\Delta \ge 5$; otherwise undecided. Exact two-sided permutation test; A minus C joins it under Holm.

``--gate`` prints the checks on A and B and then only whether $\bar A$ exceeds $\bar B$ by at least four niches, which
decides whether D1 and D2 are run. ``--dry-run`` compares the configurations with the protocol and counts the runs.
Without an option the checks are printed first and then the outcome; ``analysis.json`` and a report are written to the
root folder. An incomplete set of runs, or runs of another configuration, stop the analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import yaml
from scipy import stats as sps

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from efe_picbreeder.provenance import config_hash  # noqa: E402
from efe_picbreeder.stats import holm_adjust, sample_sd, two_sample_comparison, welch_interval  # noqa: E402

DEFAULT_ROOT = PKG_ROOT / "outputs" / "paper2" / "phase3b_selection_null"
BASE_CONFIG = PKG_ROOT / "configs" / "phase3b_deepity_cure_l8.yaml"
REPORT_NAME = "SELECTION_NULL_REPORT.md"
SEEDS = (42, 137, 256, 512, 1024, 2048, 3141, 4096, 5555, 7777)
SEARCH_ARM = "llm_mut_flat_efe"
RUN_NAMES = {"A": SEARCH_ARM, "B": SEARCH_ARM, "C": "wikitext_corpus", "D1": SEARCH_ARM, "D2": SEARCH_ARM}
WHAT = {"A": "Flat with the full score", "B": "random parents", "C": "WikiText-2 sentences", "D1": "random number for novelty",
        "D2": "uniform draw over niches"}
OUTCOME = "valid_niches_v5_tight42"

# The protocol: limits of the checks, of the rule and of the corpus sentences.
STORED_RANGE = (65, 74)
MAX_CORRELATION = 0.05
REFUTE_BELOW = 5.0
GATE_LEAD = 4.0
EVALUATIONS = 1200
WORD_RANGE = (12, 34)
STORED_WIKITEXT_NLL = 3.37

# What each configuration may change in configs/phase3b_deepity_cure_l8.yaml.
CHANGES: dict[str, dict[str, Any]] = {
    "A": {},
    "B": {"evolution.lambda_epi": 0.0, "evolution.lambda_prag": 0.0, "evolution.branch_inject_count": 0, "evolution.strict_nll_parent_mask": False,
          "evolution.nll_gate_block_penalty": 0.0, "evolution.random_parent_scores": True},
    "D1": {"evolution.random_novelty": True},
    "D2": {"evolution.branch_inject_count": 0, "evolution.uniform_niche_parents": True},
}

# Minutes per run with its audit: Flat from the file times of the stored runs of 18 December (six threads, idle machine);
# a corpus draw from the template runs of the same folder, which write no text with a model, plus the likelihood of every sentence.
MINUTES = {"A": 7.2, "B": 7.2, "C": 1.8, "D1": 7.2, "D2": 7.2}


# ---------------------------------------------------------------------------
# Configurations and runs
# ---------------------------------------------------------------------------


def load_config(arm: str) -> dict[str, Any]:
    return yaml.safe_load((PKG_ROOT / "configs" / f"phase3b_selection_null_{arm}.yaml").read_text(encoding="utf-8"))


def _flat(node: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        return {k: v for key, child in node.items() for k, v in _flat(child, f"{prefix}{key}.").items()}
    return {prefix[:-1]: node}


def departures(arm: str) -> list[str]:
    """Settings of an arm that are not those of the stored Flat run with the changes of the protocol."""
    expected = _flat(yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))) | CHANGES[arm] | {
        "experiment.name": f"phase3b_selection_null_{arm}", "experiment.seeds": list(SEEDS),
        "experiment.output_dir": f"llm_efe_picbreeder/outputs/paper2/phase3b_selection_null/{arm}"}
    found = _flat(load_config(arm))
    return [f"{arm}: {k} is {found.get(k)}, expected {expected.get(k)}" for k in sorted(set(found) | set(expected)) if found.get(k) != expected.get(k)]


def engine_settings(arm: str) -> dict[str, Any]:
    """The settings that make an arm, as the runs of the arm must have recorded them from the engine."""
    evo = load_config(arm)["evolution"]
    flags = ("random_parent_scores", "uniform_niche_parents", "random_novelty", "strict_nll_parent_mask")
    return {**{k: bool(evo.get(k, False)) for k in flags}, "branch_inject_count": int(evo["branch_inject_count"]),
            **{k: float(evo[k]) for k in ("lambda_epi", "lambda_prag", "nll_gate_block_penalty")}}


def not_as_configured(arm: str, runs: Sequence[dict[str, Any]]) -> list[str]:
    return [f"{arm} seed {s}" for s, r in zip(SEEDS, runs) if r.get("engine") != engine_settings(arm)]


def run_fingerprint(cfg: dict[str, Any], seed: int) -> str:
    """The fingerprint that ``run_phase3b_deepity_cure.py`` stores in a run file."""
    payload = {"arm": SEARCH_ARM, "seed": int(seed), "outer_gens_casc": int(cfg["evolution"]["outer_gens_cascading"]), "cfg": cfg}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]


def corpus_fingerprint(cfg: dict[str, Any], seed: int, quota: dict[int, int]) -> str:
    """Fingerprint of one draw of arm C, which depends on the settings of arm A and on its word counts."""
    return config_hash({"seed": int(seed), "quota": quota, "words": WORD_RANGE, "cfg": {k: v for k, v in cfg.items() if k != "experiment"}})


def run_path(root: Path, arm: str, seed: int) -> Path:
    return root / arm / "runs" / f"{RUN_NAMES[arm]}_seed{seed}.json"


def word_quota(counts: Sequence[int], total: int) -> dict[int, int]:
    r"""Sentences by word count $w$ in one draw: $\mathrm{total} \cdot n_w / \sum_w n_w$, rounded by largest remainders.

    Counts outside 12 to 34 words are left out; the mutator also accepts nine to eleven words.
    """
    n = Counter(int(c) for c in counts if WORD_RANGE[0] <= c <= WORD_RANGE[1])
    size = sum(n.values())
    if not size:
        raise ValueError("no text of 12 to 34 words")
    quota = {w: total * n[w] // size for w in sorted(n)}
    for w in sorted(n, key=lambda w: (-(total * n[w] % size), w))[: total - sum(quota.values())]:
        quota[w] += 1
    return {w: q for w, q in quota.items() if q}


def written_words(runs: Sequence[dict[str, Any]]) -> list[int]:
    """Word counts of all new texts of the given runs."""
    return [c for r in runs for c in r["selection_record"]["new_text_words"]]


def read_runs(root: Path, arm: str, quota: dict[int, int] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """The runs of an arm in the order of the seeds, and the names of those that are missing or of another configuration."""
    cfg = load_config("A" if arm == "C" else arm)
    runs, missing = [], []
    for seed in SEEDS:
        path = run_path(root, arm, seed)
        run = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        same = run.get("fingerprint") == corpus_fingerprint(cfg, seed, quota or {}) if arm == "C" else run.get("config_fingerprint") == run_fingerprint(cfg, seed)
        if run and same:
            runs.append(run)
        else:
            missing.append(f"{arm}/runs/{path.stem}")
    return runs, missing


def _need(root: Path, arm: str, quota: dict[int, int] | None = None) -> list[dict[str, Any]]:
    runs, missing = read_runs(root, arm, quota)
    if missing:
        raise SystemExit(f"no analysis: {len(missing)} runs are missing or were made under another configuration: {', '.join(missing)}")
    return runs


# ---------------------------------------------------------------------------
# Checks and rule. Fixed before the runs.
# ---------------------------------------------------------------------------


def outcome(runs: Sequence[dict[str, Any]]) -> list[int]:
    return [int(r["metrics"][OUTCOME]) for r in runs]


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values))


def _rank_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman's coefficient as the Pearson coefficient of mid-ranks.

    ``scipy.stats.spearmanr`` multiplies matrices with the MKL of NumPy, whose OpenMP runtime aborts the process if that
    of torch is loaded as well, which it is in this script.
    """
    a, b = (sps.rankdata(v) for v in (x, y))
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / math.sqrt(float((a * a).sum()) * float((b * b).sum())))


def correlation(run: dict[str, Any], score: str = "utility") -> float:
    """Spearman correlation between the score and the number of children over all members of the 49 generations that have a successor."""
    record = run["selection_record"]
    return _rank_correlation([x for row in record[score] for x in row], [x for row in record["children"] for x in row])


def search_checks(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], c: Sequence[dict[str, Any]] = ()) -> list[dict[str, Any]]:
    """The checks of the protocol in its order, then what is held equal. Without arm C its parts are left out."""
    checks: list[dict[str, Any]] = []

    def add(ident: str, passed: bool, name: str, detail: str) -> None:
        checks.append({"id": ident, "passed": bool(passed), "name": name, "detail": detail})

    mean_a = _mean(outcome(a))
    add("1", STORED_RANGE[0] <= mean_a <= STORED_RANGE[1], f"mean of A between {STORED_RANGE[0]} and {STORED_RANGE[1]} niches", f"Mean {mean_a:.1f}; runs {outcome(a)}")
    rho = {k: [correlation(r, k) for r in b] for k in ("utility", "novelty")}
    add("2a", abs(_mean(rho["utility"])) <= MAX_CORRELATION, f"parenthood in B unrelated to the score, within {MAX_CORRELATION}",
        f"Mean rank correlation {_mean(rho['utility']):+.3f} with the utility (runs {min(rho['utility']):+.3f} to {max(rho['utility']):+.3f}), "
        f"{_mean(rho['novelty']):+.3f} with the novelty score; in A {_mean([correlation(r) for r in a]):+.3f} with the utility")
    new = {k: [r["selection_record"] for r in runs] for k, runs in (("A", a), ("B", b))}
    counts = {k: sorted({r["new_texts"] for r in v}) for k, v in new.items()}
    add("2b", len(counts["A"]) == 1 and counts["A"] == counts["B"], "equal numbers of new texts in A and B (fixed by the population and the elite copies)",
        "; ".join(f"{k}: {'/'.join(map(str, counts[k]))} per run, of which {_mean([r['fallback_copies'] for r in v]):.1f} repeat their parent "
                  f"because the mutator failed twice, {_mean([r['distinct_new_texts'] for r in v]):.1f} distinct" for k, v in new.items()))
    if c:
        share = [100 * _mean(r["passed_filter"]) for r in c]
        add("3", len(share) == len(SEEDS), "share of WikiText sentences that pass the filter reported",
            f"{_mean(share):.1f}% ({min(share):.1f} to {max(share):.1f} by draw); mean NLL {_mean([r['mean_nll'] for r in c]):.2f}, "
            f"stored value {STORED_WIKITEXT_NLL} over 16 validation passages, cap 4.2")
    every = [*a, *b, *c]
    unsaved = sum(len(r["archive_texts"]) != r["metrics"]["num_archive_elites_raw"] for r in every)
    add("4", not unsaved, "all archive texts saved", f"{sum(len(r['archive_texts']) for r in every)} texts in {len(every)} runs, {unsaved} runs incomplete")
    wrong = not_as_configured("A", a) + not_as_configured("B", b)
    add("engine", not wrong, "the engine ran A and B with the settings that define them", f"{len(wrong)} runs differ {', '.join(wrong)}".rstrip())
    evals = sorted({r["metrics"]["total_evals"] for r in every})
    add("budget", evals == [EVALUATIONS], f"{EVALUATIONS} evaluations in every run", f"Found {evals}")
    versions = Counter((r["code_version"]["git_commit"][:8], r["code_version"]["code_sha256"][:8]) for r in every)
    add("code", len({code for _, code in versions}) == 1, "one version of the code", ", ".join(f"commit {k[0]}, code {k[1]}: {n} runs" for k, n in versions.items()))
    if c:
        sentences = [s for r in c for s in r["sentences"]]
        add("corpus", len(set(sentences)) == len(sentences) == EVALUATIONS * len(SEEDS), "ten disjoint draws, word counts as in A",
            f"{len(set(sentences))} distinct sentences; each draw has the {len(c[0]['word_quota'])} word counts of A in the same proportions")
    return checks


def reaches(a: Sequence[int], b: Sequence[int], lead: float) -> bool:
    """Whether the mean of ``a`` exceeds that of ``b`` by at least ``lead``, on integer sums, so that no rounding enters."""
    return sum(a) - sum(b) >= lead * len(SEEDS)


def decide(*, ci90_high: float, ci95_low: float, mean_reached: bool) -> str:
    """The rule of the protocol. The refutation comes first."""
    if ci90_high < REFUTE_BELOW:
        return "refuted"
    return "supported" if ci95_low > 0.0 and mean_reached else "undecided"


def _check_lines(checks: Sequence[dict[str, Any]]) -> list[str]:
    return [f"- {'PASS' if c['passed'] else 'FAIL'} ({c['id']}) {c['name']}. {c['detail']}" for c in checks]


def _marks(checks: Sequence[dict[str, Any]], arms: Sequence[str]) -> str:
    failed = [c["id"] for c in checks if not c["passed"]]
    changed = [d for arm in arms for d in departures(arm)]
    return (f" [FAILED CHECKS: {', '.join(failed)}]" if failed else "") + (f" [NOT THE PROTOCOL: {'; '.join(changed)}]" if changed else "")


def leads(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> bool:
    """Whether the mean of A exceeds that of B by at least four niches."""
    return reaches(outcome(a), outcome(b), GATE_LEAD)


def gate(root: Path) -> bool:
    a, b = _need(root, "A"), _need(root, "B")
    checks = search_checks(a, b)
    print("\n".join(_check_lines(checks)))
    yes = leads(a, b)
    print(f"Mean of A exceeds mean of B by at least {GATE_LEAD:.0f} niches: "
          f"{'yes, run D1 and D2' if yes else 'no, D1 and D2 are not run'}{_marks(checks, ('A', 'B'))}")
    return yes


def _interval_text(d: dict[str, Any]) -> str:
    return f"{d['mean_diff']:+.1f} niches, 95% interval [{d['ci_low']:+.1f}, {d['ci_high']:+.1f}]"


def analyze(root: Path) -> dict[str, Any]:
    """Print checks and outcome, write ``analysis.json`` and the report."""
    a, b = _need(root, "A"), _need(root, "B")
    runs = {"A": a, "B": b, "C": _need(root, "C", word_quota(written_words(a), EVALUATIONS))}
    checks = search_checks(a, b, runs["C"])
    values = {arm: outcome(r) for arm, r in runs.items()}
    primary = two_sample_comparison(values["A"], values["B"])
    primary["ci90"] = list(welch_interval(values["A"], values["B"], confidence=0.90))
    primary["verdict"] = decide(ci90_high=primary["ci90"][1], ci95_low=primary["ci_low"],
                                mean_reached=reaches(values["A"], values["B"], REFUTE_BELOW))
    corpus = two_sample_comparison(values["A"], values["C"])
    holm = holm_adjust({"A minus B": primary["p_two_sided"], "A minus C": corpus["p_two_sided"]})

    lines = ["# What selection adds to sampling the mutator (protocol 6)", "", "## Checks", "", *_check_lines(checks), "", "## Outcome", ""]
    lines += [f"Primary outcome: {primary['verdict']}; A minus B {_interval_text(primary)}{_marks(checks, ('A', 'B'))}", "",
              f"- Rule: refuted if the upper limit of the 90% interval, {primary['ci90'][1]:+.1f}, lies below {REFUTE_BELOW:.0f}; supported if the lower limit "
              f"of the 95% interval lies above 0 and the mean is at least {REFUTE_BELOW:.0f}.",
              f"- Exact permutation test over {primary['num_splits']} splits: p = {primary['p_two_sided']:.2g}, Holm {holm['A minus B']:.2g}",
              f"- A minus C: {_interval_text(corpus)}, p = {corpus['p_two_sided']:.2g}, Holm {holm['A minus C']:.2g}"]

    due, located = leads(a, b), {}
    for arm in ("D1", "D2"):
        found, missing = read_runs(root, arm)
        if missing:
            continue
        runs[arm], values[arm] = found, outcome(found)
        for other in ("A", "B"):
            block = two_sample_comparison(values[arm], values[other])
            located[f"{arm} minus {other}"] = {k: v for k, v in block.items() if k not in ("p_two_sided", "num_splits")}
        differs = "" if {r["code_version"]["code_sha256"] for r in found} == {a[0]["code_version"]["code_sha256"]} else ", made with other code than A"
        differs += f", not run as configured: {', '.join(bad)}" if (bad := not_as_configured(arm, found)) else ""
        changed = _marks([], (arm,))
        lines.append(f"- {arm} ({WHAT[arm]}), described and not tested: minus A {_interval_text(located[f'{arm} minus A'])}; minus B "
                     f"{_interval_text(located[f'{arm} minus B'])}{differs}{changed}")
    if "D1" in runs or "D2" in runs:
        lines.append("- Neither locating arm is a clean null for the term it replaces: D1 keeps the real novelty score in the choice of texts "
                     "for the likelihood gate and in the rescoring of the novelty pool, and D2 keeps the two elite copies ranked by utility.")
    absent = [arm for arm in ("D1", "D2") if arm not in runs]
    if due and absent:
        lines.append(f"- A leads B by at least {GATE_LEAD:.0f} niches: {' and '.join(absent)} are due and have not been run (or not completely).")
    elif not due:
        lines.append(f"- A does not lead B by {GATE_LEAD:.0f} niches: the protocol does not run D1 and D2.")

    lines += ["", "| arm | niches by run | mean | SD | valid texts, % | distinct valid texts | mean NLL of the archive |", "|---|---|---|---|---|---|---|"]
    table = {arm: {"values": values[arm], "mean": _mean(values[arm]), "sd": sample_sd(values[arm]),
                   **{k: _mean([r["metrics"][k] for r in rs]) for k in ("archive_yield_v5_tight42_pct", "valid_text_clusters_v5_tight42", "mean_nll")}} for arm, rs in runs.items()}
    lines += [f"| {arm}, {WHAT[arm]} | {' '.join(map(str, t['values']))} | {t['mean']:.1f} | {t['sd']:.1f} | {t['archive_yield_v5_tight42_pct']:.1f} | "
              f"{t['valid_text_clusters_v5_tight42']:.1f} | {t['mean_nll']:.2f} |" for arm, t in table.items()]

    result = {"experiment": "phase3b_selection_null", "checks": checks, "departures": {arm: departures(arm) for arm in CHANGES}, "primary": primary,
              "A minus C": corpus, "holm_p": holm, "locating_arms_due": due, "locating_arms": located, "arms": table}
    for name, text in (("analysis.json", json.dumps(result, indent=2)), (REPORT_NAME, "\n".join(lines) + "\n")):
        tmp = root / (name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, root / name)
    print("\n".join(lines))
    print(f"\nwrote analysis.json and {REPORT_NAME} to {root.name}")
    return result


def print_plan(root: Path) -> None:
    print("Dry run of the analysis of protocol 6: nothing is computed or written.")
    problems = [d for arm in CHANGES for d in departures(arm)]
    bank = REPO_ROOT / load_config("A")["teacher"]["whitening_and_concepts_pt"]
    if not bank.exists():
        problems.append(f"concept bank {bank.name} is missing in {bank.parent.name}")
    for arm in WHAT:
        on_disk = sum(run_path(root, arm, s).exists() for s in SEEDS)
        when = " (only if A leads B by at least four niches)" if arm in ("D1", "D2") else ""
        print(f"  {arm:3s}{WHAT[arm]:28s}{on_disk} of {len(SEEDS)} runs on disk, about {len(SEEDS) * MINUTES[arm] / 60:.1f} h{when}")
    print(f"  seeds {list(SEEDS)}; permutation splits {math.comb(2 * len(SEEDS), len(SEEDS))}")
    print("  configurations and bank: " + ("as in the protocol" if not problems else "FAILED: " + "; ".join(problems)))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Analysis of protocol 6: full score, random parents and corpus sentences.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Folder that holds A, B, C and, if run, D1 and D2.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gate", action="store_true", help="Print the checks on A and B and whether D1 and D2 are to be run, nothing else.")
    mode.add_argument("--dry-run", action="store_true", help="Compare the configurations with the protocol, count the runs and stop.")
    args = parser.parse_args(argv)
    if args.dry_run:
        print_plan(args.root)
    elif args.gate:
        gate(args.root)
    else:
        analyze(args.root)


if __name__ == "__main__":
    main()
