"""Recompute, from stored results, statistics of the merged draft and of Paper 2 that no other script prints.

Nothing is trained and no model is loaded. Each function names the passage that uses its numbers. The numbers of
``recompute_text_numbers_2026_12_22.py`` are not repeated, and the lead of an arm over the constant answer is not computed,
because it needs the tokenizers. Paired tests use seeds or data divisions as the unit unless a line says otherwise:
exact two-sided sign flips and 95% t intervals.

    python scripts/recompute_text_numbers_2026_12_24.py [--root FOLDER] [--only stopped_stream ...]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "llm_efe_picbreeder" / "src")]

from efe_picbreeder.stats import paired_t_interval, sign_flip_pvalues  # noqa: E402

ROOT = REPO_ROOT
SEEDS = (42, 137, 256, 512, 1024)
MODELS = {"Gemma-3-1B": "gemma3_1b", "Gemma-2-2B": "gemma2_2b"}
LAYER = {"gemma3_1b": 17, "gemma2_2b": 20}  # of the unconfined edit, part of its name


@lru_cache(maxsize=None)
def load(path: str) -> Any:
    """A JSON file below ``llm_efe_picbreeder/outputs``."""
    return json.loads((ROOT / "llm_efe_picbreeder" / "outputs" / path).read_text(encoding="utf-8"))


def difference(d: Sequence[float], digits: int = 2) -> str:
    """Mean with its interval, the units above zero and the sign-flip p."""
    lo, hi = paired_t_interval(d)
    return f"{st.mean(d):+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}], {sum(v > 0 for v in d)}/{len(d)}, p = {sign_flip_pvalues(d)[0]:.3f}"


def factor(logs: Sequence[float], null: float = 1.0) -> str:
    """Geometric mean of a ratio with its interval; the p-value tests the ratio ``null``."""
    lo, hi = paired_t_interval(logs)
    p = sign_flip_pvalues([v - math.log(null) for v in logs])[0]
    return f"{math.exp(st.mean(logs)):.2f} [{math.exp(lo):.2f}, {math.exp(hi):.2f}], p = {p:.4f} against {null:g}"


# --- the stopped stream ----------------------------------------------------------------------------------------------

DIVISIONS = (256, 512, 1024, 2027, 3141, 4243, 5501, 6067)
SPAN, FREE, LORA = "span64", "free_r4", "routed_lora_r4"


def stopped_stream() -> None:
    """Merged draft, abstract and section on the stopped stream: per model, in top-1 accuracy, without T1 and T3."""
    folder = "paper4/p4_stopped_stream"

    def final(model: str, seed: int, arm: str, kind: str) -> dict[str, Any]:
        return load(f"{folder}/{model}/units/seed_{seed}/stream_{kind}_{arm}.json")["final"]

    def logs(a: tuple[str, str], b: tuple[str, str], models: Sequence[str]) -> list[float]:
        """Log ratio of the change on the base skills by division, averaged over the models."""
        return [st.mean(math.log(final(m, s, *a)["kl_t0"] / final(m, s, *b)["kl_t0"]) for m in models) for s in DIVISIONS]

    def gain(a: tuple[str, str], b: tuple[str, str], field: str, tasks: Sequence[int] = range(6)) -> list[float]:
        return [st.mean(final(m, s, *a)[field][t] - final(m, s, *b)[field][t] for m in MODELS.values() for t in tasks) for s in DIVISIONS]

    print("Merged draft, stopped stream (eight divisions of the data, two models); every line gives the first arm over, or minus, the second")
    pairs = (("fixed over stopped unconfined edit", (FREE, "fixed"), (FREE, "stopped"), 2.0), ("fixed over stopped LoRA", (LORA, "fixed"), (LORA, "stopped"), 2.0),
             ("fixed over stopped span", (SPAN, "fixed"), (SPAN, "stopped"), 1.0), ("stopped unconfined over stopped span", (FREE, "stopped"), (SPAN, "stopped"), 1.0),
             ("stopped LoRA over stopped span", (LORA, "stopped"), (SPAN, "stopped"), 1.0), ("stopped unconfined over fixed span", (FREE, "stopped"), (SPAN, "fixed"), 1.0))
    for name, a, b, null in pairs:
        print(f"  {name}: change on the base skills {factor(logs(a, b, list(MODELS.values())), null)}; "
              + ", ".join(f"{label} {factor(logs(a, b, [m]), null)}" for label, m in MODELS.items()))
        print(f"    lift {difference(gain(a, b, 'lift'), 3)}; without T1 and T3 {difference(gain(a, b, 'lift', (1, 3, 4, 5)), 3)}; "
              f"top-1 in points {difference([100 * v for v in gain(a, b, 'top1')])}")
    for arm in (SPAN, FREE, LORA):
        steps = [load(f"{folder}/{m}/units/seed_{s}/t{t:02d}_{arm}.json")["steps"] for m in MODELS.values() for s in DIVISIONS for t in range(1, 7)]
        print(f"  {arm}: best step in the median {st.median(x['stopped'] for x in steps):g}, best at the last step in {sum(x['stopped'] == x['fixed'] for x in steps)} of {len(steps)} runs")
    sd = st.stdev(logs((FREE, "stopped"), (SPAN, "stopped"), list(MODELS.values())))
    draws = np.random.default_rng(0).normal(math.log(0.6), sd, size=(2000, len(DIVISIONS)))
    print(f"  power for a true factor of 0.6 at the observed SD of {sd:.2f}: {np.mean([sign_flip_pvalues(d)[0] <= 0.05 for d in draws]):.2f}")


# --- Suites C1 to C3 -------------------------------------------------------------------------------------------------

def suite_c(suite: str, model: str) -> list[dict[str, Any]]:
    return [load(f"paper4/p4_{model}/runs/{suite}_seed_{s}.json") for s in SEEDS]


def matrices(arm: dict[str, Any]) -> tuple[Any, Any]:
    """Top-1 accuracy and output change by step and task, in the two layouts of the stored runs."""
    if "matrices" in arm:
        return arm["matrices"]["top1"], arm["matrices"]["forgetting_kl"]
    return arm["acc_matrix"], arm["kl_matrix"]


def suite_c1_against_the_tuned_olora() -> None:
    """Merged draft, Suite C1: recruited spans against the O-LoRA that Suite B2 trained on the same tasks."""
    print("Merged draft, Suite C1 against the O-LoRA of Suite B2")

    def ends(arm: dict[str, Any]) -> tuple[float, float, float, float]:
        """Final accuracy over T1 to T6 in points, and the output change over T0 to T5, T1 to T5 and T0."""
        top1, kl = matrices(arm)
        return 100 * st.mean(top1[6][1:7]), st.mean(kl[6][0:6]), st.mean(kl[6][1:6]), kl[6][0]

    for label, model in MODELS.items():
        runs = suite_c("c1", model)
        tuned = [load(f"paper3/p3_suite_b_{model}/runs/seed_{s}.json")["suite_b2"]["arms"] for s in SEEDS]
        olora = [ends(a["continual_olora_qv"]) for a in tuned]
        base = 100 * st.mean(runs[0]["base_ungrafted"]["per_task_top1"])
        base_b2 = 100 * st.mean(matrices(tuned[0]["no_adapter"])[0][6][1:7])
        for name in ("dyn_sae_m256", "dyn_sae_m64"):
            own = [ends(r["arms"][name]) for r in runs]
            d = [a[0] - b[0] for a, b in zip(own, olora)]
            ratios = [st.mean(b[k] for b in olora) / st.mean(a[k] for a in own) for k in (1, 2, 3)]
            print(f"  {label}, {name}: final accuracy {difference(d)}; from each suite's unedited model {difference([v - (base - base_b2) for v in d])}; "
                  f"change of O-LoRA over that of the span {ratios[0]:.1f}, on T1 to T5 {ratios[1]:.1f}, on T0 {ratios[2]:.1f}")


def suite_c2_by_answer_format() -> None:
    """Merged draft, Suite C2: the three tasks whose answers have a fixed format (T1, T9, T11) and the nine others."""
    fixed, others = (0, 8, 10), [i for i in range(12) if i not in (0, 8, 10)]
    print("Merged draft, Suite C2 by the format of the answers")
    for label, model in MODELS.items():
        runs, graft = suite_c("c2", model), "dyn_sae_m256_hybrid"
        base = [100 * v for v in runs[0]["base_ungrafted"]["per_task_top1"]]
        rows = {a: [[100 * v for v in r["arms"][a]["t12_acc_row"]] for r in runs] for a in runs[0]["arms"] if "t12_acc_row" in runs[0]["arms"][a]}
        gain = [st.mean(row[t] for row in rows[graft]) - base[t] for t in range(12)]
        print(f"  {label}: the graft gains {sum(gain) / 12:+.1f} points, {sum(gain[t] for t in fixed) / 12:+.1f} of them on the three tasks; on the nine others it ends at "
              f"{st.mean(row[t] for row in rows[graft] for t in others):.1f} against {st.mean(base[t] for t in others):.1f} for the unedited model")
        for arm, seeds in rows.items():
            by_task = [st.mean(row[t] for row in seeds) - base[t] for t in others]
            by_seed = [st.mean(row[t] - base[t] for t in others) for row in seeds]
            lo, hi = paired_t_interval(by_seed)
            print(f"    {arm} over the nine tasks: {st.mean(by_task):+.1f} [{lo:+.1f}, {hi:+.1f}] over seeds, p over tasks {sign_flip_pvalues(by_task)[0]:.2f}")
        for arm in (graft, "kv_free_r4_hybrid"):
            change = [r["arms"][arm]["t12_kl_row"][:11] for r in runs]
            print(f"    share of T5 and T7 in the output change of {arm} by seed: {', '.join(f'{100 * (k[4] + k[6]) / sum(k):.0f}%' for k in change)}")


def suite_c3_without_t3() -> None:
    """Merged draft, Suite C3: leads of the block mask in final accuracy over T1 to T6, and without T3."""
    print("Merged draft, Suite C3, final accuracy of the block mask over the other two")
    for label, model in MODELS.items():
        runs = suite_c("c3", model)
        for optimizer in ("adam", "momsgd"):
            for other in ("randsparse", "dense"):
                a, b = ([100 * np.array(matrices(r["arms"][f"shared_{x}_{optimizer}"])[0][6][1:7]) for r in runs] for x in ("ufr", other))
                d = [x - y for x, y in zip(a, b)]  # (6,) each
                print(f"  {label}, {optimizer}, over {other}: {difference([float(v.mean()) for v in d])}; without T3 {difference([float(np.delete(v, 2).mean()) for v in d])}")


def agreement_of_the_models() -> None:
    """Merged draft, limits: rank correlation of the two models over the arms that both suites C ran, without decay arms."""
    def ranks(values: Sequence[float]) -> list[float]:
        return [sum(v < x for v in values) + (sum(v == x for v in values) + 1) / 2 for x in values]

    def spearman(a: Sequence[float], b: Sequence[float]) -> float:
        x, y = ([r - st.mean(q) for r in q] for q in (ranks(a), ranks(b)))
        return sum(i * j for i, j in zip(x, y)) / math.sqrt(sum(i * i for i in x) * sum(j * j for j in y))

    fields = {"c1": ("final_avg_top1_t1_t6", "final_forget_kl_t0_t5"), "c2": ("final_avg_top1_t1_t12", "final_forget_kl_t1_t11"),
              "c3": ("final_avg_top1_t1_t6", "final_forget_kl_t0_t5")}
    same_values = ("pure_sae_soft_key", "pure_lda_key", "grace_tight_key", "grace_loose_key", "grace_codebook_loose")  # other routers of a stored edit
    table: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
    for suite, (accuracy, change) in fields.items():
        for model in MODELS.values():
            for arm in suite_c(suite, model)[0]["arms"]:
                rows = [r["arms"][arm]["summary"] for r in suite_c(suite, model)]
                values = tuple(st.mean(x.get(k, x.get("router_swap_kl_vs_hybrid_diag", math.nan)) for x in rows) for k in (accuracy, change))
                table.setdefault((suite, re.sub(r"_l(17|20)$", "", arm)), {})[model] = values
    both = {k: v for k, v in table.items() if len(v) == 2 and "decay" not in k[1]}
    print("Merged draft, rank correlation of the two models over arms (accuracy, output change)")
    for label, arms in (("all arms", list(both)), ("without other routers of the same edit", [k for k in both if k[1] not in same_values])):
        a, b = ([both[k][m] for k in arms] for m in MODELS.values())
        print(f"  {label}: {len(arms)} pairs, {spearman([x[0] for x in a], [x[0] for x in b]):.2f} and {spearman([x[1] for x in a], [x[1] for x in b]):.2f}")


# --- generations, Suite A and static steering ------------------------------------------------------------------------

def repetition_in_generations(limit: float = 0.30) -> None:
    """Merged draft, tables of generated text: share of the completions whose rate of repeated trigrams exceeds the limit."""
    from llm_efe_picbreeder.teacher.discrete_eot import compute_ngram_repetition

    print(f"Merged draft, share of completions with a repetition above {limit:.2f} (mean repetition)")
    for label, model in MODELS.items():
        b2 = [load(f"paper3/p3_suite_b_{model}/runs/seed_{s}.json") for s in SEEDS]
        suites = {"Suite B2": [r.get("generations") or r["suite_b2"]["generation_samples"] for r in b2],
                  "Suite C1": [r["generation_samples"] for r in suite_c("c1", model)], "Suite C2": [r["generation_samples"] for r in suite_c("c2", model)]}
        for suite, runs in suites.items():
            samples = [r.get("samples", r) for r in runs]
            cells = []
            for arm in samples[0]:
                if isinstance(samples[0][arm], dict) and "on_completions" in samples[0][arm]:
                    rates = [compute_ngram_repetition(text, ns=(3,)) for s in samples for text in s[arm]["on_completions"]]
                    cells.append(f"{arm} {100 * st.mean(float(x > limit) for x in rates):.1f}% ({st.mean(rates):.3f})")
            print(f"  {label}, {suite}: " + ", ".join(cells))


def suite_a_without_the_plateau(plateau: float = 6.3e-4) -> None:
    """Merged draft, Suite A: collateral of static steering over that of the graft at the graft's lift, as registered and
    with the rounding plateau of Gemma-3-1B subtracted from both."""
    print("Merged draft, Suite A on Gemma-3-1B, collateral at equal lift by seed")
    runs = [load(f"paper3/p3_suite_a_gemma3_1b/runs/seed_{s}.json") for s in SEEDS]
    for static in ("static_caa", "static_sae_clamp"):
        plain, corrected = [], []
        for run in runs:
            graft = (run.get("arms") or run["methods"])["ufr_efe_graft"]
            sweep = sorted(run["static_strength_sweep"][static], key=lambda x: x["value"])
            for a, b in zip(sweep, sweep[1:]):  # the first pair of strengths whose lifts enclose that of the graft
                if min(a["lift"], b["lift"]) <= graft["a_test_lift"] <= max(a["lift"], b["lift"]):
                    kl = a["collateral_kl"] + (graft["a_test_lift"] - a["lift"]) / (b["lift"] - a["lift"]) * (b["collateral_kl"] - a["collateral_kl"])
                    plain.append(kl / graft["a_off_wiki_kl"])
                    corrected.append((kl - plateau) / (graft["a_off_wiki_kl"] - plateau))
                    break
        print(f"  {static}: {min(plain):.1f} to {max(plain):.1f}; without the plateau {min(corrected):.1f} to {max(corrected):.1f} ({len(plain)} seeds)")


def static_vector_of_one_task() -> None:
    """Merged draft, table of the side effects in Suite B2: the vector of the latest task on Gemma-2-2B.

    After step t the stored value is the mean over the 8 + t vectors in use, so that the vector which step t adds has
    (8 + t) times that mean minus (7 + t) times the previous one.
    """
    steps = load("paper3/p3_suite_b_gemma2_2b/runs/seed_42.json")["suite_b2"]["arms"]["static_caa"]["steps"]

    def added(field: str) -> list[float]:
        return [(8 + t) * steps[t][field] - (7 + t) * steps[t - 1][field] for t in range(1, 7)]
    print(f"Merged draft, static steering on Gemma-2-2B: WikiText-2 KL of the vector of T6 {added('wikitext_kl')[-1]:.5f}, largest perplexity ratio of the vector of "
          f"one task {max(added('wikitext_ppl_ratio')):.4f}; stored means over all vectors {steps[6]['wikitext_kl']:.5f} and {steps[6]['wikitext_ppl_ratio']:.4f}")


# --- Paper 2 ---------------------------------------------------------------------------------------------------------

def transfer_on_shared_concepts() -> None:
    """Paper 2, table of the transfer to other models: evolved texts against templates on the concepts that both hold."""
    models = load("paper2/phase3b_deepity_cure_l8/runs/phase5_audits.json")["cross_family"]["models"]
    print("Paper 2, transfer to other models on shared concepts, AUROC minus that of the templates")
    for name, model in models.items():
        templates = model["arms"]["madlibs_loose_ref"]["per_concept_summary"]
        for arm in ("llm_mut_cascading_efe", "llm_mut_flat_efe"):
            own = model["arms"][arm]["per_concept_summary"]
            d = [own[c]["auroc"] - templates[c]["auroc"] for c in sorted(set(own) & set(templates))]
            lo, hi = paired_t_interval(d)
            p = f", p = {sign_flip_pvalues(d)[0]:.3f}" if len(d) <= 20 else ""
            print(f"  {name}, {arm}: {len(d)} concepts, {st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]{p}")


def identity_nodes_of_routers(identity: int = 6) -> None:
    """Paper 2, Track 1: hidden nodes with one input and the identity function, which copy a map, in evolved and rewired
    routers, and the lead in the share of novel maps when they are not counted as units."""
    def counts(genome: dict[str, Any]) -> tuple[int, bool]:
        """Identity nodes with one input, and whether a hidden node lies on no path from an input to an output."""
        kind = {n["id"]: n["kind"] for n in genome["nodes"]}  # 0 input, 1 hidden, 2 output
        edges = [(c["in_id"], c["out_id"]) for c in genome["connections"] if c.get("enabled", True)]

        def reached(start: set[int], links: list[tuple[int, int]]) -> set[int]:
            seen, stack = set(start), list(start)
            while stack:
                node = stack.pop()
                for a, b in links:
                    if a == node and b not in seen:
                        seen.add(b)
                        stack.append(b)
            return seen
        live = reached({i for i, k in kind.items() if k == 0}, edges) & reached({i for i, k in kind.items() if k == 2}, [(b, a) for a, b in edges])
        copies = sum(n["kind"] == 1 and n["activation_id"] == identity and sum(b == n["id"] for _, b in edges) == 1 for n in genome["nodes"])
        return copies, any(k == 1 and i not in live for i, k in kind.items())

    def share(c: dict[str, Any], copies: int) -> float:
        return c["novel_maps"] / max(1, c["hidden_units"] - c["pass_through_units"] - copies)

    folder = ROOT / "llm_efe_picbreeder" / "outputs" / "paper2" / "phase1_track1_random_graphs" / "units" / "nulls"
    units = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    evolved, rewired, dead, by_seed = [], [], 0, {}
    for unit in units:
        for elite in unit["elites"]:
            own, broken = counts(elite["evolved"]["genome"])
            null = [(counts(r["genome"])[0], r["counts"]) for r in elite["rewired"]]
            evolved.append(own)
            rewired += [n for n, _ in null]
            dead += broken
            by_seed.setdefault(unit["seed"], []).append(share(elite["evolved"]["counts"], own) - st.mean(share(c, n) for n, c in null))
    d = [st.mean(v) for v in by_seed.values()]
    lo, hi = paired_t_interval(d)
    print(f"Paper 2, routers: identity nodes with one input {st.mean(evolved):.2f} per evolved network and {st.mean(rewired):.2f} per rewired one; {dead} of {len(evolved)} evolved "
          f"networks have a hidden node on no path; evolved minus rewired without these identity nodes {st.mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] over {len(d)} seeds")


FUNCTIONS: tuple[Callable[[], None], ...] = (
    stopped_stream, suite_c1_against_the_tuned_olora, suite_c2_by_answer_format, suite_c3_without_t3, agreement_of_the_models, repetition_in_generations,
    suite_a_without_the_plateau, static_vector_of_one_task, transfer_on_shared_concepts, identity_nodes_of_routers,
)


def main(argv: Sequence[str] | None = None) -> None:
    global ROOT
    names = {f.__name__: f for f in FUNCTIONS}
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=REPO_ROOT, help="Checkout that holds the stored results.")
    p.add_argument("--only", nargs="+", choices=list(names), default=list(names), help="Functions to run.")
    args = p.parse_args(argv)
    ROOT = args.root.resolve()
    for name in args.only:
        names[name]()


if __name__ == "__main__":
    main()
