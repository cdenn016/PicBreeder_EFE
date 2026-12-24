"""Recompute, from stored results, the numbers that were added to the three manuscripts on 2026-12-22 and after.

Nothing is trained and no model is loaded. Each function prints the values beside the paper that uses them.

    python scripts/recompute_text_numbers_2026_12_22.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import statistics as st
import sys
from pathlib import Path
from typing import Any, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from analyze_knn_clone_control import _load_archive  # noqa: E402
from score_names_forced_choice import log_spacing  # noqa: E402

from efe_picbreeder.stats import paired_t_interval  # noqa: E402

P1 = ROOT / "outputs" / "paper1"
P2 = ROOT / "llm_efe_picbreeder" / "outputs" / "paper2"
P3 = ROOT / "llm_efe_picbreeder" / "outputs" / "paper3"
P4 = ROOT / "llm_efe_picbreeder" / "outputs" / "paper4"
SEEDS = (42, 137, 256, 512, 1024)


def load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sign_flip(values: Sequence[float]) -> float:
    r"""Exact two-sided sign-flip $p$ of the mean."""
    observed = abs(sum(values))
    hits = sum(abs(sum(s * v for s, v in zip(signs, values))) >= observed - 1e-12
               for signs in itertools.product((1, -1), repeat=len(values)))
    return hits / 2 ** len(values)


def factor(logs: Sequence[float]) -> str:
    """Factor of a mean of decimal logarithms with its 95% t interval, the share above one and the sign-flip p."""
    lo, hi = paired_t_interval(logs)
    return (f"{10 ** st.mean(logs):.2f} [{10 ** lo:.2f}, {10 ** hi:.2f}], ahead on {sum(v > 0 for v in logs)}/{len(logs)}, "
            f"p = {sign_flip(logs):.3f}")


def rewired_against_twins(genomes: dict[str, Any], unlearnable: set[str], dead: set[str]) -> None:
    """Rewirings against their twins, with and without the graph whose task it cannot learn, and with the parent as the unit.

    The rewirings are made from three networks and share their parts within each, so that the tests over graphs hold for
    rewirings of these three networks only.
    """
    names = ("skull", "butterfly", "apple")
    for outcome in ("log_ratio_mse", "log_ratio_clip"):
        released = {n: genomes[f"picbreeder/{n}"][outcome] for n in names}
        live = {k: v[outcome] for k, v in genomes.items() if k.startswith("rewired/") and k not in dead}
        for label, rows in (("with every live twin", live), ("without tasks of weight zero", {k: v for k, v in live.items() if k not in unlearnable})):
            pooled, few = [*released.values(), *rows.values()], len(released)
            gaps = [abs(st.mean(pooled[i] for i in s) - st.mean(pooled[i] for i in range(len(pooled)) if i not in s))
                    for s in itertools.combinations(range(len(pooled)), few)]
            print(f"  {outcome}, {label}: released {10 ** st.mean(released.values()):.2f}; rewired {factor(list(rows.values()))}; "
                  f"released against rewired p = {sum(g >= gaps[0] - 1e-12 for g in gaps) / len(gaps):.3f}")
            by_parent = {n: st.mean(v for k, v in rows.items() if k.startswith(f"rewired/{n}")) for n in names}
            print(f"    one mean for each of the three networks: {factor(list(by_parent.values()))}; released over its own rewirings "
                  + ", ".join(f"{n} {10 ** (released[n] - by_parent[n]):.1f}" for n in names))


def cyclic_forgetting(analysis: Path | None = None) -> None:
    """Paper 1: rewired networks under the published forgetting protocol, depth, and tasks with one path.

    ``analysis`` is an ``analysis.json`` with replaced units (``analyze_cyclic_forgetting.py --replace-units``).
    """
    part = load(analysis or P1 / "cyclic_forgetting" / "analysis.json")["part_b"]
    genomes, dead = part["genomes"], set(part["post_hoc"]["collapsed_twins"])
    print("Paper 1, cyclic forgetting (twin error over graph error)")
    for name in ("skull", "butterfly", "apple"):
        def per_change(v: dict[str, Any]) -> float:
            return v["graph"]["mse"] / v["task"]["inside_mse"]
        own = per_change(genomes[f"picbreeder/{name}"])
        print(f"  {name}: rewirings forget", [round(per_change(v) / own, 1) for k, v in genomes.items()
                                              if k.startswith(f"rewired/{name}")], "times as much per requested change")
    units: dict[str, dict[str, Any]] = {}
    for group in ("picbreeder", "rewired", "evolved", "random"):
        for path in (P1 / "cyclic_forgetting" / "units" / "sweeps" / group).glob("*.pt"):
            unit = torch.load(path, map_location="cpu", weights_only=False)
            units[f"{group}/{unit['name']}"] = {"depth": unit["max_depth"], "genome": unit["genome"]}
    weight = {k: next(c["weight"] for c in units[k]["genome"]["connections"] if c["innovation_id"] == v["task"]["innovation_id"]) for k, v in genomes.items()}
    unlearnable = {k for k, w in weight.items() if w == 0.0}  # fine-tuning keeps weights of zero frozen
    print(f"  tasks of weight zero: {sorted(unlearnable) or 'none'}")
    rewired_against_twins(genomes, unlearnable, dead)
    for name in ("skull", "butterfly", "apple"):
        depths = [v["depth"] for k, v in units.items() if k.startswith(f"rewired/{name}")]
        print(f"  {name}: longest path {units[f'picbreeder/{name}']['depth']}, rewirings {st.mean(depths):.1f} "
              f"({min(depths)} to {max(depths)}, n = {len(depths)})")

    def paths_to_output(genome: dict[str, Any], innovation: int) -> int:
        outputs = {n["id"] for n in genome["nodes"] if n["kind"] == 2}
        edges = [c for c in genome["connections"] if c["enabled"]]
        children: dict[int, list[int]] = {}
        for c in edges:
            if c["weight"] != 0:
                children.setdefault(c["in_id"], []).append(c["out_id"])
        memo: dict[int, int] = {}

        def count(node: int) -> int:
            if node not in memo:
                memo[node] = int(node in outputs) + sum(count(w) for w in children.get(node, []))
            return memo[node]
        return count(next(c["out_id"] for c in edges if c["innovation_id"] == innovation))
    single = [k for k, v in genomes.items() if paths_to_output(units[k]["genome"], v["task"]["innovation_id"]) == 1]
    print(f"  tasks whose weight reaches the output by one path: {len(single)} of {len(genomes)}: {single}")
    advantage: dict[bool, list[float]] = {True: [], False: []}  # keyed by whether the weight has a single path
    for k, v in genomes.items():
        twins = [t["mse"] for t in v["sgd"] if t["r2"] >= 0.95]
        if twins:
            advantage[k in single].append(st.mean(math.log10(t / v["graph"]["mse"]) for t in twins))
    several, one = advantage[False], advantage[True]
    pooled, total = one + several, sum(one) + sum(several)
    def gap(sum_one: float) -> float:
        return abs((total - sum_one) / len(several) - sum_one / len(one))
    sums = [sum(c) for c in itertools.combinations(pooled, len(one))]  # every split of the graphs
    extreme, draws = sum(gap(x) >= gap(sum(one)) - 1e-12 for x in sums), len(sums)
    print(f"  advantage over twins with R^2 >= 0.95 (log10), several paths {st.mean(several):+.2f} (n = {len(several)}), "
          f"one path {st.mean(one):+.2f} (n = {len(one)}), exact permutation p = {extreme / draws:.3f}")


def positive_control_power(shift: float = 1.0, draws: int = 20_000, null: int = 60) -> None:
    r"""Paper 1: power of Fisher's combination over three networks for a shift of ``shift`` null SDs, $\alpha=0.05$."""
    rng = torch.Generator().manual_seed(0)
    log_p = torch.zeros(draws, dtype=torch.float64)
    for _ in range(3):
        own = torch.randn(draws, 1, generator=rng, dtype=torch.float64) - shift
        ref = torch.randn(draws, null, generator=rng, dtype=torch.float64)
        low = ((ref <= own).sum(1) + 1) / (null + 1)
        high = ((ref >= own).sum(1) + 1) / (null + 1)
        log_p += torch.log(torch.clamp(2 * torch.minimum(low, high), max=1.0))
    t = -log_p  # half of Fisher's statistic; its tail on six degrees of freedom is exp(-t)(1 + t + t^2/2)
    tail = torch.exp(-t) * (1 + t + t * t / 2)
    print(f"Paper 1, positive control: power {float((tail <= 0.05).double().mean()):.2f} for a shift of {shift} SD in all three networks")


def dictionaries_and_bursts() -> None:
    """Paper 2: niches by generation under two dictionaries, and what the bursts cost in breadth."""
    runs = P2 / "phase5b_tier2_and_horizon_l8" / "runs"

    def curve(path: Path) -> list[int]:
        return [g["num_niches"] for g in load(path)["generation_curve"]]
    wide = [curve(runs / f"gemma2_2b_matryoshka_32k_seed{s}.json") for s in SEEDS]
    narrow = [curve(runs / f"gemma2_2b_jumprelu_16k_seed{s}.json") for s in SEEDS]
    ratios = [sum(a[i] for a in wide) / sum(b[i] for b in narrow) for i in range(min(map(len, wide + narrow)))]
    print(f"Paper 2, dictionaries: niches at generation 0 {[a[0] for a in wide]} and {[b[0] for b in narrow]}; "
          f"ratio over the run {min(ratios):.2f} to {max(ratios):.2f}")
    for folder, flat, cascading, label in (
        (P2 / "phase3b_deepity_cure_l8" / "runs", "llm_mut_flat_efe", "llm_mut_cascading_efe", "1,200"),
        (runs, "llm_mut_flat_3600", "llm_mut_cascading_3600", "3,600"),
    ):
        diffs = []
        for s in SEEDS:
            f, c = curve(folder / f"{flat}_seed{s}.json"), curve(folder / f"{cascading}_seed{s}.json")
            diffs.append(c[-1] - f[len(c) - 1])
        print(f"Paper 2, bursts at {label} evaluations: Cascading at its end minus Flat after as many outer generations "
              f"{st.mean(diffs):.1f} (SD {st.stdev(diffs):.1f})")


def router_edge_swaps(num_swapped: int = 60) -> None:
    """Paper 2, Track 3: do two outputs of an evolved router share a hidden unit more or less often than chance?"""
    rng = random.Random(1)

    def graph(genome: dict[str, Any]) -> tuple[dict[int, int], list[tuple[int, int]]]:
        return ({n["id"]: n["kind"] for n in genome["nodes"]},
                [(c["in_id"], c["out_id"]) for c in genome["connections"] if c["enabled"]])

    def ancestors(kind: dict[int, int], edges: list[tuple[int, int]]) -> dict[int, set[int]]:
        parents: dict[int, list[int]] = {}
        for u, v in edges:
            parents.setdefault(v, []).append(u)
        out = {}
        for o in sorted(i for i, k in kind.items() if k == 2):
            seen: set[int] = set()
            stack = [o]
            while stack:
                for p in parents.get(stack.pop(), []):
                    if p not in seen:
                        seen.add(p)
                        stack.append(p)
            out[o] = {h for h in seen if kind[h] == 1}
        return out

    def sharing(kind: dict[int, int], edges: list[tuple[int, int]]) -> float:
        a = ancestors(kind, edges)
        return st.mean(float(bool(a[x] & a[y])) for x, y in itertools.combinations(a, 2))

    def reaches(edges: list[tuple[int, int]], start: int, goal: int) -> bool:
        children: dict[int, list[int]] = {}
        for u, v in edges:
            children.setdefault(u, []).append(v)
        stack, seen = [start], {start}
        while stack:
            node = stack.pop()
            if node == goal:
                return True
            for w in children.get(node, []):
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        return False

    def swap(edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Exchange the targets of random pairs of edges; degrees stay, and the graph stays acyclic."""
        edges, present = list(edges), set(edges)
        for _ in range(6 * len(edges)):
            i, j = rng.sample(range(len(edges)), 2)
            (a, b), (c, d) = edges[i], edges[j]
            if a in (c, d) or b in (c, d) or (a, d) in present or (c, b) in present:
                continue
            rest = [e for k, e in enumerate(edges) if k not in (i, j)]
            if reaches(rest, d, a) or reaches(rest + [(a, d)], b, c):
                continue
            present -= {(a, b), (c, d)}
            present |= {(a, d), (c, b)}
            edges[i], edges[j] = (a, d), (c, b)
        return edges
    for arm in ("efe_modular_router", "direct_multitask_neat"):
        diffs = []
        for s in SEEDS:
            kind, edges = graph(load(P2 / "phase7_shared_bridge_u1u2_rerun" / "runs" / f"seed{s}.json")["genomes"][arm])
            a = ancestors(kind, edges)
            live = set().union(*a.values()) | set(a)
            edges = [(u, v) for u, v in edges if v in live]
            diffs.append(sharing(kind, edges) - st.mean(sharing(kind, swap(edges)) for _ in range(num_swapped)))
        print(f"Paper 2, Track 3, {arm}: share of output pairs with a common hidden unit, evolved minus exchanged "
              f"{st.mean(diffs):+.3f} (SD {st.stdev(diffs):.3f}, p = {sign_flip(diffs):.4f})")


def recruited_span() -> None:
    """Merged draft, Suite C1: where the change on the base skills arises and how far each arm was trained."""
    print("Merged draft, Suite C1")
    for model in ("p4_gemma3_1b", "p4_gemma2_2b"):
        arms = [load(P4 / model / "runs" / f"c1_seed_{s}.json")["arms"] for s in SEEDS]
        free = next(k for k in arms[0] if k.startswith("kv_free_r4") and "decay" not in k)
        loss = {}
        for arm in ("dyn_sae_m64", free):
            kl = [[t["t0_forget_kl"] for t in a[arm]["steps"]] for a in arms]
            loss[arm] = st.mean(t["train_info"]["train_ce_end"] for a in arms for t in a[arm]["steps"][1:])
            print(f"  {model} {arm}: T0 KL after T4 {st.mean(k[-3] for k in kl):.4f}, at the end {st.mean(k[-1] for k in kl):.4f}; "
                  f"share of the last two tasks {st.mean((k[-1] - k[-3]) / k[-1] for k in kl):.3f}; final training loss {loss[arm]:.2f}")
        ratio = [a[free]["steps"][4]["t0_forget_kl"] / a["dyn_sae_m64"]["steps"][4]["t0_forget_kl"] for a in arms]
        print(f"  {model}: unconfined over span after T4 {math.exp(st.mean(map(math.log, ratio))):.2f} "
              f"({sum(r > 1 for r in ratio)}/5 above one); training loss {loss['dyn_sae_m64'] / loss[free]:.1f} times lower for the unconfined edit")
    diag = P4 / "p4_plasticity_diag" / "arms"
    for name in ("l2a_dyn_sae_mod_m64_rho100", "l3b_kv_free_r4_l17"):
        print(f"  diagnostic {name}: relative norm {load(diag / f'{name}.json')['summary']['t1_mean_rel_edit_norm']:.2f}")


def recruited_span_by_task(smallest: float = 1e-3) -> None:
    r"""Merged draft, Suite C1: unconfined over span of 64 atoms with the task as the unit.

    All seeds share prompts, recruited atoms and router keys. For each task on which an arm adds more than ``smallest``
    nats on $T_0$ (mean over seeds), the log ratio of the two additions is averaged over the two models.
    """
    by_task: dict[int, list[float]] = {}
    print("Merged draft, Suite C1, tasks as units (rank 4 against 64 atoms)")
    for model, layer in (("p4_gemma3_1b", 17), ("p4_gemma2_2b", 20)):
        arms = [load(P4 / model / "runs" / f"c1_seed_{s}.json")["arms"] for s in SEEDS]
        names = (f"kv_free_r4_l{layer}", "dyn_sae_m64")
        for task in range(1, 7):
            free, span = (st.mean(a[n]["steps"][task]["t0_forget_kl"] - a[n]["steps"][task - 1]["t0_forget_kl"] for a in arms) for n in names)
            if max(free, span) > smallest and min(free, span) > 0:
                by_task.setdefault(task, []).append(math.log(free / span))
        accuracy = [[100 * (a[n]["acc_matrix"][-1][0] - a[n]["acc_matrix"][0][0]) for a in arms] if "acc_matrix" in arms[0][n]
                    else [100 * (a[n]["matrices"]["top1"][-1][0] - a[n]["matrices"]["top1"][0][0]) for a in arms] for n in names]
        difference = [s_ - f_ for f_, s_ in zip(*accuracy)]
        print(f"  {model}: change of top-1 accuracy on T0 in points, unconfined {st.mean(accuracy[0]):.2f}, span {st.mean(accuracy[1]):.2f}, p = {sign_flip(difference):.4f}")
    logs = [st.mean(v) for v in by_task.values()]
    half = {4: 3.1824, 5: 2.7764}[len(logs)] * st.stdev(logs) / math.sqrt(len(logs))
    print(f"  factor {math.exp(st.mean(logs)):.1f} [{math.exp(st.mean(logs) - half):.1f}, {math.exp(st.mean(logs) + half):.1f}] over tasks {sorted(by_task)}, "
          f"above one on {sum(v > 0 for v in logs)}/{len(logs)}, p = {sign_flip(logs):.4f}")


def score_ablation_in_clip() -> None:
    """Paper 1, score ablation: spacing of the distinct archive images in CLIP space, with the score over without it."""
    def spacing(z: torch.Tensor) -> float:
        z = torch.nn.functional.normalize(z.double(), dim=1)
        d = torch.cdist(z, z)
        d.fill_diagonal_(math.inf)
        return float(torch.log(d.min(dim=1).values + 1e-6).mean())
    values: dict[str, list[tuple[float, float]]] = {}
    seeds = (*SEEDS, 2027, 3141, 4243, 5501, 6067)
    for arm in ("full_eot_efe", "control_a_no_bald"):
        for seed in seeds:
            checkpoint = P1 / "phase10_ablation_10seed" / arm / f"seed_{seed}" / "checkpoints" / "gen_0199.pt"
            stored = torch.load(checkpoint, map_location="cpu", weights_only=False)
            rows = [bytes(r) for r in stored["archive_dino_embeddings"].float().numpy()]
            keep = torch.tensor(sorted({row: i for i, row in reversed(list(enumerate(rows)))}.values()))
            clip = stored["archive_clip_embeddings"].float()[keep]
            even = torch.linspace(0, len(keep) - 1, 1800).round().long()
            values.setdefault(arm, []).append((spacing(clip), spacing(clip[even])))
    print("Paper 1, score ablation in CLIP space (distinct images)")
    for j, label in enumerate(("all distinct images", "1,800 images per run")):
        d = [a[j] - b[j] for a, b in zip(values["full_eot_efe"], values["control_a_no_bald"])]
        half = 2.2622 * st.stdev(d) / math.sqrt(len(d))
        print(f"  {label}: ratio {math.exp(st.mean(d)):.2f} [{math.exp(st.mean(d) - half):.2f}, {math.exp(st.mean(d) + half):.2f}], "
              f"wider with the score on {sum(v > 0 for v in d)}/{len(d)}, p = {sign_flip(d):.4f}")


def selectors_against_chance(num_winners: int = 1500) -> None:
    """Paper 1, limits: archive spacing of each selector over that of random parents, with elite copies barred.

    All archives are in DINOv2 space. Pixel surprisal selects on pixels, and its archive is read from the file in which
    its winners were encoded again.
    """
    def spacing(folder: str, run: str) -> float:
        return log_spacing(_load_archive(P1 / folder / "runs" / run, 200)[0], num_winners)
    seeds = (*SEEDS, 2027, 3141, 4243, 5501, 6067)
    chance = [spacing("uniform_random_barred_10seed", f"uniform_random_barred_seed{s}") for s in seeds]
    print(f"Paper 1, spacing over random parents among {num_winners} distinct winners, elite copies barred")
    for arm in ("rff_blr", "knn_k15", "rnd_replay", "rnd_no_replay", "pixel_surprisal"):
        d = [spacing("knn_clone_control_10seed", f"{arm}_clones_barred_seed{s}") - c for s, c in zip(seeds, chance)]
        lo, hi = paired_t_interval(d)
        print(f"  {arm}: {math.exp(st.mean(d)):.2f} [{math.exp(lo):.2f}, {math.exp(hi):.2f}], "
              f"wider on {sum(v > 0 for v in d)}/{len(d)}, p = {sign_flip(d):.4f}")


def fit_and_change() -> None:
    r"""Merged draft, Suite C1: change added on the base skills by $T_5$ and $T_6$ against the training loss reached."""
    def ranks(values: Sequence[float]) -> list[int]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        return [order.index(i) for i in range(len(values))]
    print("Merged draft, Suite C1, fit and change (arms: 16, 64, 256 atoms, rank 1, rank 4)")
    for model, layer in (("p4_gemma3_1b", 17), ("p4_gemma2_2b", 20)):
        names = ["dyn_sae_m16", "dyn_sae_m64", "dyn_sae_m256", f"kv_free_r1_l{layer}", f"kv_free_r4_l{layer}"]
        arms = [load(P4 / model / "runs" / f"c1_seed_{s}.json")["arms"] for s in SEEDS]
        for task in (5, 6):
            loss = [[a[n]["steps"][task]["train_info"]["train_ce_end"] for n in names] for a in arms]
            added = [[a[n]["steps"][task]["t0_forget_kl"] - a[n]["steps"][task - 1]["t0_forget_kl"] for n in names] for a in arms]
            rho, predicted = [], []
            for x, y in zip(loss, added):
                fit, change = ranks([-v for v in x]), ranks(y)
                n = len(names)
                rho.append(1 - 6 * sum((i - j) ** 2 for i, j in zip(fit, change)) / (n * (n * n - 1)))
                mx, my = st.mean(x[:3]), st.mean(math.log(v) for v in y[:3])  # confined arms only
                slope = sum((u - mx) * (math.log(v) - my) for u, v in zip(x[:3], y[:3])) / sum((u - mx) ** 2 for u in x[:3])
                predicted.append(my + slope * (x[4] - mx))
            print(f"  {model} T{task}: loss {[round(st.mean(c), 2) for c in zip(*loss)]}, KL added {[round(st.mean(c), 3) for c in zip(*added)]}; "
                  f"rank correlation by seed {[round(r, 1) for r in rho]}; rank 4 from the confined arms {math.exp(st.mean(predicted)):.3f}, "
                  f"observed {math.exp(st.mean(math.log(y[4]) for y in added)):.3f}")


def evolved_against_mask() -> None:
    """Merged draft: share of the base lift left after an edit, evolved graft minus random mask (Suites B1 and B2).

    Suite B1 of Gemma-2-2B is read from the runs behind the printed table (21 December, output head in float32). The
    older folder ``p3_suite_b_gemma2_2b`` holds superseded B1 runs, but its B2 runs are the reported ones.
    """
    def cell(run: dict[str, Any], target: str, optimizer: str, arch: str) -> dict[str, float]:
        block = run["dormancy_cells"][run["headline_dormancy_cell"]]
        key = f"{target}__{optimizer}__{arch}"
        return block["cells"][key] if key in block.get("cells", {}) else block["matrix"][target][optimizer][arch]

    def share(c: dict[str, float]) -> float:
        return c.get("untouched_post_lift", c.get("untouched_lift_after")) / c.get("untouched_pre_lift", c.get("untouched_lift_t0"))
    folders = [("p3_suite_b_gemma3_1b", s) for s in SEEDS]
    folders += [("p3_suite_b_gemma2_2b_pilot_fp32" if s == 42 else "p3_suite_b_gemma2_2b_v5_b1", s) for s in SEEDS]
    runs = [load(P3 / folder / "runs" / f"b1_seed_{s}.json")["suite_b1"] for folder, s in folders]
    print("Merged draft, Suite B1, ten graphs of two models")
    p_values = []
    for target, optimizer in itertools.product(("compatible", "incompatible"), ("adam", "sgd")):
        d = [share(cell(r, target, optimizer, "sparse_dag_ufr")) - share(cell(r, target, optimizer, "random_sparse_mask")) for r in runs]
        p_values.append(sign_flip(d))
        print(f"  {target}, {optimizer}: {st.mean(d):+.3f}, graft ahead on {sum(x > 0 for x in d)}/10, p = {p_values[-1]:.3f}")
    sizes = [r["random_sparse_distill"]["active_params"] / cell(r, "incompatible", "adam", "sparse_dag_ufr")["active_params"] for r in runs]
    fits = [r["random_sparse_distill"]["distill_r2"] for r in runs]
    adjusted, running = [0.0] * 4, 0.0
    for rank, i in enumerate(sorted(range(4), key=lambda j: p_values[j])):
        running = max(running, min(1.0, (4 - rank) * p_values[i]))
        adjusted[i] = running
    print(f"  p after Holm over the four cells {[round(p, 3) for p in adjusted]}; mask over graft parameters {st.mean(sizes):.2f}; "
          f"fit of the mask R^2 {min(fits):.2f} to {max(fits):.2f}")

    def base_lift(run: dict[str, Any], arm: str) -> tuple[float, float]:
        cell_b2 = run[arm]
        matrix = cell_b2["matrices"]["lift"] if "matrices" in cell_b2 else cell_b2["lift_matrix"]
        return float(matrix[0][0]), float(matrix[-1][0])
    d = []
    for folder in ("p3_suite_b_gemma3_1b", "p3_suite_b_gemma2_2b"):
        arms = [load(P3 / folder / "runs" / f"seed_{s}.json")["suite_b2"]["arms"] for s in SEEDS]
        graft, mask = ([base_lift(a, name) for a in arms] for name in ("ufr_efe_graft_adam", "random_sparse_mask"))
        print(f"  Suite B2, {folder}: share of the lift on T0 left after six tasks, graft {sum(x[1] for x in graft) / sum(x[0] for x in graft):.3f}, "
              f"mask {sum(x[1] for x in mask) / sum(x[0] for x in mask):.3f}")
        d += [g[1] / g[0] - m[1] / m[0] for g, m in zip(graft, mask)]
    print(f"  Suite B2: graft ahead on {sum(x > 1e-9 for x in d)}/10, tied on {sum(abs(x) <= 1e-9 for x in d)}, p = {sign_flip(d):.3f}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cyclic-analysis", type=Path, default=None, help="analysis.json of the cyclic test with replaced units.")
    args = p.parse_args()
    torch.set_num_threads(4)
    cyclic_forgetting(args.cyclic_analysis)
    positive_control_power()
    dictionaries_and_bursts()
    router_edge_swaps()
    recruited_span()
    recruited_span_by_task()
    score_ablation_in_clip()
    selectors_against_chance()
    fit_and_change()
    evolved_against_mask()


if __name__ == "__main__":
    main()
