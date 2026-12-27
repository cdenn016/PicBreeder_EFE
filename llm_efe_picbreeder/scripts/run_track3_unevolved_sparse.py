r"""Track 3: the same three edits in sparse networks that were not evolved.

At equal learning the evolved router changes the concepts that are never edited less than its dense SGD twin
(``run_track3_equal_learning.py``). The twin has many more connections than the router, so that the smaller change may be
a property of sparse networks and owe nothing to the search. This script makes two kinds of sparse networks without
evolution, trains them to reproduce the router and edits them as the router was edited.

``pruned``
    A feedforward network with every connection that the order of its nodes allows is trained on the router's outputs, and
    its weakest connections are removed in rounds until it has as many as the router has on paths from an input to an
    output. It starts with the router's active hidden nodes and output activations; the order of the hidden nodes and the
    weights are drawn anew for every network. Gradient descent, not a search over a population, chooses the wiring. A
    hidden node that loses its connections is gone, so that these networks have fewer hidden nodes than the router (1 to
    10 against 5 to 18 in a trial of the fit). With ``pruning.count: reaching_output`` the number to be matched includes
    the router's connections behind hidden nodes that receive no input; this setting was added after the first result.
``same_wiring``
    The router's own wiring with weights drawn anew and trained in the same way. Described only: it shows what the wiring
    does without the evolved weights.

A graph drawn at random with the router's counts is not used. In a trial of 15 such graphs most outputs were not learned,
because each concept is read almost entirely from an input of its own and a random graph seldom connects the two.

Every network is trained like the dense SGD twin (same loss, steps, restarts and polishing). It counts only if it has
learned every channel that both evolved routers have learned (train $R^2$ above the threshold of the stored run) and
reproduces the router on them with a mean $R^2$ of at least ``admit_r2``; the others are listed and not edited. Its edits
start from its own outputs, as those of the objective-only router do.

Reading rule, written before any of these networks was edited. The change of the learned channels that no edit names is
read after three successive Adam edits where one half of the edits is learned, on the lower envelope of each network's
points and under both interpolation rules of ``run_track3_equal_learning.py``. Changes are raised to at least
``CHANGE_FLOOR``. For each seed the $\log_{10}$ ratios are averaged over its networks. A difference counts as shown only
if it has the same sign on every one of at least five seeds and its 95% paired-t interval excludes zero, under both rules.

1. Router against ``pruned``. If the router changes less, sparsity alone does not account for its smaller change.
2. ``pruned`` against the stored dense SGD twin. If 1 is not shown and ``pruned`` changes less than the twin, sparse
   networks that were not evolved have the smaller change too, and it cannot be credited to the search.
3. In every other case the question stays open.

The stored folders are only read. Each seed is stored on its own, an interrupted run continues, and a stored seed made
with other settings is refused. The router is edited again here; its points must agree with the stored ones.

Usage (the inputs lie in another checkout)::

    python llm_efe_picbreeder/scripts/run_track3_unevolved_sparse.py --root <checkout with the stored runs> --dry-run
    python llm_efe_picbreeder/scripts/run_track3_unevolved_sparse.py --root <checkout with the stored runs>
    python llm_efe_picbreeder/scripts/run_track3_unevolved_sparse.py --root <checkout with the stored runs> --stage analyze
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # one thread per worker process

import torch  # noqa: E402
import yaml  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_track3_equal_learning as equal  # noqa: E402

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind  # noqa: E402
from efe_picbreeder.provenance import build_provenance, file_sha256, json_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import exact_sign_flip_test, paired_t_interval  # noqa: E402
from llm_efe_picbreeder.diagnostics.layerize_dag import DifferentiableDAG, LayerizedDAG, _map_output  # noqa: E402
from llm_efe_picbreeder.diagnostics.stage2_controls import interference_at_adaptation  # noqa: E402
from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import TRACK1_ACTIVATION_FNS  # noqa: E402
from llm_efe_picbreeder.substrates.track3_shared_bridge import shared_concept_router as scr  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "llm_efe_picbreeder" / "configs" / "track3_unevolved_sparse.yaml"

ROUTER, PRUNED, SAME_WIRING, DENSE_TWIN = "router", "pruned", "same_wiring", "dense_sgd_twin"
LEVEL = 0.5
MIN_SEEDS = equal.MIN_SEEDS
CHANGE_FLOOR = equal.CHANGE_FLOOR
RULES = ("power", "linear")
Points = list[dict[str, Any]]


# --- Sparse networks without evolution ----------------------------------------------------------------------------------


def _reached(start: Sequence[int], edges: Sequence[tuple[int, int]]) -> set[int]:
    """The nodes that can be reached from ``start`` along ``edges``, ``start`` included."""
    nxt: dict[int, list[int]] = {}
    for u, v in edges:
        nxt.setdefault(u, []).append(v)
    seen, todo = set(start), list(start)
    while todo:
        for v in nxt.get(todo.pop(), ()):
            if v not in seen:
                seen.add(v)
                todo.append(v)
    return seen


def edges_to(edges: Sequence[tuple[int, int]], outputs: Sequence[int]) -> list[tuple[int, int]]:
    """The edges from which one of ``outputs`` can be reached, in the given order."""
    back = _reached(outputs, [(v, u) for u, v in edges])
    return [(u, v) for u, v in edges if v in back]


def on_path_edges(edges: Sequence[tuple[int, int]], inputs: Sequence[int], outputs: Sequence[int]) -> list[tuple[int, int]]:
    """The edges that lie on a path from an input to an output, in the given order."""
    from_input = _reached(inputs, edges)
    return [(u, v) for u, v in edges_to(edges, outputs) if u in from_input]


def genome_edges(genome: Genome, count: str = "on_paths") -> list[tuple[int, int]]:
    """Enabled connections of ``genome`` that count.

    ``"on_paths"`` takes those on a path from an input to an output, ``"reaching_output"`` also those behind a hidden
    node without an input, which acts as a bias but is trained like any other.
    """
    edges = [(c.in_id, c.out_id) for c in sorted(genome.enabled_connections(), key=lambda c: c.innovation_id)]
    if count == "reaching_output":
        return edges_to(edges, genome.output_ids())
    if count != "on_paths":
        raise ValueError(f"unknown count {count!r}")
    return on_path_edges(edges, genome.input_ids(), genome.output_ids())


def active_hidden(genome: Genome, count: str = "on_paths") -> list[int]:
    """Hidden nodes at the ends of the connections that count."""
    ends = {n for e in genome_edges(genome, count) for n in e}
    return [h for h in genome.hidden_ids() if h in ends]


class PrunableDAG(nn.Module):
    r"""Feedforward network whose nodes read every earlier node, with a mask on its connections.

    Sources are the inputs and then the hidden nodes in order; targets are the hidden nodes and then the outputs. Hidden
    node $i$ may read the inputs and hidden nodes $j<i$, an output every input and hidden node.
    """

    mask: torch.Tensor  # (H + O, I + H), True for a connection that exists

    def __init__(self, num_inputs: int, hidden_acts: Sequence[int], output_acts: Sequence[int], seed: int) -> None:
        super().__init__()
        self.num_inputs, self.num_hidden, self.num_outputs = int(num_inputs), len(hidden_acts), len(output_acts)
        self.acts = [int(a) for a in (*hidden_acts, *output_acts)]
        rows, cols = self.num_hidden + self.num_outputs, self.num_inputs + self.num_hidden
        mask = torch.zeros((rows, cols), dtype=torch.bool)
        for i in range(rows):
            mask[i, : self.num_inputs + min(i, self.num_hidden)] = True
        gen = torch.Generator().manual_seed(int(seed))
        fan_in = mask.sum(dim=1, keepdim=True).float()  # (H + O, 1)
        self.weights = nn.Parameter(torch.randn((rows, cols), generator=gen) / fan_in.sqrt() * mask)
        self.biases = nn.Parameter(torch.zeros(rows))
        self.register_buffer("mask", mask)

    def values(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Values of all sources ``(N, I + H)`` and raw outputs ``(N, O)``."""
        w = self.weights * self.mask
        src = list(x.unbind(1))
        for i in range(self.num_hidden):
            acc = torch.stack(src, dim=1) @ w[i, : len(src)] + self.biases[i]  # (N,)
            src.append(TRACK1_ACTIVATION_FNS[self.acts[i]](acc))
        s = torch.stack(src, dim=1)
        acc = s @ w[self.num_hidden :].T + self.biases[self.num_hidden :]  # (N, O)
        raw = [TRACK1_ACTIVATION_FNS[a](acc[:, o]) for o, a in enumerate(self.acts[self.num_hidden :])]
        return s, torch.stack(raw, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _map_output(self.values(x)[1], "sigmoid")  # (N, O)

    def edges(self, mask: torch.Tensor | None = None) -> list[tuple[int, int]]:
        """Connections as (source, target) with inputs first, then hidden nodes, then outputs."""
        m = self.mask if mask is None else mask
        return [(int(c), self.num_inputs + int(r)) for r, c in m.nonzero().tolist()]

    def _on_paths(self, mask: torch.Tensor) -> torch.Tensor:
        first_out = self.num_inputs + self.num_hidden
        keep = on_path_edges(self.edges(mask), range(self.num_inputs), range(first_out, first_out + self.num_outputs))
        out = torch.zeros_like(mask)
        for u, v in keep:
            out[v - self.num_inputs, u] = True
        return out

    @torch.no_grad()
    def prune(self, count: int, x: torch.Tensor) -> None:
        r"""Keep at most ``count`` connections, those with the largest $|w_{ij}|\,\mathrm{sd}(v_j)$ that lie on a path.

        A connection can lose its path when another one goes, so the largest set of strongest connections is
        taken whose members on paths number at most ``count``.
        """
        sd = self.values(x)[0].std(dim=0)  # (I + H,)
        strength = (self.weights.abs() * sd).masked_fill(~self.mask, -1.0).flatten()
        order = torch.argsort(strength, descending=True, stable=True)[: int(self.mask.sum())]
        best = self._on_paths(self.mask)
        lo, hi = 0, len(order)  # the number on paths does not fall when a connection is added
        while lo < hi:
            mid = (lo + hi + 1) // 2
            m = torch.zeros_like(strength, dtype=torch.bool)
            m[order[:mid]] = True
            kept = self._on_paths(m.view_as(self.mask))
            if int(kept.sum()) <= int(count):
                lo, best = mid, kept
            else:
                hi = mid - 1
        if int(best.sum()) > int(count):  # no prefix fits, which needs count < 1
            raise ValueError(f"cannot keep {count} connections")
        self.mask.copy_(best)
        self.weights.mul_(best)

    def to_genome(self, input_ids: Sequence[int], output_ids: Sequence[int]) -> Genome:
        """The same network as a genome; hidden nodes without a connection are left out."""
        first = max([*input_ids, *output_ids]) + 1
        ids = [*input_ids, *(first + i for i in range(self.num_hidden)), *output_ids]
        edges, weights, biases = self.edges(), self.weights.detach(), self.biases.detach()
        used = {n for e in edges for n in e}
        nodes = {i: NodeGene(id=i, kind=NodeKind.INPUT, activation_id=0, bias=0.0) for i in input_ids}
        for t, act in enumerate(self.acts):
            kind = NodeKind.HIDDEN if t < self.num_hidden else NodeKind.OUTPUT
            if kind == NodeKind.OUTPUT or self.num_inputs + t in used:
                nid = ids[self.num_inputs + t]
                nodes[nid] = NodeGene(id=nid, kind=kind, activation_id=act, bias=float(biases[t]))
        conns = {
            k: ConnGene(in_id=ids[u], out_id=ids[v], weight=float(weights[v - self.num_inputs, u]), enabled=True, innovation_id=k)
            for k, (u, v) in enumerate(edges)
        }
        return Genome(genome_id=0, nodes=nodes, connections=conns)


def weighted_mse(target: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """The loss with which the dense twins are trained."""
    inv = 1.0 / target.var(dim=0, unbiased=False).clamp_min(1e-3)  # (C,)
    inv = inv / inv.mean()

    def loss(pred: torch.Tensor) -> torch.Tensor:
        per_c = (pred - target).pow(2).mean(dim=0)
        return 0.4 * per_c.mean() + 0.6 * (per_c * inv).mean()

    return loss


def pruned_genome(router: Genome, x: torch.Tensor, target: torch.Tensor, seed: int, p: Mapping[str, Any]) -> Genome:
    """A sparse network with at most the router's active hidden nodes and connections, wired by training and pruning."""
    rule = str(p.get("count", "on_paths"))
    hidden, count = active_hidden(router, rule), len(genome_edges(router, rule))
    acts = [router.nodes[h].activation_id for h in hidden]
    random.Random(int(seed)).shuffle(acts)
    net = PrunableDAG(len(router.input_ids()), acts, [router.nodes[o].activation_id for o in router.output_ids()], seed)
    loss = weighted_mse(target)

    def train(steps: int) -> None:
        opt = torch.optim.Adam(net.parameters(), lr=float(p["lr"]))
        for _ in range(int(steps)):
            opt.zero_grad(set_to_none=True)
            loss(net(x)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)
            opt.step()

    train(p["dense_steps"])
    full, rounds = int(net.mask.sum()), int(p["rounds"])
    for k in range(1, rounds + 1):
        net.prune(max(count, round(full * (count / full) ** (k / rounds))), x)
        if k < rounds:
            train(p["steps_per_round"])
    return net.to_genome(router.input_ids(), router.output_ids())


def redrawn_network(router: Genome, seed: int) -> DifferentiableDAG:
    r"""The router's wiring with weights and biases drawn from $N(0, \sigma^2)$, $\sigma^2$ the mean square of the router's."""
    net = DifferentiableDAG(router, output_mode="sigmoid", device="cpu")
    gen = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for q in net.parameters():
            q.copy_(torch.randn(q.shape, generator=gen) * q.pow(2).mean().sqrt())
    return net


def with_weights_of(genome: Genome, net: DifferentiableDAG) -> Genome:
    """``genome`` with the trained weights and biases of ``net``, which was built from it."""
    g = genome.clone(new_genome_id=genome.genome_id)
    by_innovation = {c.innovation_id: c for c in g.enabled_connections()}
    for c, w in zip(net.enabled_conns, net.weights.tolist(), strict=True):
        by_innovation[c.innovation_id].weight = float(w)
    for nid, b in zip(net.non_input_ids, net.biases.tolist(), strict=True):
        g.nodes[nid].bias = float(b)
    return g


def make_network(kind: str, router: Genome, x: torch.Tensor, target: torch.Tensor, seed: int, cfg: Mapping[str, Any]) -> tuple[Genome, dict[str, Any]]:
    """One trained network of ``kind`` and the record of its fit to the router."""
    genomes: dict[int, Genome] = {}

    def fresh(run_seed: int) -> DifferentiableDAG:
        if kind == SAME_WIRING:
            net = redrawn_network(router, run_seed)
            genomes[id(net)] = router
        else:
            g = pruned_genome(router, x, target, run_seed, cfg["pruning"])
            net = DifferentiableDAG(g, output_mode="sigmoid", device="cpu")
            genomes[id(net)] = g
        kept.append(net)  # keeps the ids above valid
        return net

    kept: list[DifferentiableDAG] = []
    t = cfg["training"]
    net, parity = scr._train_multioutput_parity_model(
        fresh, x, target, steps=int(t["steps"]), lr=float(t["lr"]), seed=int(seed), max_restarts=int(t["max_restarts"]), polish_steps=int(t["polish_steps"])
    )
    return with_weights_of(genomes[id(net)], net), parity


# --- Edits --------------------------------------------------------------------------------------------------------------


def shared_units(genome: Genome, edited: Sequence[int], others: Sequence[int]) -> dict[int, int]:
    """For each output channel of ``others`` the number of hidden nodes that it shares with an edited channel.

    A hidden node without an input counts, because its connections and its bias are trained too.
    """
    edges, outputs, hidden = genome_edges(genome, "reaching_output"), genome.output_ids(), set(genome.hidden_ids())

    def ancestors(channel: int) -> set[int]:
        return {n for e in edges_to(edges, [outputs[channel]]) for n in e} & hidden

    touched = set().union(*(ancestors(c) for c in edited))
    return {int(c): len(ancestors(c) & touched) for c in others}


def sweep(genome: Genome, ds: scr.Track3SeedDataset, edits: scr.SharedBridgeEdits, ma: Mapping[str, Any]) -> Points:
    """Three successive Adam edits at every learning rate and step count, each from the unedited network.

    The targets are relative to the network's own outputs, as those of both evolved routers are.
    """
    with torch.no_grad():
        base = DifferentiableDAG(genome, output_mode="sigmoid", device="cpu")(ds.x_train)
    targets = [(0.78 * base[:, s] + 0.19).clamp(0.02, 0.98) for s in edits.edit3_slots]
    points: Points = []
    for lr in ma["lrs_adam"]:
        for steps in ma["steps"]:
            net = DifferentiableDAG(genome, output_mode="sigmoid", device="cpu")
            res = scr._run_compat_seq3_edit(
                net, list(net.parameters()), ds.x_train, ds.x_val, edits.edit3_slots, edits.masks3, targets,
                model_kind="sparse", optimizer_kind="adam", steps_per_edit=int(steps), lr=float(lr), learned_slots=edits.learned,
            )
            points.append({"lr": float(lr), "steps": int(steps), "adaptation": 1.0 - res.target_adapt_ratio,
                           "interference_learned": res.cumulative_untouched_learned_mse, "interference": res.cumulative_untouched5_mse,
                           "interference_prev_edited": res.prev_edited_forgetting_mse})
    return points


def run_seed(seed: int, cfg: Mapping[str, Any], base: Mapping[str, Any], stored: Mapping[str, Any], cache: Mapping[str, Any], texts_dir: Path) -> dict[str, Any]:
    """All networks of one seed, trained and, if admitted, edited."""
    t0 = time.perf_counter()
    t = base["teacher"]
    ds = scr.build_seed_bridge_dataset(
        cache, phase3b_runs_dir=texts_dir, seed=int(seed), num_concepts=int(t["num_concepts"]), d_epi=int(t["d_epi"]),
        zca_eps=float(t["zca_eps"]), input_basis=str(t.get("input_basis", "target_encoder")),
    )
    router, direct = (Genome.from_dict(stored["genomes"][a]) for a in ("efe_modular_router", "direct_multitask_neat"))
    port = LayerizedDAG(router, num_inputs=ds.num_inputs, num_outputs=ds.num_concepts, output_mode="sigmoid", device="cpu")
    threshold = float(stored["forgetting"]["learned_r2_min"])
    edits = scr.prepare_shared_bridge_edits(direct, port, ds, seed=int(seed), edit_learned_r2_min=threshold, xor_on_learned_channels=True)
    others = [c for c in edits.learned if c not in edits.edit3_slots]
    with torch.no_grad():
        target = DifferentiableDAG(router, output_mode="sigmoid", device="cpu")(ds.x_train)  # (N, C)
    ma = base["audit"]["matched_adaptation"]

    networks: list[dict[str, Any]] = [{"kind": ROUTER, "draw": 0, "admitted": True, "genome": router.to_dict(), "points": sweep(router, ds, edits, ma)}]
    for kind, draws in ((PRUNED, cfg["networks"]["pruned"]), (SAME_WIRING, cfg["networks"]["same_wiring"])):
        for k in range(int(draws)):
            genome, parity = make_network(kind, router, ds.x_train, target, int(seed) * 1000 + 100 * (kind == SAME_WIRING) + k, cfg)
            with torch.no_grad():
                teacher_r2 = scr.compute_per_concept_r2(DifferentiableDAG(genome, output_mode="sigmoid", device="cpu")(ds.x_train), ds.y_train).tolist()
            r2 = [float(parity["per_concept_r2"][c]) for c in edits.learned]
            unlearned = [c for c in edits.learned if not teacher_r2[c] > threshold]
            row = {"kind": kind, "draw": k, "admitted": not unlearned and sum(r2) / len(r2) >= float(cfg["networks"]["admit_r2"]),
                   "unlearned": unlearned, "r2_to_router_learned": sum(r2) / len(r2), "r2_to_router_lowest": min(r2), "parity": parity, "genome": genome.to_dict()}
            row["points"] = sweep(genome, ds, edits, ma) if row["admitted"] else []
            networks.append(row)
            print(f"seed {seed} {kind} {k}: {len(genome_edges(genome))} connections, R2 to the router {row['r2_to_router_learned']:.3f} (lowest {row['r2_to_router_lowest']:.3f})"
                  f"{'' if row['admitted'] else ', not admitted'}", flush=True)
    return {"seed": int(seed), "learned": list(edits.learned), "edited": list(edits.edit3_slots), "never_edited": others, "networks": networks, "wall_time_s": time.perf_counter() - t0}


def _worker(seed: int, cfg: dict[str, Any], base: dict[str, Any], stored_file: Path, cache_file: Path, texts_dir: Path) -> dict[str, Any]:
    torch.set_num_threads(int(cfg["experiment"]["threads_per_worker"]))
    stored = json.loads(stored_file.read_text(encoding="utf-8"))
    return run_seed(seed, cfg, base, stored, equal.load_corpus_cache(cache_file, base), texts_dir)


# --- Readings -----------------------------------------------------------------------------------------------------------


def stored_points(stored: Mapping[str, Any], model_kind: str) -> Points:
    """Points of one network of the stored equal-learning run for three successive Adam edits."""
    return [p for p in stored["adaptation_sweep"]["points"] if p["edit"] == "compat_seq3" and p["optimizer"] == "adam" and p["model_kind"] == model_kind]


def change_at(points: Points, rule: str, level: float = LEVEL) -> float:
    """Change of the learned channels that no edit names where the share ``level`` is learned; NaN if it is never reached."""
    return interference_at_adaptation([(p["adaptation"], p["interference_learned"]) for p in points], level, rule=rule)


def check_router(run: Mapping[str, Any], stored: Mapping[str, Any]) -> list[tuple[str, bool, str]]:
    """The channels and the router's points are those of the stored run."""
    new = {(p["lr"], p["steps"]): p for p in run["networks"][0]["points"]}
    old = {(p["lr"], p["steps"]): p for p in stored_points(stored, "efe_sparse_dag")}
    off = [k for k in new if k not in old or not all(equal._close(new[k][f], old[k][f], rel=0.01, floor=CHANGE_FLOOR) for f in ("adaptation", "interference_learned"))]
    same = run["learned"] == stored["forgetting"]["learned_slots_both_arms"] and run["edited"] == stored["forgetting"]["seq3_slots"]
    return [("learned and edited channels are the stored ones", same, str(run["edited"])), ("the router's points return the stored ones", bool(new) and not off, f"{len(off)} of {len(new)} differ")]


def compare(lower: Mapping[int, Sequence[float]], higher: Mapping[int, Sequence[float]]) -> dict[str, Any]:
    r"""Seedwise mean of $\log_{10}$ (change in ``higher`` / change in ``lower``) over all pairs of networks.

    Networks that never learn the share are left out, and with them a seed on which one side has none.
    """
    logs: dict[int, float] = {}
    for s in lower:
        a, b = ([math.log10(max(v, CHANGE_FLOOR)) for v in side.get(s, ()) if math.isfinite(v)] for side in (lower, higher))
        if a and b:
            logs[s] = sum(b) / len(b) - sum(a) / len(a)
    vals = list(logs.values())
    out: dict[str, Any] = {"n": len(vals), "log10_ratio": {str(s): v for s, v in logs.items()}, "lower_shown": False, "higher_shown": False}
    if len(vals) < 2:
        return out
    lo, hi = paired_t_interval(vals)
    wins, losses = sum(v > 0.0 for v in vals), sum(v < 0.0 for v in vals)
    out.update(mean=sum(vals) / len(vals), ci95=[lo, hi], wins=wins, losses=losses, p_two_sided=exact_sign_flip_test(vals)["p_two_sided"],
               lower_shown=len(vals) >= MIN_SEEDS and wins == len(vals) and lo > 0.0, higher_shown=len(vals) >= MIN_SEEDS and losses == len(vals) and hi < 0.0)
    return out


def conclusion(router_vs_pruned: Mapping[str, Any], pruned_vs_twin: Mapping[str, Any]) -> str:
    """What the reading rule says; both arguments map an interpolation rule to its comparison."""
    if all(router_vs_pruned[r]["lower_shown"] for r in RULES):
        return "the router changes less than sparse networks that were not evolved; sparsity alone does not account for its smaller change"
    if all(pruned_vs_twin[r]["lower_shown"] for r in RULES):
        return "sparse networks that were not evolved change less than the dense twin too, and no lead of the router over them is shown; the smaller change cannot be credited to the search"
    return "open: neither the router against the pruned networks nor these against the dense twin gives a difference that counts as shown"


def described(genome: Genome, edited: Sequence[int], others: Sequence[int]) -> dict[str, Any]:
    """Counts of one network; connections and hidden nodes under both rules of :func:`genome_edges`."""
    out: dict[str, Any] = {"shared_units": {str(k): v for k, v in shared_units(genome, edited, others).items()}}
    for key, rule in (("", "on_paths"), ("_reaching_output", "reaching_output")):
        out |= {f"hidden{key}": len(active_hidden(genome, rule)), f"connections{key}": len(genome_edges(genome, rule))}
    return out


def analyze(runs: Sequence[Mapping[str, Any]], stored: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Checks first; readings only if all of them hold."""
    checks = [{"seed": r["seed"], "check": n, "holds": ok, "detail": d} for r in runs for n, ok, d in check_router(r, stored[r["seed"]])]
    out: dict[str, Any] = {"seeds": [r["seed"] for r in runs], "checks": checks, "all_checks_hold": all(c["holds"] for c in checks)}
    out["networks"] = [
        {k: v for k, v in n.items() if k not in ("points", "genome", "parity")}
        | {"seed": r["seed"], **{f"change_{rule}": change_at(n["points"], rule) if n["admitted"] else None for rule in RULES}}
        | described(Genome.from_dict(stored[r["seed"]]["genomes"]["efe_modular_router"] if n["kind"] == ROUTER else n["genome"]), r["edited"], r["never_edited"])
        for r in runs
        for n in r["networks"]
    ]
    if not out["all_checks_hold"]:
        return out

    def values(kind: str, rule: str) -> dict[int, list[float]]:
        if kind == DENSE_TWIN:
            return {r["seed"]: [change_at(stored_points(stored[r["seed"]], DENSE_TWIN), rule)] for r in runs}
        return {r["seed"]: [change_at(n["points"], rule) for n in r["networks"] if n["kind"] == kind and n["admitted"]] for r in runs}

    pairs = ((ROUTER, PRUNED), (PRUNED, DENSE_TWIN), (ROUTER, SAME_WIRING), (SAME_WIRING, DENSE_TWIN), (ROUTER, DENSE_TWIN))
    out["comparisons"] = {f"{a} against {b}": {rule: compare(values(a, rule), values(b, rule)) for rule in RULES} for a, b in pairs}
    out["conclusion"] = conclusion(out["comparisons"][f"{ROUTER} against {PRUNED}"], out["comparisons"][f"{PRUNED} against {DENSE_TWIN}"])
    return out


def report(result: Mapping[str, Any]) -> str:
    """Markdown report; checks before results."""
    lines = ["# Track 3: sparse networks that were not evolved", "", "## Checks", "", "| Seed | Check | Holds | Detail |", "| :---: | :--- | :---: | :--- |"]
    lines += [f"| {c['seed']} | {c['check']} | {'yes' if c['holds'] else '**NO**'} | {c['detail']} |" for c in result["checks"]]
    if not result["all_checks_hold"]:
        return "\n".join([*lines, "", "A check fails; no result is read."]) + "\n"
    lines += ["", "## Reading", "", f"Result: **{result['conclusion']}**.", "",
              "Change of the learned concepts that are never edited, after three Adam edits of which one half is learned. A positive ratio means that the first network changes less.", "",
              "| Comparison | Rule | Seeds | log10 ratio [95%] | First lower / higher | p | Shown |", "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"]
    for name, by_rule in result["comparisons"].items():
        for rule, c in by_rule.items():
            cell = f"{c['mean']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}] | {c['wins']} / {c['losses']} | {c['p_two_sided']:.4f}" if c["n"] >= 2 else "— | — | —"
            lines.append(f"| {name} | {rule} | {c['n']} | {cell} | {'first changes less' if c['lower_shown'] else 'first changes more' if c['higher_shown'] else 'no'} |")
    lines += ["", "The first two comparisons decide; the others are described.", "", "## Networks", "",
              "| Seed | Network | Hidden | Connections (all that reach an output) | R2 to the router (lowest) | Never-edited concepts without a shared unit | Change at one half (1e-3) |",
              "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |"]
    for n in result["networks"]:
        fit = "—" if n["kind"] == ROUTER else f"{n['r2_to_router_learned']:.3f} ({n['r2_to_router_lowest']:.3f})"
        cut = f"{sum(v == 0 for v in n['shared_units'].values())} of {len(n['shared_units'])}"
        value = n["change_power"]
        change = "not admitted" if not n["admitted"] else "never reached" if value is None or math.isnan(value) else f"{1e3 * value:.3g}"
        lines.append(f"| {n['seed']} | {n['kind']} {n['draw']} | {n['hidden']} | {n['connections']} ({n['connections_reaching_output']}) | {fit} | {cut} | {change} |")
    return "\n".join(lines) + "\n"


# --- Command line -------------------------------------------------------------------------------------------------------


def dry_run_config(cfg: dict[str, Any], base: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """One network of each kind, trained for a few steps and edited at two settings."""
    small, small_base = copy.deepcopy(cfg), copy.deepcopy(base)
    small["networks"].update(pruned=1, same_wiring=1, admit_r2=-math.inf)
    small["pruning"].update(dense_steps=5, rounds=2, steps_per_round=2)
    small["training"].update(steps=5, polish_steps=0, max_restarts=1)
    small_base["audit"]["matched_adaptation"].update(lrs_adam=[0.005], steps=[1, 2])
    return small, small_base


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="folder below which the relative paths of the stored runs and of the output lie")
    parser.add_argument("--output-dir", type=Path, default=None, help="replaces experiment.output_dir")
    parser.add_argument("--stage", choices=("run", "analyze", "all"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="subset for the run stage; the analysis needs all of them")
    parser.add_argument("--dry-run", action="store_true", help="a few steps for the first seed; write nothing")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    base = yaml.safe_load((args.config.parent / cfg["inputs"]["equal_learning_config"]).read_text(encoding="utf-8"))
    root = args.root.resolve()
    stored_dir = equal.resolve(root, base["experiment"]["output_dir"])
    cache_file = equal.resolve(root, base["inputs"]["stored_run_dir"]) / equal.CACHE_FILE
    texts_dir = equal.resolve(root, base["teacher"]["phase3b_runs_dir"])
    out_dir = args.output_dir or equal.resolve(root, cfg["experiment"]["output_dir"])
    all_seeds = [int(s) for s in base["experiment"]["seeds"]]
    seeds = args.seeds or all_seeds
    if set(seeds) - set(all_seeds):
        parser.error(f"--seeds must be among {all_seeds}")
    if out_dir.resolve() == stored_dir.resolve():
        parser.error("the output folder is the folder of the stored run")
    stored_files = {s: stored_dir / "runs" / f"seed{s}.json" for s in all_seeds}

    if args.dry_run:
        small, small_base = dry_run_config(cfg, base)
        run = _worker(seeds[0], small, small_base, stored_files[seeds[0]], cache_file, texts_dir)
        checks = check_router(run, json.loads(stored_files[seeds[0]].read_text(encoding="utf-8")))
        for name, ok, detail in checks:
            print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
        print(f"output folder of the real run: {out_dir}{' (exists)' if out_dir.exists() else ''}; seeds {seeds}")
        return int(not all(ok for _, ok, _ in checks))

    runs_dir = out_dir / "runs"
    upstream = {f"seed{s}": file_sha256(p) for s, p in stored_files.items()}
    fingerprints = {s: json_sha256({"config": cfg, "equal_learning_config": base, "stored_run": upstream[f"seed{s}"], "seed": s}) for s in all_seeds}

    def load(s: int) -> dict[str, Any]:
        run = json.loads((runs_dir / f"seed{s}.json").read_text(encoding="utf-8"))
        if run.get("fingerprint") != fingerprints[s]:
            raise SystemExit(f"seed {s} in {runs_dir} was made with other settings; choose another --output-dir")
        return run

    if args.stage in ("run", "all"):
        todo = [s for s in seeds if not (runs_dir / f"seed{s}.json").exists() or load(s) is None]
        runs_dir.mkdir(parents=True, exist_ok=True)
        prov = build_provenance({"cfg": cfg, "equal_learning_config": base, "seeds": seeds}, repo_root=REPO_ROOT, upstream=upstream)
        write_provenance(out_dir, prov, filename=f"provenance_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json")
        print(f"commit {prov['git_commit']} (uncommitted changes: {prov['git_dirty']}); seeds to run: {todo}", flush=True)
        with ProcessPoolExecutor(max_workers=int(cfg["experiment"]["workers"]), mp_context=get_context("spawn")) as pool:
            futures = {s: pool.submit(_worker, s, cfg, base, stored_files[s], cache_file, texts_dir) for s in todo}
            for s, fut in futures.items():
                run = fut.result()
                equal.phase7.atomic_write_json(runs_dir / f"seed{s}.json", {**run, "fingerprint": fingerprints[s], "git_commit": prov["git_commit"]})
                print(f"seed {s}: {run['wall_time_s']:.0f} s", flush=True)

    missing = [s for s in all_seeds if not (runs_dir / f"seed{s}.json").exists()]
    if missing:
        print(f"seeds {missing} are missing; the analysis reads all {len(all_seeds)}")
        return 0 if args.stage == "run" else 1
    if args.stage == "run":
        return 0
    result = analyze([load(s) for s in all_seeds], {s: json.loads(p.read_text(encoding="utf-8")) for s, p in stored_files.items()})
    equal.phase7.atomic_write_json(out_dir / "summary.json", result)
    text = report(result)
    (out_dir / "TRACK3_UNEVOLVED_SPARSE_REPORT.md").write_text(text, encoding="utf-8")
    print(text)
    return int(not result["all_checks_hold"])


if __name__ == "__main__":
    raise SystemExit(main())
