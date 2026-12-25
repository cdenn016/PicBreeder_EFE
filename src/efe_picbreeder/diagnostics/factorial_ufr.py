r"""Factored-representation ingredient factorial (pre-registration of 2026-12-11).

Specification: ``docs/prereg-factored-representation-factorial_2026-12-11.md`` and its section
"Implementation details fixed before the first run (2026-12-11)", which records every choice made
here that the pre-registration leaves open. This module holds the pure, testable pieces; the
driver is ``scripts/run_factorial_ufr.py``.

Cells. Eight fixed-target cells cross the optimizer (NEAT evolution, Adam on pixel MSE), growth
(incremental, fixed architecture) and connection cost (on, off); two open-ended cells run the
Paper 1 EFE selector (HSV ``full_rff_blr``) with the connection cost on or off.

Objectives. A NEAT fixed-target genome $g$ with image $o_g$ and target $t$ has fitness

$$f(g) = -\mathrm{MSE}(o_g, t) - \lambda_E\, |E(g)|,$$

with $|E(g)|$ its enabled connections and $\lambda_E = 0$ when the cost is off. An SGD cell
minimizes $\mathrm{MSE}(o_\theta, t) + \lambda_1 \sum_e |w_e|$ over the edge weights $w_e$ and the
node biases of the target topology. An open-ended cell with the cost on selects on
$s_i - \lambda_{\mathrm{EFE}} |E(g_i)|$, $s_i$ the observer's BALD score.

Factoredness. Primary metrics are the novel-map fraction (novel latent maps with
$|\rho| \le 0.98$ divided by hidden units) and the PCA symmetry energy of the layerized network,
from :func:`efe_picbreeder.diagnostics.layerize.extract_layer_maps_and_pca` exactly as
``scripts/run_kumar_alignment.py`` computes them. Lower is more factored on both, the convention
of the Paper 1 and Paper 2 UFR tables (fewer novel maps than the dense twins and lower PCA
symmetry energy count as UFR evidence).

Analysis. Paired by target image: exact two-sided sign-flip p-values and 95% paired t intervals
(:mod:`efe_picbreeder.stats`), Holm over the comparisons each hypothesis names, the 90% interval
equivalence rule with margins 0.10 (novel-map fraction) and 10% of the NEAT cell's mean (PCA
symmetry energy), the fit-quality filter (the twin parity rule) with its "not comparable" rule,
and the H4 Spearman correlation with a permutation p-value.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

from efe_picbreeder.config import CPPNConfig, ExperimentConfig, NEATConfig, SelectionConfig, load_config
from efe_picbreeder.cppn.genome import Genome, InnovationTracker, NodeKind, create_initial_genome
from efe_picbreeder.cppn.neat import Speciator, reproduce_population
from efe_picbreeder.cppn.renderer import CPPNRenderer
from efe_picbreeder.cppn.selection import boltzmann_select
from efe_picbreeder.diagnostics.twin_parity import (
    REGISTERED_PSNR_MIN,
    REGISTERED_R2_MIN,
    compute_image_psnr,
    compute_image_r2,
    twin_meets_parity,
)
from efe_picbreeder.diagnostics.weight_space import DifferentiableCPPN
from efe_picbreeder.provenance import build_provenance, config_hash
from efe_picbreeder.stats import exact_sign_flip_test, holm_adjust, paired_comparison, paired_t_interval

REPO_ROOT = Path(__file__).resolve().parents[3]
HERO_CONFIG_PATH = REPO_ROOT / "configs" / "rff_dinov2_hsv.yaml"
PROTOCOL_VERSION = "factorial_ufr_v1"

# ---------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------

OPTIMIZERS: tuple[str, ...] = ("neat", "sgd")
GROWTH_LEVELS: tuple[str, ...] = ("incremental", "fixed")
OBJECTIVES: tuple[str, ...] = ("fixed_target", "open_ended_efe")


@dataclass(frozen=True)
class CellSpec:
    """One cell of the factorial: optimizer, growth, connection cost and objective."""

    name: str
    optimizer: str
    growth: str
    cost: bool
    objective: str

    @property
    def fit_filter_applies(self) -> bool:
        """The fit-quality filter applies to fixed-target cells; an open-ended cell has no target."""
        return self.objective == "fixed_target"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _cell_name(optimizer: str, growth: str, cost: bool, objective: str) -> str:
    if objective == "open_ended_efe":
        return f"{optimizer}_open_{'cost' if cost else 'nocost'}"
    g = "growth" if growth == "incremental" else "static"
    head = f"{optimizer}_fixed" if optimizer == "neat" else optimizer
    return f"{head}_{g}_{'cost' if cost else 'nocost'}"


def factorial_cells() -> tuple[CellSpec, ...]:
    """The ten registered cells in a fixed order (eight fixed-target, then two open-ended)."""
    cells: list[CellSpec] = []
    for opt in OPTIMIZERS:
        for growth in GROWTH_LEVELS:
            for cost in (False, True):
                cells.append(CellSpec(_cell_name(opt, growth, cost, "fixed_target"), opt, growth, cost, "fixed_target"))
    for cost in (False, True):
        # Open-ended NEAT grows its topology as in the Paper 1 hero runs.
        cells.append(CellSpec(_cell_name("neat", "incremental", cost, "open_ended_efe"), "neat", "incremental", cost,
                              "open_ended_efe"))
    return tuple(cells)


CELLS: tuple[CellSpec, ...] = factorial_cells()
CELLS_BY_NAME: dict[str, CellSpec] = {c.name: c for c in CELLS}
# NEAT's defaults (standard NEAT with growth, no connection cost): the "NEAT cell" of H1 to H3.
REFERENCE_NEAT_CELL = "neat_fixed_growth_nocost"
H1_SGD_CELL = "sgd_growth_cost"
SGD_CELLS: tuple[str, ...] = tuple(c.name for c in CELLS if c.optimizer == "sgd")
OPEN_NOCOST_CELL = "neat_open_nocost"
OPEN_COST_CELL = "neat_open_cost"

PRIMARY_METRICS: tuple[str, ...] = ("novel_map_fraction", "pca_symmetry_energy")
# Metric name -> higher_is_better. Primary metrics: lower is more factored.
METRIC_DIRECTIONS: dict[str, bool] = {
    "novel_map_fraction": False,
    "pca_symmetry_energy": False,
    "sweep_straightness": True,
    "sweep_jitter": False,
    "forget_held_out_mse": False,
    "forget_dinov2_drift": False,
    "psnr": True,
    "r2": True,
}
SECONDARY_METRICS: tuple[str, ...] = tuple(m for m in METRIC_DIRECTIONS if m not in PRIMARY_METRICS)

NMF_MARGIN = 0.10
PCA_MARGIN_REL = 0.10
EQUIVALENCE_CONFIDENCE = 0.90
CI_CONFIDENCE = 0.95
H2_ALPHA = 0.05
H4_ALPHA = 0.05
H4_NUM_PERMUTATIONS = 100_000
H4_PERMUTATION_SEED = 0
FIT_GAP_REFERENCE_DB = 100.0  # PSNR of an exact fit under compute_image_psnr (MSE floored at 1e-10)


# ---------------------------------------------------------------------------
# Budgets and cost coefficients
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactorialBudget:
    """Budgets of the pre-registration as amended (Amendment 1).

    ``generations`` is the open-ended EFE budget (the 150-generation hero runs); ``neat_generations``
    is the fixed-target NEAT budget (2,000 generations under Amendment 1).
    """

    generations: int = 150
    neat_generations: int = 2000
    pop_size: int = 48
    num_parents: int = 12
    neat_seeds: int = 3
    sgd_steps: int = 6000
    sgd_inits: int = 3
    sgd_lr: float = 3e-3
    sgd_eta_min_ratio: float = 0.02
    sgd_grad_clip: float = 5.0
    weight_init_std: float = 1.0
    bias_init_std: float = 0.5

    def scaled(self, budget_scale: float) -> FactorialBudget:
        """Generations and Adam steps times ``budget_scale`` (smoke runs only), at least 2 and 20."""
        s = float(budget_scale)
        if not (s > 0.0 and math.isfinite(s)):
            raise ValueError(f"budget_scale must be positive, got {budget_scale!r}")
        if s == 1.0:
            return self
        return dataclasses.replace(
            self,
            generations=max(2, int(round(self.generations * s))),
            neat_generations=max(2, int(round(self.neat_generations * s))),
            sgd_steps=max(20, int(round(self.sgd_steps * s))),
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class CostCoefficients:
    r"""Connection-cost coefficients, fixed before any run.

    ``neat_edge``: $\lambda_E$, MSE units per enabled connection in the NEAT fixed-target fitness.
    ``sgd_l1``: $\lambda_1$, MSE units per unit of $\sum_e |w_e|$ in the SGD loss; equal to
    ``neat_edge`` so that a unit-magnitude edge costs the same under both optimizers.
    ``efe_edge``: $\lambda_{\mathrm{EFE}}$, BALD units per enabled connection in the open-ended
    selection score.
    """

    neat_edge: float = 1e-5
    sgd_l1: float = 1e-5
    efe_edge: float = 2e-3

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Topology helpers
# ---------------------------------------------------------------------------


def enabled_subgraph(genome: Genome) -> Genome:
    """The target topology: enabled connections, and every node they touch plus inputs and outputs.

    Disabled connections and hidden nodes without an enabled connection do not affect the rendered
    image; dropping them gives every cell the same, well-defined architecture.
    """
    g = genome.clone(parent_ids=())
    g.connections = {k: c.clone() for k, c in genome.connections.items() if c.enabled}
    touched = {c.in_id for c in g.connections.values()} | {c.out_id for c in g.connections.values()}
    g.nodes = {
        nid: n.clone()
        for nid, n in genome.nodes.items()
        if n.kind != NodeKind.HIDDEN or nid in touched
    }
    return g


def topology_signature(genome: Genome) -> tuple[Any, ...]:
    """Node ids with kinds and activations, and the enabled edge set: equal iff the topology is equal."""
    nodes = tuple(sorted((nid, int(n.kind), int(n.activation_id)) for nid, n in genome.nodes.items()))
    edges = tuple(sorted((c.in_id, c.out_id) for c in genome.connections.values() if c.enabled))
    return nodes, edges


def growth_order(genome: Genome) -> list[int]:
    """Insertion order of hidden nodes for SGD growth: ascending node id, i.e. NEAT creation order.

    NEAT node ids come from a monotone counter (``InnovationTracker``), so this is the order in which
    evolution added the nodes.
    """
    return sorted(genome.hidden_ids())


def growth_insertion_steps(num_hidden: int, total_steps: int) -> list[int]:
    r"""Steps at which hidden nodes $1, \dots, H$ are inserted: $t_k = \lfloor k S / (H + 1) \rfloor$.

    The $H + 1$ stages (0 to $H$ hidden nodes) get equal shares of the $S$ Adam steps, so the run
    ends with $\lceil S/(H+1) \rceil$ or so steps at the full target topology.
    """
    h, s = int(num_hidden), int(total_steps)
    if h < 0 or s < 1:
        raise ValueError(f"need num_hidden >= 0 and total_steps >= 1, got {h}, {s}")
    return [(k * s) // (h + 1) for k in range(1, h + 1)]


def connection_cost(genome: Genome, coeff: float) -> float:
    r"""$\lambda |E(g)|$ with $|E(g)|$ the enabled connections of ``genome``."""
    return float(coeff) * float(genome.num_enabled_conns)


def fixed_target_fitness(
    images: torch.Tensor,
    target: torch.Tensor,
    genomes: Sequence[Genome],
    edge_cost: float,
) -> torch.Tensor:
    r"""NEAT fixed-target fitness $f(g) = -\mathrm{MSE}(o_g, t) - \lambda_E |E(g)|$, shape ``(B,)``, float64.

    ``images``: ``(B, 3, H, W)``; ``target``: ``(1, 3, H, W)`` or ``(3, H, W)``.
    """
    if images.ndim != 4:
        raise ValueError(f"images must be (B, 3, H, W), got {tuple(images.shape)}")
    t = target if target.ndim == 4 else target.unsqueeze(0)
    mse = (images.double() - t.double()).pow(2).mean(dim=(1, 2, 3))  # (B,)
    edges = torch.tensor([float(g.num_enabled_conns) for g in genomes], dtype=torch.float64)
    return -mse.cpu() - float(edge_cost) * edges


def reinitialize_weights(template: Genome, rng: random.Random, cppn_cfg: CPPNConfig, genome_id: int) -> Genome:
    """Clone ``template`` with every weight and non-input bias redrawn (``init_weight_std``, ``init_bias_std``)."""
    g = template.clone(new_genome_id=genome_id, parent_ids=())
    for nid in sorted(g.nodes):
        node = g.nodes[nid]
        if node.kind != NodeKind.INPUT:
            node.bias = rng.gauss(0.0, cppn_cfg.init_bias_std)
    for innov in sorted(g.connections):
        g.connections[innov].weight = rng.gauss(0.0, cppn_cfg.init_weight_std)
    return g


def static_neat_config(neat_cfg: NEATConfig) -> NEATConfig:
    """NEAT configuration of the growth-off cells (Amendment 2): weight and bias mutation and connection toggling.

    Add-node, add-connection and activation mutation are off, so the node set and the connection set
    never change; toggling (at ``neat_cfg.toggle_conn_rate``, the hero rate 0.05) disables and re-enables
    existing connections, so the edge-count cost can act.
    """
    return dataclasses.replace(neat_cfg, add_conn_rate=0.0, add_node_rate=0.0, activation_mutate_rate=0.0)


def structure_signature(genome: Genome) -> tuple[Any, ...]:
    """Node ids with kinds and activations, and every stored connection (enabled or not).

    Unchanged under weight, bias and toggle mutation; any added node or connection changes it.
    """
    nodes = tuple(sorted((nid, int(n.kind), int(n.activation_id)) for nid, n in genome.nodes.items()))
    conns = tuple(sorted((k, c.in_id, c.out_id) for k, c in genome.connections.items()))
    return nodes, conns


@dataclass(frozen=True)
class NeatOperators:
    r"""Fitting operators of the fixed-target NEAT cells (Amendment 2).

    Every weight and every non-input bias is perturbed with probability ``perturb_prob`` by
    $N(0, \sigma^2)$, $\sigma$ = ``perturb_std``; no weight or bias is ever replaced; elitism ``elitism``.
    Activation mutation is 0 in static cells (:func:`static_neat_config`) and keeps the base rate in
    growth cells.
    """

    perturb_prob: float
    perturb_std: float
    elitism: int = 4

    def apply(self, base: NEATConfig) -> NEATConfig:
        return dataclasses.replace(
            base, weight_mutate_rate=float(self.perturb_prob), weight_mutate_power=float(self.perturb_std),
            weight_replace_rate=0.0, bias_mutate_rate=float(self.perturb_prob),
            bias_mutate_power=float(self.perturb_std), bias_replace_rate=0.0, elitism=int(self.elitism))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NeatOperators:
        return cls(float(d["perturb_prob"]), float(d["perturb_std"]), int(d.get("elitism", 4)))


TUNING_GRID: tuple[NeatOperators, ...] = tuple(NeatOperators(p, s) for p in (0.1, 0.3) for s in (0.05, 0.1))
TUNING_SEEDS = 2


def select_tuning_point(entries: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The grid point with the highest best-of-two PSNR; ties go to the smaller std, then the smaller probability.

    Each entry carries ``perturb_prob``, ``perturb_std`` and ``best_psnr``; a non-finite PSNR ranks last.
    """
    if not entries:
        raise ValueError("no tuning entries")

    def key(e: Mapping[str, Any]) -> tuple[float, float, float]:
        try:
            v = float(e["best_psnr"])
        except (TypeError, ValueError):
            v = math.nan
        return (-v if math.isfinite(v) else math.inf, float(e["perturb_std"]), float(e["perturb_prob"]))

    return min(entries, key=key)


def enforce_edge_cap(genome: Genome, cap: int, rng: random.Random, protect: Iterable[int] = ()) -> int:
    """Disable randomly chosen enabled connections (never those in ``protect``) until at most ``cap`` are enabled.

    Returns the number disabled. Used by growth-on NEAT (Amendment 2): the excess comes from
    add-connection, a re-enabling toggle, crossover, or a forced add-node at the cap.
    """
    keep = set(protect)
    n = 0
    while genome.num_enabled_conns > cap:
        cands = sorted(k for k, c in genome.connections.items() if c.enabled and k not in keep)
        if not cands:
            break
        genome.connections[rng.choice(cands)].enabled = False
        n += 1
    return n


def fit_quality(genome: Genome, renderer: CPPNRenderer, target: torch.Tensor) -> dict[str, float]:
    """``{"mse", "psnr", "r2"}`` of ``genome``'s render against ``target`` (same resolution)."""
    size = int(target.shape[-1])
    with torch.no_grad():
        img = renderer.render_batch([genome], render_size=size)
    mse = float((img.double() - target.double()).pow(2).mean().item())
    return {"mse": mse, "psnr": compute_image_psnr(img, target), "r2": compute_image_r2(img, target)}


# ---------------------------------------------------------------------------
# NEAT fixed-target runner
# ---------------------------------------------------------------------------


def neat_growth_generations(num_hidden: int, generations: int) -> list[int]:
    r"""Generations of the forced add-node events of scheduled NEAT growth (Amendment 1).

    $t_k = \min(G - 1, \lfloor k G / (H + 1) + \tfrac12 \rfloor)$ for $k = 1, \dots, H$ (rounding half up;
    the clamp to the last generation matters only for budgets shorter than $H + 1$ generations).
    """
    h, g = int(num_hidden), int(generations)
    if h < 0 or g < 1:
        raise ValueError(f"need num_hidden >= 0 and generations >= 1, got {h}, {g}")
    return [min(g - 1, int(math.floor(k * g / (h + 1) + 0.5))) for k in range(1, h + 1)]


def force_add_node(genome: Genome, tracker: InnovationTracker, rng: random.Random,
                   cppn_cfg: CPPNConfig) -> tuple[int, int] | None:
    """NEAT add-node on ``genome``: split a random enabled connection (any connection if none is enabled).

    The split connection is disabled and replaced by ``in -> new`` (weight 1) and ``new -> out`` (the
    old weight), as in :func:`efe_picbreeder.cppn.neat.mutate_genome`, with the generation's shared split
    innovations; a connection whose split node is already in the genome is not split again.
    Returns the innovation ids of the two new connections, or None when there is nothing to split.
    """
    from efe_picbreeder.cppn.activations import get_activation_ids
    from efe_picbreeder.cppn.genome import ConnGene, NodeGene

    def _splittable(conns: Iterable[Any]) -> list[Any]:
        return [c for c in conns if c.innovation_id not in tracker._gen_split_innovs
                or tracker._gen_split_innovs[c.innovation_id][0] not in genome.nodes]

    cands = _splittable(genome.enabled_connections()) or _splittable(genome.connections.values())
    if not cands:
        return None
    conn = rng.choice(sorted(cands, key=lambda c: c.innovation_id))
    conn.enabled = False
    nid, innov_in, innov_out = tracker.get_split_innovation(conn.innovation_id)
    genome.nodes[nid] = NodeGene(id=nid, kind=NodeKind.HIDDEN,
                                 activation_id=rng.choice(get_activation_ids(cppn_cfg.activations)), bias=0.0)
    genome.connections[innov_in] = ConnGene(conn.in_id, nid, 1.0, True, innov_in)
    genome.connections[innov_out] = ConnGene(nid, conn.out_id, conn.weight, True, innov_out)
    return innov_in, innov_out


def run_neat_fixed_target(
    target_img: torch.Tensor,
    template: Genome,
    renderer: CPPNRenderer,
    neat_cfg: NEATConfig,
    selection_cfg: SelectionConfig,
    *,
    growth: bool,
    edge_cost: float,
    generations: int,
    pop_size: int,
    num_parents: int,
    seed: int,
    operators: NeatOperators | None = None,
) -> tuple[Genome, dict[str, Any]]:
    r"""Evolve toward ``target_img`` with NEAT and the hero runs' selection; return the kept genome.

    ``operators`` (Amendment 2, chosen by the tuning run) replaces the weight and bias mutation and
    the elitism of ``neat_cfg``; ``None`` keeps ``neat_cfg`` as given.

    Growth on (scheduled, Amendment 1): the population starts from the inputs connected directly to
    the outputs (no hidden node), the stochastic add-node rate is 0, and at each generation of
    :func:`neat_growth_generations` every genome receives one forced add-node, so that after the last
    event every genome has exactly the target's $H$ hidden nodes. Crossover is capped at the scheduled
    node count, and a genome that lost a hidden node in crossover is topped up at the start of the next
    generation. Add-connection, toggle and activation mutation stay stochastic. Enabled connections are
    capped at the target's enabled-edge count (Amendment 2) by :func:`enforce_edge_cap`, applied to every
    offspring and after every forced insertion (the two new connections protected), so no evaluated
    genome exceeds it. The kept genome is the one with the highest fitness at or after the last
    insertion generation.

    Growth off: every genome has ``template``'s topology with weights and biases drawn afresh; weights
    and biases mutate and connections toggle (:func:`static_neat_config`), nothing else changes; the
    kept genome is the best of any generation. Selection is the hero runs' Boltzmann Gumbel-top-M on :func:`fixed_target_fitness`.
    """
    cppn_cfg = renderer.cfg
    rng = random.Random(int(seed))
    torch_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 101)
    n_io = cppn_cfg.num_inputs + cppn_cfg.num_outputs
    tracker = InnovationTracker(initial_node_id=n_io)
    sel_cfg = dataclasses.replace(selection_cfg, num_parents=int(num_parents))
    h_target = len(template.hidden_ids())
    schedule = neat_growth_generations(h_target, generations) if growth else []
    edge_cap = int(template.num_enabled_conns)
    base_cfg = operators.apply(neat_cfg) if operators is not None else neat_cfg
    if growth:
        ncfg = dataclasses.replace(base_cfg, add_node_rate=0.0, max_nodes=n_io)
        start_cfg = dataclasses.replace(cppn_cfg, init_hidden_nodes=0)
        population = [create_initial_genome(start_cfg, tracker, rng) for _ in range(pop_size)]
    else:
        ncfg = static_neat_config(base_cfg)
        tracker._next_node_id = max(template.nodes) + 1
        population = [reinitialize_weights(template, rng, cppn_cfg, tracker.next_genome_id()) for _ in range(pop_size)]
    speciator = Speciator(ncfg)
    size = int(target_img.shape[-1])
    keep_from = schedule[-1] if schedule else 0

    best: Genome | None = None
    best_fit = -math.inf
    history: list[dict[str, float]] = []
    hidden_trace: list[tuple[int, int, int]] = []  # (generation, min, max) hidden nodes, at each change
    scheduled = 0
    max_enabled_seen = 0
    log_every = max(1, generations // 15)
    for gen in range(int(generations)):
        if growth:
            due = sum(1 for t in schedule if t == gen)
            scheduled += due
            for g in population:
                new: list[int] = []
                for _ in range(due):
                    new.extend(force_add_node(g, tracker, rng, cppn_cfg) or ())
                while len(g.hidden_ids()) < scheduled:  # top up genomes that lost a hidden node in crossover
                    added = force_add_node(g, tracker, rng, cppn_cfg)
                    if added is None:
                        break
                    new.extend(added)
                enforce_edge_cap(g, edge_cap, rng, protect=new)
            counts = [len(g.hidden_ids()) for g in population]
            rec = (gen, min(counts), max(counts))
            if not hidden_trace or hidden_trace[-1][1:] != rec[1:]:
                hidden_trace.append(rec)
        max_enabled_seen = max(max_enabled_seen, max(g.num_enabled_conns for g in population))
        with torch.no_grad():
            images = renderer.render_batch(population, render_size=size)  # (B, 3, H, W)
        fitness = fixed_target_fitness(images, target_img, population, edge_cost)  # (B,)
        fitness = torch.nan_to_num(fitness, nan=-math.inf)  # a non-finite render is never selected
        i_best = int(torch.argmax(fitness).item())
        if gen >= keep_from and float(fitness[i_best]) > best_fit:
            best_fit = float(fitness[i_best])
            best = population[i_best].clone()
        if gen % log_every == 0 or gen == generations - 1:
            history.append({"gen": gen, "best_fitness": best_fit, "mean_fitness": float(fitness.mean())})
        sel = boltzmann_select(fitness, sel_cfg, generator=torch_gen)
        speciator.speciate(population, rng)
        if gen < generations - 1:
            gen_cfg = dataclasses.replace(ncfg, max_nodes=n_io + scheduled) if growth else ncfg
            population = reproduce_population(
                population=population, scores=fitness.tolist(), parent_indices=sel.parent_indices,
                pop_size=pop_size, neat_cfg=gen_cfg, cppn_cfg=cppn_cfg, tracker=tracker, rng=rng,
            )
            if growth:
                for g in population:
                    enforce_edge_cap(g, edge_cap, rng)
    assert best is not None
    fq = fit_quality(best, renderer, target_img)
    info = {
        **fq,
        "fitness": best_fit,
        "objective": -best_fit,
        "connection_cost": connection_cost(best, edge_cost),
        "num_enabled_conns": int(best.num_enabled_conns),
        "num_hidden_nodes": len(best.hidden_ids()),
        "target_hidden_nodes": h_target,
        "insertion_generations": schedule,
        "hidden_count_trace": [list(t) for t in hidden_trace],
        "edge_cap": edge_cap if growth else None,
        "max_enabled_conns_seen": int(max_enabled_seen),
        "operators": operators.to_dict() if operators is not None else None,
        "generations": int(generations),
        "pop_size": int(pop_size),
        "history": history,
    }
    return best, info


def load_object_genome(pt_path: Path, render_size: int = 112) -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    """An object genome of the Paper 1 object experiments, as ``run_object_ufr_showdown.load_phase11_object`` loads it.

    ``outputs/paper1/phase11_exaptation/bursts/<object>.pt`` (a trusted local result file, unpickled as the
    showdown script does): the final snapshot's genome with duplicate enabled edges merged
    (:func:`efe_picbreeder.diagnostics.selector_ufr.canonicalize_for_renderer`) and the burst's CPPN settings.
    """
    from efe_picbreeder.diagnostics.selector_ufr import canonicalize_for_renderer

    res = torch.load(Path(pt_path), map_location="cpu", weights_only=False)
    snap = res.final_snapshot
    genome = canonicalize_for_renderer(snap.genome)
    cfg = res.config
    cppn_cfg = CPPNConfig(render_size=int(render_size), color_mode=str(getattr(cfg, "color_mode", "hsv")),
                          activation_preset=str(getattr(cfg, "activation_preset", "default")),
                          radial_scale=float(getattr(cfg, "radial_scale", 1.0)),
                          activations=list(getattr(cfg, "activations", CPPNConfig().activations)))
    renderer = CPPNRenderer(cppn_cfg, device=torch.device("cpu"))
    meta = {"source_pt": Path(pt_path).as_posix(), "genome_id": int(genome.genome_id),
            "generation": int(snap.generation), "num_hidden_nodes": len(genome.hidden_ids()),
            "num_enabled_conns": int(genome.num_enabled_conns)}
    return genome, renderer, meta


# ---------------------------------------------------------------------------
# SGD runners (fixed architecture and function-preserving growth)
# ---------------------------------------------------------------------------


class _EdgeMask(nn.Module):
    """Parametrization ``w -> w * mask``: masked edges contribute nothing and receive zero gradient."""

    def __init__(self, mask: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mask", mask)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return w * self.mask


class GrowingCPPN(DifferentiableCPPN):
    r"""Exact-topology differentiable CPPN whose hidden nodes are switched on one at a time.

    The active node set $A_k$ is the inputs, the outputs and the first $k$ hidden nodes of
    ``order``; an edge is active when both endpoints are in $A_k$. Inactive edges are masked to
    zero. :meth:`insert_next` adds the next hidden node and sets the weights of its newly active
    outgoing edges to zero before unmasking them, so the rendered image is unchanged at the
    moment of insertion (function-preserving insertion); its incoming edges keep their random
    initial values. With every hidden node inserted the model equals :class:`DifferentiableCPPN`.
    """

    def __init__(self, genome: Genome, renderer: CPPNRenderer, order: Sequence[int] | None = None) -> None:
        super().__init__(genome, renderer)
        self.growth_order: list[int] = list(growth_order(genome) if order is None else order)
        if sorted(self.growth_order) != sorted(genome.hidden_ids()):
            raise ValueError("order must be a permutation of the genome's hidden node ids")
        self._active: set[int] = set(genome.input_ids()) | set(genome.output_ids())
        self.num_inserted: int = 0
        self._src_ids = [c.in_id for c in self.enabled_conns]
        self._dst_ids = [c.out_id for c in self.enabled_conns]
        parametrize.register_parametrization(self, "edge_weights", _EdgeMask(self._edge_mask()))

    def _edge_mask(self) -> torch.Tensor:
        vals = [1.0 if (s in self._active and d in self._active) else 0.0 for s, d in zip(self._src_ids, self._dst_ids)]
        return torch.tensor(vals, dtype=torch.float32, device=self.device)

    @property
    def raw_edge_weights(self) -> torch.Tensor:
        """The unmasked edge-weight parameter."""
        return self.parametrizations.edge_weights.original

    @property
    def fully_grown(self) -> bool:
        return self.num_inserted == len(self.growth_order)

    @torch.no_grad()
    def randomize_parameters(self, seed: int = 42, weight_std: float = 1.0, bias_std: float = 0.5) -> None:
        """Same draws as :meth:`DifferentiableCPPN.randomize_parameters`, written to the raw parameter."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        w = torch.randn(self.raw_edge_weights.shape, generator=gen, dtype=torch.float32) * weight_std
        b = torch.randn(self.node_biases.shape, generator=gen, dtype=torch.float32) * bias_std
        self.raw_edge_weights.copy_(w.to(self.device))
        self.node_biases.copy_(b.to(self.device))

    @torch.no_grad()
    def insert_next(self) -> int:
        """Insert the next hidden node (outgoing weights zeroed first); return its node id."""
        if self.fully_grown:
            raise RuntimeError("every hidden node is already inserted")
        nid = self.growth_order[self.num_inserted]
        self._active.add(nid)
        new_mask = self._edge_mask()
        old_mask = self.parametrizations.edge_weights[0].mask
        for idx, (s, d) in enumerate(zip(self._src_ids, self._dst_ids)):
            if s == nid and new_mask[idx] > 0.0 and old_mask[idx] == 0.0:
                self.raw_edge_weights[idx] = 0.0
        old_mask.copy_(new_mask)
        self.num_inserted += 1
        return nid


def run_sgd_fixed_target(
    target_img: torch.Tensor,
    template: Genome,
    renderer: CPPNRenderer,
    *,
    growth: bool,
    l1: float,
    steps: int,
    lr: float,
    seed: int,
    eta_min_ratio: float = 0.02,
    grad_clip: float = 5.0,
    weight_init_std: float = 1.0,
    bias_init_std: float = 0.5,
) -> tuple[Genome, dict[str, Any]]:
    r"""One Adam run (one initialization) on $\mathrm{MSE} + \lambda_1 \sum_e |w_e|$ at ``template``'s topology.

    Kumar twin schedule: Adam at ``lr`` with cosine decay to ``eta_min_ratio * lr`` over ``steps``,
    gradient-norm clipping at ``grad_clip``, no early stop, parameters restored to the step with the
    lowest objective. With ``growth`` the model starts with no hidden node and inserts them at
    :func:`growth_insertion_steps`; the best-objective snapshot is then taken only at the full
    topology. Returns the genome and its fit.
    """
    size = int(target_img.shape[-1])
    target = target_img.detach()
    model: DifferentiableCPPN
    if growth:
        model = GrowingCPPN(template, renderer)
    else:
        model = DifferentiableCPPN(template, renderer)
    model.randomize_parameters(seed=int(seed), weight_std=weight_init_std, bias_std=bias_init_std)
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * eta_min_ratio)
    insert_at = growth_insertion_steps(len(template.hidden_ids()), steps) if growth else []
    k = 0
    best_obj = math.inf
    best_state: list[torch.Tensor] | None = None
    history: list[float] = []
    log_every = max(1, steps // 30)
    for step in range(int(steps)):
        while growth and k < len(insert_at) and step >= insert_at[k]:
            assert isinstance(model, GrowingCPPN)
            model.insert_next()
            k += 1
        opt.zero_grad(set_to_none=True)
        pred = model(render_size=size)
        mse = F.mse_loss(pred, target)
        obj = mse + float(l1) * model.edge_weights.abs().sum() if l1 > 0.0 else mse
        obj_val = float(obj.item())
        at_full = (not growth) or model.fully_grown  # type: ignore[union-attr]
        if at_full and obj_val < best_obj:
            best_obj = obj_val
            best_state = [p.detach().clone() for p in params]
        if step % log_every == 0 or step == steps - 1:
            history.append(obj_val)
        obj.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
        opt.step()
        sched.step()
    if growth:
        assert isinstance(model, GrowingCPPN)
        while not model.fully_grown:  # only when steps < number of hidden nodes
            model.insert_next()
    if best_state is not None:
        with torch.no_grad():
            for p, v in zip(params, best_state):
                p.copy_(v)
    genome = model.to_genome(template)
    fq = fit_quality(genome, renderer, target)
    l1_sum = float(sum(abs(c.weight) for c in genome.connections.values() if c.enabled))
    info = {
        **fq,
        "objective": fq["mse"] + float(l1) * l1_sum,
        "l1_weight_sum": l1_sum,
        "steps": int(steps),
        "lr": float(lr),
        "growth_insertion_steps": insert_at,
        "num_hidden_nodes": len(template.hidden_ids()),
        "num_enabled_conns": int(genome.num_enabled_conns),
        "loss_history": history,
    }
    return genome, info


# ---------------------------------------------------------------------------
# Open-ended EFE cells
# ---------------------------------------------------------------------------


class EdgeCostObserver:
    r"""Observer wrapper whose selection score is $s_i - \lambda |E(g_i)|$ for the current population.

    ``population_fn`` returns the genomes in the order of the batch being scored (the runner scores
    ``self.population`` right after rendering it). Every other attribute is the wrapped observer's,
    so its posterior update, state and diagnostics are unchanged.
    """

    def __init__(self, base: Any, population_fn: Callable[[], Sequence[Genome]], coeff: float) -> None:
        self._base = base
        self._population_fn = population_fn
        self._coeff = float(coeff)

    def score(self, batch: Any) -> Any:
        scores = self._base.score(batch)
        edges = torch.tensor([float(g.num_enabled_conns) for g in self._population_fn()],
                             dtype=scores.score.dtype, device=scores.score.device)
        return dataclasses.replace(scores, score=scores.score - self._coeff * edges)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


def open_ended_config(
    seed: int,
    *,
    generations: int,
    pop_size: int,
    num_parents: int,
    runs_dir: Path,
    device: str = "cpu",
    config_path: Path = HERO_CONFIG_PATH,
) -> ExperimentConfig:
    """The Paper 1 hero configuration as ``scripts/run_ufr_forgetting.py`` ``ensure_evolved_run`` builds it."""
    cfg = load_config(config_path)
    cfg.evolution.seed = int(seed)
    cfg.evolution.generations = int(generations)
    cfg.evolution.pop_size = int(pop_size)
    cfg.evolution.device = str(device)
    cfg.selection.num_parents = int(num_parents)
    cfg.cppn.render_size = 112
    cfg.cppn.color_mode = "hsv"
    cfg.diagnostics.output_dir = str(runs_dir)
    cfg.diagnostics.exp_name = "full_rff_blr_hsv"
    cfg.diagnostics.grid_interval = 50
    cfg.diagnostics.checkpoint_interval = int(generations)
    return cfg


def load_lineage_winner(run_dir: Path, ckpt_name: str, device: torch.device | str = "cpu") -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    """Winner of a run as ``load_winner_from_run`` (``scripts/run_ufr_forgetting.py``) chooses it.

    The highest ``bald_score`` among the lineage entries of the checkpoint's generation, looked up
    in the checkpoint population; no ``population[0]`` fallback. Paths may lie outside the checkout.
    """
    from efe_picbreeder.diagnostics.logger import safe_load_checkpoint

    ckpt_path = Path(run_dir) / "checkpoints" / ckpt_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
    ckpt = safe_load_checkpoint(ckpt_path, map_location="cpu")
    population: list[Genome] = ckpt.get("population", [])
    if not population:
        raise ValueError(f"Checkpoint has an empty population: {ckpt_path}")
    raw = ckpt.get("config", {}).get("cppn", {}) if isinstance(ckpt, dict) else {}
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    cppn_cfg = CPPNConfig(**{k: v for k, v in (raw if isinstance(raw, dict) else {}).items() if k in valid})
    renderer = CPPNRenderer(cppn_cfg, device=torch.device(device))
    lineage_path = Path(run_dir) / "lineage.json"
    winner: Genome | None = None
    score = math.nan
    gen = int(ckpt.get("generation", -1))
    if lineage_path.exists():
        lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
        if lineage:
            entries = [e for e in lineage if int(e["gen"]) == gen] if gen >= 0 else []
            if not entries:
                g_max = max(int(e["gen"]) for e in lineage)
                entries = [e for e in lineage if int(e["gen"]) == g_max]
            top = max(entries, key=lambda e: float(e.get("bald_score", 0.0)))
            score = float(top.get("bald_score", 0.0))
            winner = next((g for g in population if g.genome_id == int(top["genome_id"])), None)
    if winner is None:
        raise RuntimeError(f"Could not identify the lineage winner for {ckpt_path}; refusing to substitute population[0].")
    meta = {
        "run_dir": Path(run_dir).as_posix(),
        "checkpoint": ckpt_path.as_posix(),
        "generation": gen,
        "genome_id": int(winner.genome_id),
        "bald_score": score,
        "color_mode": cppn_cfg.color_mode,
        "render_size": cppn_cfg.render_size,
        "num_nodes": winner.num_nodes,
        "num_hidden_nodes": len(winner.hidden_ids()),
        "num_enabled_conns": winner.num_enabled_conns,
    }
    return winner, renderer, meta


def run_open_ended_efe(
    seed: int,
    run_dir: Path,
    encoder: Any,
    *,
    generations: int,
    pop_size: int,
    num_parents: int,
    edge_cost: float,
    device: str = "cpu",
    config_path: Path = HERO_CONFIG_PATH,
) -> tuple[Genome, CPPNRenderer, dict[str, Any]]:
    """Run the Paper 1 EFE selector (edge cost on when ``edge_cost > 0``) and return its lineage winner."""
    from efe_picbreeder.engine import EvolutionRunner

    cfg = open_ended_config(seed, generations=generations, pop_size=pop_size, num_parents=num_parents,
                            runs_dir=Path(run_dir).parent, device=device, config_path=config_path)
    runner = EvolutionRunner(cfg, encoder=encoder, run_dir=run_dir)
    if edge_cost > 0.0:
        runner.observer = EdgeCostObserver(runner.observer, lambda: runner.population, edge_cost)  # type: ignore[assignment]
    runner.run(verbose=False)
    return load_lineage_winner(Path(run_dir), f"gen_{int(generations) - 1:04d}.pt", device)


# ---------------------------------------------------------------------------
# Metrics on a final network
# ---------------------------------------------------------------------------

METRIC_PROTOCOL: dict[str, Any] = {
    "corr_threshold": 0.98,
    "num_column_sweeps": 16,
    "sweep_delta_max": 1.5,
    "sweep_steps": 17,
    "forget_steps": 150,
    "forget_lr": 3e-3,
    "mask_type": "right_half",
    "edit_type": "warm_shift",
    "column_sweep_seed": "1000 + image seed (as run_kumar_alignment.py)",
}


def network_metrics(
    genome: Genome,
    renderer: CPPNRenderer,
    encoder: Any,
    *,
    target_img: torch.Tensor,
    image_seed: int,
) -> dict[str, Any]:
    """Primary and secondary metrics of one final network, with the ``run_kumar_alignment.py`` primitives.

    The genome is layerized (:class:`LayerizedCPPN`, lossless port), then: novel-map fraction and PCA
    symmetry energy (``pca_active_hidden_sym_energy``) from :func:`extract_layer_maps_and_pca`;
    mean path straightness and mid-sweep jitter from :func:`run_layer_column_sweeps` (16 sweeps,
    17 steps in [-1.5, 1.5], specs seeded with ``1000 + image_seed``), over all sweeps as registered and, for
    description, over the sweeps that move the picture, with their number; held-out MSE and DINOv2 drift
    from :func:`run_layerized_masked_forgetting` (right half, warm shift, 150 Adam steps at 3e-3);
    PSNR and R^2 of the render against ``target_img``.
    """
    from efe_picbreeder.diagnostics.layerize import (
        LayerizedCPPN,
        extract_layer_maps_and_pca,
        run_layer_column_sweeps,
        run_layerized_masked_forgetting,
        sample_layer_column_specs,
    )

    p = METRIC_PROTOCOL
    size = int(target_img.shape[-1])
    oracle = LayerizedCPPN(genome, renderer)
    max_diff = oracle.verify_equivalence(genome, render_size=size, atol=1e-4, strict=False)
    maps = extract_layer_maps_and_pca(oracle, renderer, render_size=size, corr_threshold=p["corr_threshold"])
    specs = sample_layer_column_specs(oracle.layer_widths, num_sweeps=p["num_column_sweeps"], seed=1000 + int(image_seed))
    deltas = torch.linspace(-p["sweep_delta_max"], p["sweep_delta_max"], steps=p["sweep_steps"])
    cols = run_layer_column_sweeps(model=oracle, renderer=renderer, encoder=encoder, num_sweeps=p["num_column_sweeps"],
                                   deltas=deltas, render_size=size, seed=1000 + int(image_seed), specs=specs)
    fg = run_layerized_masked_forgetting(model=oracle, renderer=renderer, encoder=encoder, mask_type=p["mask_type"],
                                         edit_type=p["edit_type"], steps=p["forget_steps"], lr=p["forget_lr"],
                                         render_size=size)
    fq = fit_quality(genome, renderer, target_img)
    return {
        "novel_map_fraction": float(maps.novel_map_fraction),
        "pca_symmetry_energy": float(maps.pca_active_hidden_sym_energy),
        "sweep_straightness": float(cols.mean_path_straightness),
        "sweep_jitter": float(cols.mean_mid_sweep_jitter),
        "active_sweep_straightness": float(cols.active_mean_path_straightness),
        "active_sweep_jitter": float(cols.active_mean_mid_sweep_jitter),
        "num_active_sweeps": int(cols.num_active_sweeps),
        "forget_held_out_mse": float(fg.held_out_mse),
        "forget_dinov2_drift": float(fg.dinov2_cosine_drift),
        "psnr": float(fq["psnr"]),
        "r2": float(fq["r2"]),
        "mse": float(fq["mse"]),
        "num_novel_maps": int(maps.num_novel_maps),
        "total_hidden_neurons": int(maps.total_hidden_neurons),
        "layer_widths": list(oracle.layer_widths),
        "layerization_max_abs_diff": float(max_diff),
        "num_hidden_nodes": len(genome.hidden_ids()),
        "num_enabled_conns": int(genome.num_enabled_conns),
        "maps_pca": maps.to_dict(),
        "column_sweeps": {k: v for k, v in cols.to_dict().items() if k != "per_sweep"},
        "masked_forgetting": {k: v for k, v in fg.to_dict().items() if k != "loss_history"},
    }


# ---------------------------------------------------------------------------
# Units of work, provenance and resume
# ---------------------------------------------------------------------------


def unit_seed(kind: str, image_seed: int, rep: int) -> int:
    r"""Random seed of one run: NEAT $s + 100003 (r + 1)$, SGD $s + 997 r$, open-ended EFE $s$.

    The same seed is shared by the cells of one optimizer (common random numbers across growth and
    cost), and the open-ended seed is the hero's own seed (pairing by seed index).
    """
    if kind == "neat_fixed":
        return int(image_seed) + 100003 * (int(rep) + 1)
    if kind == "sgd":
        return int(image_seed) + 997 * int(rep)
    if kind == "efe_open":
        return int(image_seed)
    raise ValueError(f"unknown unit kind {kind!r}")


def unit_kind(cell: CellSpec) -> str:
    if cell.objective == "open_ended_efe":
        return "efe_open" if cell.cost else "hero"
    return "neat_fixed" if cell.optimizer == "neat" else "sgd"


def unit_reps(cell: CellSpec, budget: FactorialBudget) -> int:
    kind = unit_kind(cell)
    return budget.neat_seeds if kind == "neat_fixed" else budget.sgd_inits if kind == "sgd" else 1


def unit_path(out_dir: Path, cell: str, image_seed: int, rep: int) -> Path:
    return Path(out_dir) / "units" / cell / f"image{int(image_seed)}_rep{int(rep)}.json"


def run_record_path(out_dir: Path, cell: str, image_seed: int) -> Path:
    return Path(out_dir) / "runs" / cell / f"image{int(image_seed)}.json"


def unit_provenance(unit: Mapping[str, Any], *, repo_root: Path | None = REPO_ROOT, commit: str | None = None) -> dict[str, Any]:
    """Provenance (config hash plus git commit) of a unit; everything that determines its result."""
    cfg = {k: v for k, v in unit.items() if k not in ("out_path", "run_dir", "record_extra", "provenance")}
    cfg["protocol_version"] = PROTOCOL_VERSION
    return build_provenance(cfg, repo_root=repo_root if commit is None else None, commit=commit)


def read_unit_result(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def unit_is_current(path: Path, provenance: Mapping[str, Any]) -> bool:
    """True when the result stored at ``path`` carries the same provenance hash."""
    data = read_unit_result(path)
    return bool(data and data.get("provenance", {}).get("sha256") == provenance.get("sha256"))


def pending_units(
    units: Sequence[Mapping[str, Any]],
    *,
    resume: bool,
    repo_root: Path | None = REPO_ROOT,
    commit: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split ``units`` (each with ``out_path``) into ``(to_run, reused)``.

    With ``resume`` a unit whose stored result has a matching provenance hash is reused; any other
    unit (missing, or fingerprinted on another config or commit) runs. Without ``resume`` all run.
    Each returned unit carries its ``provenance``.
    """
    to_run: list[dict[str, Any]] = []
    reused: list[dict[str, Any]] = []
    for u in units:
        prov = unit_provenance(u, repo_root=repo_root, commit=commit)
        item = {**u, "provenance": prov}
        if resume and unit_is_current(Path(u["out_path"]), prov):
            reused.append(item)
        else:
            to_run.append(item)
    return to_run, reused


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2), encoding="utf-8")
    tmp.replace(path)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return _jsonable(obj.item())
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


# Worker-side encoder (one per process, loaded on first use).
_ENCODER: Any = None
_ENCODER_FACTORY: Callable[[], Any] | None = None


def set_encoder_factory(factory: Callable[[], Any] | None) -> None:
    """Replace the DINOv2 encoder used by metric and open-ended units (tests use a pixel encoder)."""
    global _ENCODER, _ENCODER_FACTORY
    _ENCODER_FACTORY = factory
    _ENCODER = None


def _encoder() -> Any:
    global _ENCODER
    if _ENCODER is None:
        if _ENCODER_FACTORY is not None:
            _ENCODER = _ENCODER_FACTORY()
        else:
            from efe_picbreeder.encoder.dinov2 import DINOv2Encoder

            _ENCODER = DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", pooling="cls")
    return _ENCODER


def init_worker(threads: int) -> None:
    """Process-pool initializer: pin torch's intra-op threads."""
    import os

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = str(int(threads))
    torch.set_num_threads(int(threads))


def _renderer_from_dict(cppn: Mapping[str, Any]) -> CPPNRenderer:
    valid = {f.name for f in dataclasses.fields(CPPNConfig)}
    return CPPNRenderer(CPPNConfig(**{k: v for k, v in cppn.items() if k in valid}), device=torch.device("cpu"))


def execute_unit(unit: Mapping[str, Any]) -> dict[str, Any]:
    """Run one unit (``neat_fixed``, ``sgd``, ``efe_open`` or ``metrics``), write its JSON, return it."""
    t0 = time.perf_counter()
    kind = unit["kind"]
    renderer = _renderer_from_dict(unit["cppn"])
    target_genome = Genome.from_dict(unit["target_genome"])
    size = int(unit["render_size"])
    with torch.no_grad():
        target_img = renderer.render_batch([target_genome], render_size=size).detach()
    budget = unit.get("budget", {})
    result: dict[str, Any]
    if kind == "neat_fixed":
        cfg = load_config(HERO_CONFIG_PATH)
        template = Genome.from_dict(unit["template_genome"])
        genome, info = run_neat_fixed_target(
            target_img, template, renderer, cfg.neat, cfg.selection, growth=bool(unit["growth"]),
            edge_cost=float(unit["edge_cost"]), generations=int(budget["neat_generations"]),
            pop_size=int(budget["pop_size"]), num_parents=int(budget["num_parents"]), seed=int(unit["seed"]),
            operators=NeatOperators.from_dict(unit["operators"]) if unit.get("operators") else None,
        )
        result = {"genome": genome.to_dict(), "info": info}
    elif kind == "sgd":
        template = Genome.from_dict(unit["template_genome"])
        genome, info = run_sgd_fixed_target(
            target_img, template, renderer, growth=bool(unit["growth"]), l1=float(unit["l1"]),
            steps=int(budget["sgd_steps"]), lr=float(budget["sgd_lr"]), seed=int(unit["seed"]),
            eta_min_ratio=float(budget["sgd_eta_min_ratio"]), grad_clip=float(budget["sgd_grad_clip"]),
            weight_init_std=float(budget["weight_init_std"]), bias_init_std=float(budget["bias_init_std"]),
        )
        result = {"genome": genome.to_dict(), "info": info}
    elif kind == "efe_open":
        genome, eff_renderer, meta = run_open_ended_efe(
            int(unit["seed"]), Path(unit["run_dir"]), _encoder(), generations=int(budget["generations"]),
            pop_size=int(budget["pop_size"]), num_parents=int(budget["num_parents"]), edge_cost=float(unit["edge_cost"]),
        )
        fq = fit_quality(genome, eff_renderer, target_img)
        result = {"genome": genome.to_dict(), "cppn": dataclasses.asdict(eff_renderer.cfg),
                  "info": {**fq, "objective": math.nan, "winner_meta": meta,
                           "num_enabled_conns": int(genome.num_enabled_conns),
                           "num_hidden_nodes": len(genome.hidden_ids())}}
    elif kind == "metrics":
        genome = Genome.from_dict(unit["genome"])
        net_renderer = _renderer_from_dict(unit.get("genome_cppn") or unit["cppn"])
        result = {"metrics": network_metrics(genome, net_renderer, _encoder(), target_img=target_img,
                                             image_seed=int(unit["image_seed"]))}
    else:
        raise ValueError(f"unknown unit kind {kind!r}")
    payload = {
        "provenance": unit["provenance"],
        "cell": unit["cell"],
        "image_seed": int(unit["image_seed"]),
        "rep": int(unit.get("rep", 0)),
        "kind": kind,
        "wall_s": float(time.perf_counter() - t0),
        **dict(unit.get("record_extra") or {}),
        **result,
    }
    write_json_atomic(Path(unit["out_path"]), payload)
    return payload


def select_best_rep(results: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The rep with the lowest objective (the cell's own loss: MSE plus the cost term); ties to the lowest rep."""
    if not results:
        raise ValueError("no results")

    def key(r: Mapping[str, Any]) -> tuple[float, int]:
        obj = r.get("info", {}).get("objective")
        val = float(obj) if obj is not None and math.isfinite(float(obj)) else math.inf
        return val, int(r.get("rep", 0))

    return min(results, key=key)


# ---------------------------------------------------------------------------
# Fit filter and analysis
# ---------------------------------------------------------------------------


def passes_fit_filter(psnr: float | None, r2: float | None, bar_db: float | None = None) -> bool:
    """Fit filter. ``bar_db=None``: the rule this design registered (R^2 at least 0.99, PSNR at least 38 dB).

    With ``bar_db`` (Amendment 1, the pilot's bar $B$): PSNR at least ``bar_db``; R^2 is reported, not filtered.
    """
    if bar_db is None:
        return twin_meets_parity(r2, psnr, r2_min=REGISTERED_R2_MIN, psnr_min=REGISTERED_PSNR_MIN)
    try:
        v = float(psnr)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(v) and v >= float(bar_db))


PILOT_BAR_MIN_DB = 30.0
PILOT_BAR_CAP_DB = 38.0
PILOT_FALLBACK_RESOLUTION = 32


def pilot_bar_rule(kept_psnr: Mapping[str, Mapping[str, float]], resolution: int) -> dict[str, Any]:
    r"""The Amendment 1 bar $B = \min(38, \lfloor \min_c \operatorname{median}_i \mathrm{PSNR}_{c,i} \rfloor)$.

    ``kept_psnr[cell][image]`` is the PSNR of the network each fixed-target cell keeps (best of three by
    the registered rule). Verdict: ``"use_bar"`` when $B \ge 30$; otherwise ``"fallback_32px"`` at any
    resolution other than 32, and ``"not_comparable"`` at 32.
    """
    medians: dict[str, float] = {}
    for cell, per in kept_psnr.items():
        vals = [float(v) for v in per.values() if v is not None and math.isfinite(float(v))]
        medians[cell] = float(np.median(vals)) if vals else -math.inf
    if not medians:
        raise ValueError("no pilot cells")
    worst = min(medians, key=lambda c: medians[c])
    raw = medians[worst]
    bar = min(PILOT_BAR_CAP_DB, float(math.floor(raw))) if math.isfinite(raw) else -math.inf
    if bar >= PILOT_BAR_MIN_DB:
        verdict = "use_bar"
    elif int(resolution) != PILOT_FALLBACK_RESOLUTION:
        verdict = "fallback_32px"
    else:
        verdict = "not_comparable"
    return {"bar_db": bar, "verdict": verdict, "cell_medians_db": medians, "limiting_cell": worst,
            "resolution": int(resolution),
            "rule": "B = min(38, floor(min over cells of the median over images of the kept network's PSNR)); "
                    "use_bar if B >= 30, else fall back to 32 px, else not comparable"}


def cell_filter_summary(cell: str, cell_records: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    r"""Counts of the fit filter for one cell and the "not comparable" flag.

    A cell is not comparable when more than half of its networks fail the filter
    ($2 n_{\mathrm{excluded}} > n$). Open-ended cells are never filtered.
    """
    spec = CELLS_BY_NAME.get(cell)
    applies = spec.fit_filter_applies if spec is not None else True
    n = len(cell_records)
    excluded = sorted(k for k, r in cell_records.items() if applies and not bool(r.get("fit_ok", False)))
    return {
        "n": n,
        "filter_applies": bool(applies),
        "n_excluded": len(excluded),
        "excluded_images": excluded,
        "not_comparable": bool(applies and n > 0 and 2 * len(excluded) > n),
    }


def _metric_value(rec: Mapping[str, Any], metric: str) -> float:
    v = rec.get("metrics", {}).get(metric)
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def compare_cells(
    records: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cell_a: str,
    cell_b: str,
    metric: str,
) -> dict[str, Any]:
    r"""Paired comparison of ``cell_a`` minus ``cell_b`` on ``metric`` over images where both pass the filter.

    Reports :func:`efe_picbreeder.stats.paired_comparison` (exact two-sided sign-flip p, 95% paired
    t interval) plus the 90% interval used by the equivalence rule. ``status`` is ``"ok"``,
    ``"not_comparable"`` (either cell fails the more-than-half rule) or ``"insufficient"`` (fewer than
    two paired images).
    """
    hib = METRIC_DIRECTIONS.get(metric, False)
    ra, rb = records.get(cell_a, {}), records.get(cell_b, {})
    fa, fb = cell_filter_summary(cell_a, ra), cell_filter_summary(cell_b, rb)
    out: dict[str, Any] = {"cell_a": cell_a, "cell_b": cell_b, "metric": metric, "diff": "a - b",
                           "higher_is_better": hib}
    keep: list[str] = []
    for img in sorted(set(ra) & set(rb), key=lambda s: (len(s), s)):
        ok_a = (not fa["filter_applies"]) or bool(ra[img].get("fit_ok", False))
        ok_b = (not fb["filter_applies"]) or bool(rb[img].get("fit_ok", False))
        if ok_a and ok_b and math.isfinite(_metric_value(ra[img], metric)) and math.isfinite(_metric_value(rb[img], metric)):
            keep.append(img)
    out["images"] = keep
    out["n"] = len(keep)
    if fa["not_comparable"] or fb["not_comparable"]:
        out["status"] = "not_comparable"
        out["not_comparable_cells"] = [c for c, f in ((cell_a, fa), (cell_b, fb)) if f["not_comparable"]]
        return out
    if len(keep) < 2:
        out["status"] = "insufficient"
        return out
    va = np.array([_metric_value(ra[i], metric) for i in keep])
    vb = np.array([_metric_value(rb[i], metric) for i in keep])
    cmp = paired_comparison(va, vb, higher_is_better=hib, confidence=CI_CONFIDENCE)
    lo90, hi90 = paired_t_interval(va - vb, confidence=EQUIVALENCE_CONFIDENCE)
    out.update(cmp)
    out.update({"status": "ok", "ci90_low": lo90, "ci90_high": hi90, "a_better": bool(
        (cmp["mean_diff"] > 0) if hib else (cmp["mean_diff"] < 0))})
    return out


def equivalence_within(cmp: Mapping[str, Any], margin: float) -> bool:
    """True when the comparison is valid and its 90% paired t interval lies in ``[-margin, margin]``."""
    if cmp.get("status") != "ok" or not math.isfinite(float(margin)):
        return False
    lo, hi = float(cmp["ci90_low"]), float(cmp["ci90_high"])
    return bool(math.isfinite(lo) and math.isfinite(hi) and -margin <= lo and hi <= margin)


def equivalence_test(
    records: Mapping[str, Mapping[str, Mapping[str, Any]]],
    cell_a: str,
    cell_b: str,
    *,
    nmf_margin: float = NMF_MARGIN,
    pca_margin_rel: float = PCA_MARGIN_REL,
) -> dict[str, Any]:
    r"""Equivalence of ``cell_a`` and ``cell_b`` on both primary metrics (``cell_b`` is the NEAT cell).

    Margins: ``nmf_margin`` in novel-map fraction and ``pca_margin_rel`` times the mean PCA symmetry
    energy of ``cell_b`` over the paired images. Supported when both 90% intervals of $a - b$ lie
    within their margins. Holm-adjusted two-sided p-values of the two comparisons are reported.
    """
    comps = {m: compare_cells(records, cell_a, cell_b, m) for m in PRIMARY_METRICS}
    pca = comps["pca_symmetry_energy"]
    margins = {
        "novel_map_fraction": float(nmf_margin),
        "pca_symmetry_energy": float(pca_margin_rel) * float(pca["mean_b"]) if pca.get("status") == "ok" else math.nan,
    }
    within = {m: equivalence_within(comps[m], margins[m]) for m in PRIMARY_METRICS}
    pvals = {m: float(c["p_two_sided"]) for m, c in comps.items() if c.get("status") == "ok"}
    holm = holm_adjust(pvals)
    for m, c in comps.items():
        c["margin"] = margins[m]
        c["within_margin"] = within[m]
        c["p_holm"] = holm.get(m, math.nan)
    return {"cell_a": cell_a, "cell_b": cell_b, "comparisons": comps, "margins": margins,
            "supported": bool(all(within.values())), "confidence": EQUIVALENCE_CONFIDENCE}


def analyze_h1(records: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """H1: SGD + growth + connection cost equivalent to the NEAT cell on both primary metrics."""
    res = equivalence_test(records, H1_SGD_CELL, REFERENCE_NEAT_CELL)
    res["hypothesis"] = "H1"
    return res


def analyze_h2(records: Mapping[str, Mapping[str, Mapping[str, Any]]], *, alpha: float = H2_ALPHA) -> dict[str, Any]:
    """H2: the NEAT cell better (lower) than every SGD cell on both primary metrics, Holm-adjusted p <= alpha."""
    comps: dict[str, dict[str, Any]] = {}
    for sgd in SGD_CELLS:
        for m in PRIMARY_METRICS:
            comps[f"{sgd}:{m}"] = compare_cells(records, REFERENCE_NEAT_CELL, sgd, m)
    pvals = {k: float(c["p_two_sided"]) for k, c in comps.items() if c.get("status") == "ok"}
    holm = holm_adjust(pvals)
    all_ok = len(pvals) == len(comps)
    for k, c in comps.items():
        c["p_holm"] = holm.get(k, math.nan)
        c["neat_better_significant"] = bool(c.get("status") == "ok" and c.get("a_better") and holm.get(k, 1.0) <= alpha)
    supported = all_ok and all(c["neat_better_significant"] for c in comps.values())
    return {"hypothesis": "H2", "reference": REFERENCE_NEAT_CELL, "alpha": alpha, "family_size": len(comps),
            "comparisons": comps, "all_comparable": all_ok, "supported": bool(supported)}


def analyze_h3(records: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """H3: NEAT open-ended (cost off) equivalent to NEAT fixed-target (growth on, cost off)."""
    res = equivalence_test(records, OPEN_NOCOST_CELL, REFERENCE_NEAT_CELL)
    res["hypothesis"] = "H3"
    return res


def h1_h2_verdict(h1: Mapping[str, Any], h2: Mapping[str, Any], n_images: int) -> str:
    """The registered decision: "H1 supported", "H2 supported" or "neither" (inconclusive)."""
    if h1.get("supported") and h2.get("supported"):
        return "both criteria met (the pre-registration treats H1 and H2 as exclusive; report both)"
    if h1.get("supported"):
        return "H1 supported"
    if h2.get("supported"):
        return "H2 supported"
    return f"neither (inconclusive at n = {n_images})"


def factorial_contrasts(records: Mapping[str, Mapping[str, Mapping[str, Any]]], optimizer: str) -> dict[str, Any]:
    r"""Within-optimizer 2 x 2 contrasts on every metric, paired by image.

    With $y_{gc}$ the metric of growth level $g$ and cost level $c$ on one image, the growth main
    effect is $\tfrac12[(y_{11} - y_{01}) + (y_{10} - y_{00})]$, the cost main effect
    $\tfrac12[(y_{11} - y_{10}) + (y_{01} - y_{00})]$, and the interaction
    $(y_{11} - y_{01}) - (y_{10} - y_{00})$, over images where all four cells pass the filter.
    """
    names = {(g, c): CellSpec(_cell_name(optimizer, g, c, "fixed_target"), optimizer, g, c, "fixed_target").name
             for g in GROWTH_LEVELS for c in (False, True)}
    summaries = {n: cell_filter_summary(n, records.get(n, {})) for n in names.values()}
    bad = [n for n, s in summaries.items() if s["not_comparable"]]
    out: dict[str, Any] = {"optimizer": optimizer, "cells": {f"{g}_{'cost' if c else 'nocost'}": n for (g, c), n in names.items()}}
    if bad:
        out["status"] = "not_comparable"
        out["not_comparable_cells"] = bad
        return out
    imgs = set.intersection(*(set(records.get(n, {})) for n in names.values())) if names else set()
    imgs = {i for i in imgs if all(bool(records[n][i].get("fit_ok", False)) for n in names.values())}
    out["images"] = sorted(imgs, key=lambda s: (len(s), s))
    effects: dict[str, Any] = {}
    for m in METRIC_DIRECTIONS:
        rows = []
        for i in out["images"]:
            y = {k: _metric_value(records[n][i], m) for k, n in names.items()}
            if all(math.isfinite(v) for v in y.values()):
                rows.append(y)
        per = {
            "growth": [0.5 * ((r[("incremental", True)] - r[("fixed", True)]) + (r[("incremental", False)] - r[("fixed", False)])) for r in rows],
            "cost": [0.5 * ((r[("incremental", True)] - r[("incremental", False)]) + (r[("fixed", True)] - r[("fixed", False)])) for r in rows],
            "interaction": [(r[("incremental", True)] - r[("fixed", True)]) - (r[("incremental", False)] - r[("fixed", False)]) for r in rows],
        }
        effects[m] = {k: _one_sample(v) for k, v in per.items()}
    out["effects"] = effects
    out["status"] = "ok"
    return out


def _one_sample(values: Sequence[float]) -> dict[str, Any]:
    """Mean contrast with its exact sign-flip p and 95% t interval (``n`` may be too small)."""
    v = [float(x) for x in values]
    if not v:
        return {"n": 0}
    t = exact_sign_flip_test(v)
    lo, hi = paired_t_interval(v, confidence=CI_CONFIDENCE)
    return {"n": len(v), "mean": t["mean_diff"], "p_two_sided": t["p_two_sided"], "ci_low": lo, "ci_high": hi}


# ---------------------------------------------------------------------------
# H4: fit gap against novel-map fraction
# ---------------------------------------------------------------------------


def spearman_permutation_test(
    x: Sequence[float],
    y: Sequence[float],
    *,
    num_permutations: int = H4_NUM_PERMUTATIONS,
    seed: int = H4_PERMUTATION_SEED,
) -> dict[str, Any]:
    r"""Spearman $\rho$ of ``x`` and ``y`` with permutation p-values.

    $\rho$ is the Pearson correlation of the average ranks. The null distribution permutes ``y``:
    exactly over all $n!$ orders when $n! \le$ ``num_permutations``, else by Monte Carlo with
    $p = (1 + \#\{\rho^* \text{ as extreme}\}) / (1 + B)$. Returns the two-sided p and both one-sided
    ones (``p_less``: $\rho^* \le \rho$).
    """
    from scipy.stats import rankdata

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if xa.shape != ya.shape or xa.ndim != 1:
        raise ValueError("x and y must be 1-D and of equal length")
    n = int(xa.size)
    if n < 3 or not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError("need at least 3 finite pairs")
    rx = rankdata(xa)
    ry = rankdata(ya)
    rx = (rx - rx.mean()) / (np.linalg.norm(rx - rx.mean()) or 1.0)
    ryc = ry - ry.mean()
    ry_n = ryc / (np.linalg.norm(ryc) or 1.0)
    rho = float(rx @ ry_n)
    tol = 1e-12
    if math.factorial(n) <= num_permutations:
        perms = np.array(list(itertools.permutations(range(n))), dtype=np.int64)
        null = ry_n[perms] @ rx
        exact = True
        p_two = float(np.mean(np.abs(null) >= abs(rho) - tol))
        p_less = float(np.mean(null <= rho + tol))
        p_greater = float(np.mean(null >= rho - tol))
        b = int(perms.shape[0])
    else:
        rng = np.random.default_rng(int(seed))
        cnt_two = cnt_less = cnt_greater = 0
        done = 0
        chunk = 20_000
        while done < num_permutations:
            m = min(chunk, num_permutations - done)
            idx = rng.permuted(np.tile(np.arange(n), (m, 1)), axis=1)
            null = ry_n[idx] @ rx
            cnt_two += int(np.count_nonzero(np.abs(null) >= abs(rho) - tol))
            cnt_less += int(np.count_nonzero(null <= rho + tol))
            cnt_greater += int(np.count_nonzero(null >= rho - tol))
            done += m
        exact = False
        b = int(num_permutations)
        p_two = (1 + cnt_two) / (1 + b)
        p_less = (1 + cnt_less) / (1 + b)
        p_greater = (1 + cnt_greater) / (1 + b)
    return {"n": n, "rho": rho, "p_two_sided": p_two, "p_less": p_less, "p_greater": p_greater,
            "exact": exact, "num_permutations": b}


@dataclass(frozen=True)
class H4Source:
    """A summary that carries both a ``fit_gap`` block and per-genome novel-map fractions."""

    group: str
    path: str
    family: str = "layerized_sgd"
    nmf_condition: str = "layerized_efe"


def h4_points_from_summary(summary: Mapping[str, Any], source: H4Source) -> list[dict[str, Any]]:
    r"""Genomes of one summary with fit gap $100\,\mathrm{dB} - \mathrm{PSNR}_{\mathrm{twin}}$ and novel-map fraction."""
    per = summary.get("per_seed") or summary.get("per_object") or {}
    fg = (summary.get("fit_gap") or {}).get("per_genome") or {}
    pts: list[dict[str, Any]] = []
    for label, entry in fg.items():
        fam = entry.get(source.family) if isinstance(entry, Mapping) else None
        psnr = fam.get("best_psnr") if isinstance(fam, Mapping) else None
        rec = per.get(label) or per.get(str(label))
        nmf = None
        if isinstance(rec, Mapping):
            nmf = ((rec.get(source.nmf_condition) or {}).get("maps_pca") or {}).get("novel_map_fraction")
        try:
            psnr_f, nmf_f = float(psnr), float(nmf)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isfinite(psnr_f) and math.isfinite(nmf_f):
            pts.append({"group": source.group, "label": str(label), "twin_psnr": psnr_f,
                        "fit_gap_db": FIT_GAP_REFERENCE_DB - psnr_f, "novel_map_fraction": nmf_f})
    return pts


def gather_h4_points(
    sources: Sequence[H4Source],
    *,
    root: Path,
    dedupe_groups: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Points from every available source and the list of missing ones.

    ``dedupe_groups`` maps a group to the group whose labels take precedence: a label present in both
    (the same hero seed, evolved with the same configuration) is counted once, from the preferred group.
    """
    pts: list[dict[str, Any]] = []
    missing: list[str] = []
    for src in sources:
        path = Path(src.path) if Path(src.path).is_absolute() else Path(root) / src.path
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            missing.append(src.path)
            continue
        got = h4_points_from_summary(summary, src)
        if not got and "fit_gap" not in summary:
            missing.append(f"{src.path} (no fit_gap block)")
        pts.extend(got)
    for grp, preferred in (dedupe_groups or {}).items():
        keep = {p["label"] for p in pts if p["group"] == preferred}
        pts = [p for p in pts if not (p["group"] == grp and p["label"] in keep)]
    return pts, missing


def analyze_h4(points: Sequence[Mapping[str, Any]], *, alpha: float = H4_ALPHA, **perm_kwargs: Any) -> dict[str, Any]:
    """Spearman of fit gap against novel-map fraction; supported when rho < 0 with one-sided p <= alpha."""
    out: dict[str, Any] = {"hypothesis": "H4", "predicted_direction": "negative (larger gap, lower novel-map fraction)",
                           "alpha": alpha, "n": len(points), "points": [dict(p) for p in points]}
    if len(points) < 3:
        out.update({"status": "insufficient", "supported": False})
        return out
    test = spearman_permutation_test([p["fit_gap_db"] for p in points], [p["novel_map_fraction"] for p in points],
                                     **perm_kwargs)
    out.update(test)
    out["status"] = "ok"
    out["supported"] = bool(test["rho"] < 0 and test["p_less"] <= alpha)
    return out


# ---------------------------------------------------------------------------
# Whole analysis and report
# ---------------------------------------------------------------------------


def cell_means(cell_records: Mapping[str, Mapping[str, Any]], *, filtered: bool) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in METRIC_DIRECTIONS:
        vals = [_metric_value(r, m) for r in cell_records.values() if (not filtered or r.get("fit_ok", False))]
        vals = [v for v in vals if math.isfinite(v)]
        out[m] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else math.nan,
                  "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else math.nan)}
    return out


def analyze_all(records: Mapping[str, Mapping[str, Mapping[str, Any]]], h4: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Every pre-registered test on ``records[cell][image] = {"fit_ok", "metrics", ...}``."""
    cells = [c for c in CELLS if c.name in records]
    filters = {c.name: cell_filter_summary(c.name, records[c.name]) for c in cells}
    per_cell = {c.name: {"spec": c.to_dict(), "filter": filters[c.name],
                         "means_filtered": cell_means(records[c.name], filtered=c.fit_filter_applies),
                         "means_all": cell_means(records[c.name], filtered=False)} for c in cells}
    images = sorted({i for r in records.values() for i in r}, key=lambda s: (len(s), s))
    h1, h2, h3 = analyze_h1(records), analyze_h2(records), analyze_h3(records)
    secondary = {m: {sgd: compare_cells(records, REFERENCE_NEAT_CELL, sgd, m) for sgd in SGD_CELLS}
                 for m in SECONDARY_METRICS}
    return {
        "cells": per_cell,
        "images": images,
        "H1": h1,
        "H2": h2,
        "H1_H2_verdict": h1_h2_verdict(h1, h2, len(images)),
        "H3": h3,
        "H3_verdict": "H3 supported" if h3["supported"] else "H3 not supported",
        "H4": dict(h4) if h4 is not None else {"status": "not_run", "supported": False},
        "factorial": {opt: factorial_contrasts(records, opt) for opt in OPTIMIZERS},
        "open_ended_cost_effect": {m: compare_cells(records, OPEN_COST_CELL, OPEN_NOCOST_CELL, m) for m in METRIC_DIRECTIONS},
        "secondary_neat_vs_sgd": secondary,
    }


def _fmt(v: Any, nd: int = 4) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if not math.isfinite(f) else f"{f:.{nd}g}"


def render_report(summary: Mapping[str, Any]) -> str:
    """Markdown report written from the numbers in ``summary`` (nothing hard-coded)."""
    a = summary["analysis"]
    lines = [
        "# Factored-representation ingredient factorial: report",
        "",
        f"Generated {summary.get('generated_at', '')} at commit `{summary.get('git_commit', 'unknown')}` from "
        "`summary.json`. Specification: `docs/prereg-factored-representation-factorial_2026-12-11.md`.",
        "",
        f"Images: {', '.join(a['images']) or 'none'}. Budget scale {summary.get('budget_scale')}"
        + (" (a smoke run: not a result of the pre-registered design)." if summary.get("budget_scale") != 1.0 else "."),
        "",
        "## Verdicts",
        "",
        f"H1 versus H2: **{a['H1_H2_verdict']}**. H3: **{a['H3_verdict']}**. H4: **"
        + ("supported" if a["H4"].get("supported") else f"not supported ({a['H4'].get('status', 'ok')})") + "**.",
        "",
        "## Cells",
        "",
        "| cell | n | excluded by fit filter | not comparable | novel-map fraction | PCA symmetry energy | PSNR (dB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in a["cells"].items():
        f, mf = c["filter"], c["means_filtered"]
        lines.append(f"| {name} | {f['n']} | {f['n_excluded'] if f['filter_applies'] else 'not applied'} | "
                     f"{'yes' if f['not_comparable'] else 'no'} | {_fmt(mf['novel_map_fraction']['mean'])} | "
                     f"{_fmt(mf['pca_symmetry_energy']['mean'])} | {_fmt(c['means_all']['psnr']['mean'])} |")
    lines += ["", "Means are over the networks that pass the fit filter (all networks for open-ended cells); PSNR is over all networks.", ""]

    def eq_block(title: str, res: Mapping[str, Any]) -> list[str]:
        out = [f"## {title}", "", "| metric | status | n | mean diff (a - b) | 90% interval | margin | within | p (two-sided) | p Holm |",
               "|---|---|---|---|---|---|---|---|---|"]
        for m, cmp in res["comparisons"].items():
            out.append(f"| {m} | {cmp.get('status')} | {cmp.get('n')} | {_fmt(cmp.get('mean_diff'))} | "
                       f"[{_fmt(cmp.get('ci90_low'))}, {_fmt(cmp.get('ci90_high'))}] | {_fmt(cmp.get('margin'))} | "
                       f"{'yes' if cmp.get('within_margin') else 'no'} | {_fmt(cmp.get('p_two_sided'))} | {_fmt(cmp.get('p_holm'))} |")
        out += ["", f"a = {res['cell_a']}, b = {res['cell_b']}. Supported: {'yes' if res['supported'] else 'no'}.", ""]
        return out

    lines += eq_block("H1: SGD + growth + connection cost against NEAT (equivalence)", a["H1"])
    lines += ["## H2: NEAT better than every SGD cell", "",
              "| SGD cell : metric | status | n | mean diff (NEAT - SGD) | 95% interval | p (two-sided) | p Holm | NEAT better at alpha |",
              "|---|---|---|---|---|---|---|---|"]
    for k, cmp in a["H2"]["comparisons"].items():
        lines.append(f"| {k} | {cmp.get('status')} | {cmp.get('n')} | {_fmt(cmp.get('mean_diff'))} | "
                     f"[{_fmt(cmp.get('ci_low'))}, {_fmt(cmp.get('ci_high'))}] | {_fmt(cmp.get('p_two_sided'))} | "
                     f"{_fmt(cmp.get('p_holm'))} | {'yes' if cmp.get('neat_better_significant') else 'no'} |")
    lines += ["", f"Holm family of {a['H2']['family_size']} comparisons, alpha {a['H2']['alpha']}. "
              f"Supported: {'yes' if a['H2']['supported'] else 'no'}.", ""]
    lines += eq_block("H3: open-ended EFE against fixed-target NEAT (equivalence)", a["H3"])
    h4 = a["H4"]
    lines += ["## H4: fit gap against novel-map fraction", ""]
    if h4.get("status") == "ok":
        lines.append(f"Spearman rho {_fmt(h4['rho'])} over n = {h4['n']} genomes; permutation p one-sided (rho < 0) "
                     f"{_fmt(h4['p_less'])}, two-sided {_fmt(h4['p_two_sided'])} "
                     f"({'exact' if h4['exact'] else str(h4['num_permutations']) + ' permutations'}).")
    else:
        lines.append(f"Not computed ({h4.get('status')}; n = {h4.get('n', 0)}). Missing sources: "
                     f"{', '.join(h4.get('missing_sources', [])) or 'none'}.")
    sec = h4.get("secondary_sparse_twin")
    if isinstance(sec, Mapping) and sec.get("status") == "ok":
        lines.append(f"Secondary (exact-topology sparse twin): rho {_fmt(sec['rho'])}, n = {sec['n']}, one-sided p {_fmt(sec['p_less'])}.")
    lines += ["", "## Factorial contrasts within each optimizer (primary metrics)", "",
              "| optimizer | metric | effect | n | mean | 95% interval | p (two-sided) |", "|---|---|---|---|---|---|---|"]
    for opt, fc in a["factorial"].items():
        if fc.get("status") != "ok":
            lines.append(f"| {opt} | all | {fc.get('status')} | | | | |")
            continue
        for m in PRIMARY_METRICS:
            for eff, r in fc["effects"][m].items():
                lines.append(f"| {opt} | {m} | {eff} | {r.get('n', 0)} | {_fmt(r.get('mean'))} | "
                             f"[{_fmt(r.get('ci_low'))}, {_fmt(r.get('ci_high'))}] | {_fmt(r.get('p_two_sided'))} |")
    lines += ["", "Interactions are reported only; no claim is made from them at this sample size.", ""]
    return "\n".join(lines) + "\n"
