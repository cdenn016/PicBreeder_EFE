"""NEAT structural mutations, crossover, compatibility-distance speciation, and reproduction."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from efe_picbreeder.config import CPPNConfig, NEATConfig
from efe_picbreeder.cppn.activations import get_activation_ids
from efe_picbreeder.cppn.genome import (
    ConnGene,
    Genome,
    InnovationTracker,
    NodeGene,
    NodeKind,
)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def mutate_genome(
    genome: Genome,
    neat_cfg: NEATConfig,
    cppn_cfg: CPPNConfig,
    tracker: InnovationTracker,
    rng: random.Random,
) -> Genome:
    """Apply in-place NEAT weight, bias, activation, and structural mutations to a genome."""
    valid_act_ids = get_activation_ids(cppn_cfg.activations)

    # 1. Connection weight mutations
    for conn in genome.connections.values():
        if rng.random() < neat_cfg.weight_mutate_rate:
            if rng.random() < neat_cfg.weight_replace_rate:
                conn.weight = rng.gauss(0.0, cppn_cfg.init_weight_std)
            else:
                conn.weight += rng.gauss(0.0, neat_cfg.weight_mutate_power)
            conn.weight = _clamp(conn.weight, neat_cfg.weight_min, neat_cfg.weight_max)

    # 2. Node bias & activation mutations (non-input nodes)
    for node in genome.nodes.values():
        if node.kind == NodeKind.INPUT:
            continue
        if rng.random() < neat_cfg.bias_mutate_rate:
            if rng.random() < neat_cfg.bias_replace_rate:
                node.bias = rng.gauss(0.0, cppn_cfg.init_bias_std)
            else:
                node.bias += rng.gauss(0.0, neat_cfg.bias_mutate_power)
            node.bias = _clamp(node.bias, neat_cfg.bias_min, neat_cfg.bias_max)
        if rng.random() < neat_cfg.activation_mutate_rate and len(valid_act_ids) > 1:
            choices = [a for a in valid_act_ids if a != node.activation_id]
            node.activation_id = rng.choice(choices)

    # 3. Structural mutation: add connection (DAG-preserving; sources cannot be OUTPUT nodes)
    if (
        rng.random() < neat_cfg.add_conn_rate
        and len(genome.connections) < neat_cfg.max_conns
    ):
        non_outputs = [nid for nid, n in genome.nodes.items() if n.kind != NodeKind.OUTPUT]
        non_inputs = [nid for nid, n in genome.nodes.items() if n.kind != NodeKind.INPUT]
        if non_outputs and non_inputs:
            # Try up to 20 random pairs to find a valid new feedforward edge
            for _ in range(20):
                u = rng.choice(non_outputs)
                v = rng.choice(non_inputs)
                if u == v or genome.has_connection(u, v):
                    continue
                if genome.creates_cycle(u, v):
                    continue
                innov = tracker.get_conn_innovation(u, v)
                genome.connections[innov] = ConnGene(
                    in_id=u,
                    out_id=v,
                    weight=_clamp(
                        rng.gauss(0.0, cppn_cfg.init_weight_std),
                        neat_cfg.weight_min,
                        neat_cfg.weight_max,
                    ),
                    enabled=True,
                    innovation_id=innov,
                )
                break

    # 4. Structural mutation: add node (split an enabled connection)
    if (
        rng.random() < neat_cfg.add_node_rate
        and len(genome.nodes) < neat_cfg.max_nodes
        and len(genome.connections) + 2 <= neat_cfg.max_conns
    ):
        enabled = genome.enabled_connections()
        if enabled:
            conn = rng.choice(enabled)
            conn.enabled = False
            new_node_id, innov_in, innov_out = tracker.get_split_innovation(conn.innovation_id)
            if new_node_id not in genome.nodes:
                genome.nodes[new_node_id] = NodeGene(
                    id=new_node_id,
                    kind=NodeKind.HIDDEN,
                    activation_id=rng.choice(valid_act_ids),
                    bias=0.0,
                )
            genome.connections[innov_in] = ConnGene(
                in_id=conn.in_id,
                out_id=new_node_id,
                weight=1.0,
                enabled=True,
                innovation_id=innov_in,
            )
            genome.connections[innov_out] = ConnGene(
                in_id=new_node_id,
                out_id=conn.out_id,
                weight=conn.weight,
                enabled=True,
                innovation_id=innov_out,
            )

    # 5. Toggle connection enabled flag
    if genome.connections and rng.random() < neat_cfg.toggle_conn_rate:
        conn = rng.choice(list(genome.connections.values()))
        conn.enabled = not conn.enabled

    return genome


def crossover(
    parent1: Genome,
    parent2: Genome,
    score1: float,
    score2: float,
    tracker: InnovationTracker,
    rng: random.Random,
) -> Genome:
    """NEAT gene-aligned crossover preserving the strict feedforward DAG invariant."""
    # Ensure p1 is the higher-scoring (fitter) parent
    if score2 > score1:
        p1, p2 = parent2, parent1
        tie = False
    else:
        p1, p2 = parent1, parent2
        tie = abs(score1 - score2) < 1e-12

    # Inherit base nodes from fitter parent
    child_nodes: dict[int, NodeGene] = {nid: n.clone() for nid, n in p1.nodes.items()}
    child_conns: dict[int, ConnGene] = {}

    child = Genome(
        genome_id=tracker.next_genome_id(),
        nodes=child_nodes,
        connections=child_conns,
        parent_ids=(parent1.genome_id, parent2.genome_id),
    )

    all_innovs = sorted(set(p1.connections.keys()) | set(p2.connections.keys()))
    for innov in all_innovs:
        c1 = p1.connections.get(innov)
        c2 = p2.connections.get(innov)
        chosen: ConnGene | None = None
        if c1 is not None and c2 is not None:
            # Matching gene: pick randomly; if disabled in either parent, 75% chance disabled
            base = c1 if rng.random() < 0.5 else c2
            chosen = base.clone()
            if not c1.enabled or not c2.enabled:
                chosen.enabled = rng.random() >= 0.75
        elif c1 is not None:
            chosen = c1.clone()
        elif tie and c2 is not None:
            chosen = c2.clone()

        if chosen is None:
            continue

        # Guard against parallel (in_id, out_id) edges and cycles BEFORE adding endpoint nodes
        if child.has_connection(chosen.in_id, chosen.out_id):
            continue
        if child.creates_cycle(chosen.in_id, chosen.out_id):
            continue

        # Ensure endpoints exist in child.nodes
        for nid in (chosen.in_id, chosen.out_id):
            if nid not in child.nodes:
                src_node = p1.nodes.get(nid) or p2.nodes.get(nid)
                if src_node is not None:
                    child.nodes[nid] = src_node.clone()

        child.connections[innov] = chosen

    return child


def compatibility_distance(g1: Genome, g2: Genome, neat_cfg: NEATConfig) -> float:
    """NEAT genomic compatibility distance:

        delta(g1, g2) = (c1 * E) / N + (c2 * D) / N + c3 * W_bar

    where E = excess genes, D = disjoint genes, W_bar = mean absolute weight difference
    over matching innovation IDs, and N = max(|C1|, |C2|, 1).
    """
    c1_map = g1.connections
    c2_map = g2.connections
    if not c1_map and not c2_map:
        return 0.0

    max1 = max(c1_map.keys(), default=-1)
    max2 = max(c2_map.keys(), default=-1)
    min_max = min(max1, max2)

    excess = 0
    disjoint = 0
    matching_weight_diff = 0.0
    matching_count = 0

    all_keys = set(c1_map.keys()) | set(c2_map.keys())
    for k in all_keys:
        in1 = k in c1_map
        in2 = k in c2_map
        if in1 and in2:
            matching_count += 1
            matching_weight_diff += abs(c1_map[k].weight - c2_map[k].weight)
        elif k > min_max:
            excess += 1
        else:
            disjoint += 1

    n_genes = max(len(c1_map), len(c2_map), 1)
    w_bar = matching_weight_diff / matching_count if matching_count > 0 else 0.0
    return (
        neat_cfg.compat_c1 * excess / n_genes
        + neat_cfg.compat_c2 * disjoint / n_genes
        + neat_cfg.compat_c3 * w_bar
    )


@dataclass
class Species:
    """A NEAT species niche with a representative genome."""

    species_id: int
    representative: Genome
    member_indices: list[int] = field(default_factory=list)


class Speciator:
    """Dynamic-threshold NEAT speciation manager."""

    def __init__(self, neat_cfg: NEATConfig) -> None:
        self.cfg = neat_cfg
        self.threshold: float = neat_cfg.compat_threshold
        self._next_species_id: int = 0
        self.species: list[Species] = []

    def speciate(self, population: list[Genome], rng: random.Random) -> list[Species]:
        """Partition population into species by compatibility distance delta < threshold."""
        # Reset member lists from previous generation
        for sp in self.species:
            sp.member_indices.clear()

        for idx, genome in enumerate(population):
            assigned = False
            for sp in self.species:
                if compatibility_distance(genome, sp.representative, self.cfg) < self.threshold:
                    sp.member_indices.append(idx)
                    genome.species_id = sp.species_id
                    assigned = True
                    break
            if not assigned:
                sp = Species(
                    species_id=self._next_species_id,
                    representative=genome.clone(),
                    member_indices=[idx],
                )
                self._next_species_id += 1
                genome.species_id = sp.species_id
                self.species.append(sp)

        # Drop extinct species and refresh representatives
        self.species = [sp for sp in self.species if sp.member_indices]
        for sp in self.species:
            rep_idx = rng.choice(sp.member_indices)
            sp.representative = population[rep_idx].clone()

        # Adapt compatibility threshold toward target_species
        if len(self.species) < self.cfg.target_species:
            self.threshold -= self.cfg.compat_threshold_step
        elif len(self.species) > self.cfg.target_species:
            self.threshold += self.cfg.compat_threshold_step
        self.threshold = _clamp(
            self.threshold,
            self.cfg.compat_threshold_min,
            self.cfg.compat_threshold_max,
        )
        return self.species

    def state_dict(self) -> dict[str, Any]:
        """Serialize dynamic speciation threshold and species representatives."""
        return {
            "threshold": float(self.threshold),
            "next_species_id": int(self._next_species_id),
            "species": [
                {
                    "species_id": int(sp.species_id),
                    "representative": sp.representative.to_dict(),
                    "member_indices": list(sp.member_indices),
                }
                for sp in self.species
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore dynamic speciation threshold and species representatives."""
        self.threshold = float(state.get("threshold", self.cfg.compat_threshold))
        self._next_species_id = int(state.get("next_species_id", 0))
        loaded_species: list[Species] = []
        for sp_data in state.get("species", ()):
            rep = sp_data["representative"]
            rep_genome = Genome.from_dict(rep) if isinstance(rep, dict) else rep.clone()
            loaded_species.append(
                Species(
                    species_id=int(sp_data["species_id"]),
                    representative=rep_genome,
                    member_indices=[int(i) for i in sp_data.get("member_indices", ())],
                )
            )
        self.species = loaded_species


def reproduce_population(
    population: list[Genome],
    scores: list[float],
    parent_indices: list[int],
    pop_size: int,
    neat_cfg: NEATConfig,
    cppn_cfg: CPPNConfig,
    tracker: InnovationTracker,
    rng: random.Random,
    elite_pool_indices: list[int] | None = None,
    reset_tracker: bool = True,
) -> list[Genome]:
    """Generate the next population of size `pop_size` from selected `parent_indices`.

    - Carries `neat_cfg.elitism` top-scoring parents from `elite_pool_indices`
      (defaults to `parent_indices`) unchanged (cloned with lineage link).
    - Fills remaining slots via crossover (preferring intra-species mating) + NEAT mutation.
    """
    if not parent_indices:
        raise ValueError("parent_indices must be non-empty.")

    if reset_tracker:
        tracker.reset_generation()
    next_pop: list[Genome] = []

    # 1. Elitism: carry top-scoring selected parents directly
    elite_candidates = parent_indices if elite_pool_indices is None else elite_pool_indices
    sorted_parents = sorted(elite_candidates, key=lambda i: scores[i], reverse=True)
    num_elites = min(neat_cfg.elitism, len(sorted_parents), pop_size)
    for idx in sorted_parents[:num_elites]:
        parent = population[idx]
        elite = parent.clone(
            new_genome_id=tracker.next_genome_id(),
            parent_ids=(parent.genome_id,),
        )
        next_pop.append(elite)

    # Group selected parents by species to encourage intra-species crossover
    by_species: dict[int, list[int]] = {}
    for idx in parent_indices:
        by_species.setdefault(population[idx].species_id, []).append(idx)

    # 2. Fill remaining slots
    while len(next_pop) < pop_size:
        i1 = rng.choice(parent_indices)
        p1 = population[i1]
        if len(parent_indices) > 1 and rng.random() < neat_cfg.crossover_rate:
            same_sp = [j for j in by_species.get(p1.species_id, ()) if j != i1]
            if same_sp:
                i2 = rng.choice(same_sp)
            else:
                others = [j for j in parent_indices if j != i1]
                i2 = rng.choice(others)
            child = crossover(p1, population[i2], scores[i1], scores[i2], tracker, rng)
        else:
            child = p1.clone(
                new_genome_id=tracker.next_genome_id(),
                parent_ids=(p1.genome_id,),
            )
        mutate_genome(child, neat_cfg, cppn_cfg, tracker, rng)
        next_pop.append(child)

    return next_pop
