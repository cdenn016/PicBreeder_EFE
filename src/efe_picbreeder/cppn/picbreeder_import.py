r"""Import of human-bred Picbreeder genomes into this repository's ``Genome`` format.

The genomes are the XML files released with Kumar et al. (2025), "Questioning Representational
Optimism in Deep Learning: The Fractured Entangled Representation Hypothesis"
(``picbreeder_genomes/{apple,butterfly,skull}.zip`` of the authors' code release). The file format
and the forward semantics below follow that release's ``process_pb.py`` and ``cppn.py``, read as
documentation; none of its code is executed here.

A Picbreeder network has four inputs labeled ``x``, ``y``, ``d`` and ``bias``, with
$d = 1.4\sqrt{x^2 + y^2}$ on the grid $x, y \in [-1, 1]$, and either three outputs labeled ``hue``,
``saturation`` and ``brightness`` or one output labeled ``ink``. Each node computes
$a_j = \sigma_j\big(\sum_i w_{ij} a_i\big)$ with $\sigma_j$ one of

$$\mathrm{gaussian}(u) = 2e^{-u^2} - 1, \quad \mathrm{sigmoid}(u) = \frac{2}{1 + e^{-u}} - 1, \quad
\sin u, \quad \cos u, \quad \tanh u, \quad u,$$

and the image is $\mathrm{HSV}\big(h \bmod 1, \mathrm{clip}(s, 0, 1), \mathrm{clip}(|v|, 0, 1)\big)$,
with $h = s = 0$ for an ``ink`` genome. These are the ``picbreeder`` activation preset, the radial
scale 1.4 and the ``picbreeder_hsv`` color mode of :class:`efe_picbreeder.config.CPPNConfig`.

Two conventions of this repository differ from the XML and are bridged on import. Output nodes here
are sinks, whereas a Picbreeder output can feed other nodes (the brightness node of a color genome
usually does, because color was added to a grayscale ancestor). Such an output is split into a
hidden node that keeps its activation and its links, and an identity output that reads it with
weight one, which leaves the function unchanged. Nodes with no path to an output are dropped, as in
the release's layerization.
"""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.activations import ACTIVATION_NAME_TO_ID
from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind

INPUT_LABELS: tuple[str, ...] = ("x", "y", "d", "bias")  # slot order of CPPNConfig: (x, y, d, b)
OUTPUT_ROLES: tuple[str, ...] = ("h", "s", "v")  # slot order of the picbreeder_hsv color mode
_ROLE_LABELS: dict[str, str] = {"h": "hue", "s": "saturation", "v": "brightness"}
MAX_XML_BYTES: int = 5_000_000

_REFERENCE_ACTIVATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "gaussian": lambda u: 2.0 * np.exp(-(u * u)) - 1.0,
    "sigmoid": lambda u: 2.0 / (1.0 + np.exp(-u)) - 1.0,
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    "identity": lambda u: u,
}


@dataclass(frozen=True)
class PicbreederNode:
    key: str  # "<branch>_<id>" of the node's marking
    label: str
    node_type: str  # "in", "out" or "hidden"
    activation: str
    bias: float


@dataclass(frozen=True)
class PicbreederLink:
    source: str
    target: str
    weight: float


@dataclass(frozen=True)
class PicbreederGraph:
    """A Picbreeder NEAT graph as stored in the XML, before any pruning or conversion."""

    nodes: dict[str, PicbreederNode]
    links: tuple[PicbreederLink, ...]
    inputs: dict[str, str]  # label in INPUT_LABELS -> node key
    outputs: dict[str, str | None]  # role in OUTPUT_ROLES -> node key (h and s are None for an ink genome)
    grayscale: bool


def _key(element: ET.Element) -> str:
    return f"{element.get('branch')}_{element.get('id')}"


def load_picbreeder_zip(path: str | Path) -> PicbreederGraph:
    """Parse a Picbreeder genome archive (one XML member) into a :class:`PicbreederGraph`.

    The archive is treated as untrusted data: it must hold exactly one member of at most
    ``MAX_XML_BYTES`` bytes, and a document with a DTD or entity declaration is rejected.
    """
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != 1:
            raise ValueError(f"{path}: expected one archive member, found {len(members)}")
        if members[0].file_size > MAX_XML_BYTES:
            raise ValueError(f"{path}: member of {members[0].file_size} bytes exceeds {MAX_XML_BYTES}")
        text = archive.read(members[0]).decode("utf-8")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise ValueError(f"{path}: XML with a DTD or entity declaration is not accepted")

    root = ET.fromstring(text)
    genome = root if root.tag == "genome" else root.find("genome")
    if genome is None:
        raise ValueError(f"{path}: no <genome> element")
    nodes_el, links_el = genome.find("nodes"), genome.find("links")
    if nodes_el is None or links_el is None:
        raise ValueError(f"{path}: genome without <nodes> or <links>")

    nodes: dict[str, PicbreederNode] = {}
    for el in nodes_el.findall("node"):
        marking, activation = el.find("marking"), el.find("activation")
        if marking is None or activation is None or activation.text is None:
            raise ValueError(f"{path}: node without marking or activation")
        name = activation.text.strip()
        name = name[:-3] if name.endswith("(x)") else name
        if name not in _REFERENCE_ACTIVATIONS:
            raise ValueError(f"{path}: unsupported activation '{name}'")
        key = _key(marking)
        if key in nodes:
            raise ValueError(f"{path}: duplicate node marking {key}")
        nodes[key] = PicbreederNode(
            key=key,
            label=el.get("label", ""),
            node_type=el.get("type", ""),
            activation=name,
            bias=float(el.get("bias") or 0.0),
        )

    links: list[PicbreederLink] = []
    for el in links_el.findall("link"):
        source, target, weight = el.find("source"), el.find("target"), el.find("weight")
        if source is None or target is None or weight is None or weight.text is None:
            raise ValueError(f"{path}: link without source, target or weight")
        link = PicbreederLink(source=_key(source), target=_key(target), weight=float(weight.text))
        if link.source not in nodes or link.target not in nodes:
            raise ValueError(f"{path}: link endpoint {link.source} -> {link.target} is not a node")
        links.append(link)

    by_label: dict[str, list[str]] = {}
    for node in nodes.values():
        if node.label:
            by_label.setdefault(node.label, []).append(node.key)

    def _one(label: str) -> str:
        found = by_label.get(label, [])
        if len(found) != 1:
            raise ValueError(f"{path}: expected one node labeled '{label}', found {len(found)}")
        return found[0]

    inputs = {label: _one(label) for label in INPUT_LABELS}
    grayscale = "ink" in by_label
    if grayscale:
        outputs: dict[str, str | None] = {"h": None, "s": None, "v": _one("ink")}
    else:
        outputs = {role: _one(_ROLE_LABELS[role]) for role in OUTPUT_ROLES}
    return PicbreederGraph(nodes=nodes, links=tuple(links), inputs=inputs, outputs=outputs, grayscale=grayscale)


def _hsv_to_rgb_reference(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sector formula for HSV to RGB with all arguments in $[0, 1]$; returns ``(3, H, W)``."""
    hue = h * 360.0
    c = v * s
    x = c * (1.0 - np.abs((hue / 60.0) % 2.0 - 1.0))
    m = v - c
    zero = np.zeros_like(c)
    sectors = [(c, x, zero), (x, c, zero), (zero, c, x), (zero, x, c), (x, zero, c), (c, zero, x)]
    rgb = np.zeros((3,) + h.shape, dtype=np.float64)
    for k, (r1, g1, b1) in enumerate(sectors):
        inside = ((hue >= 60.0 * k) & (hue < 60.0 * (k + 1))).astype(np.float64)
        rgb += inside * np.stack([r1, g1, b1], axis=0)
    return np.clip(rgb + m, 0.0, 1.0)


def reference_forward(graph: PicbreederGraph, render_size: int, radial_scale: float = 1.4) -> dict[str, np.ndarray]:
    r"""Evaluate the XML graph directly in float64, independently of ``Genome`` and the renderer.

    Row $i$ of the image has $y = -1 + 2i/(R - 1)$ and column $j$ has $x = -1 + 2j/(R - 1)$, so the
    first row is the top of the picture. Returns ``raw`` with the $(h, s, v)$ node values and ``rgb``,
    both of shape ``(3, R, R)``.
    """
    coords = np.linspace(-1.0, 1.0, int(render_size), dtype=np.float64)
    x, y = np.meshgrid(coords, coords)  # x[i, j] = coords[j], y[i, j] = coords[i]
    values: dict[str, np.ndarray] = {
        graph.inputs["x"]: x,
        graph.inputs["y"]: y,
        graph.inputs["d"]: np.sqrt(x * x + y * y) * float(radial_scale),
        graph.inputs["bias"]: np.ones_like(x),
    }
    incoming: dict[str, list[tuple[str, float]]] = {key: [] for key in graph.nodes}
    for link in graph.links:
        incoming[link.target].append((link.source, link.weight))

    def _value(key: str, path: tuple[str, ...]) -> np.ndarray:
        if key in values:
            return values[key]
        if key in path:
            raise ValueError(f"cycle through node {key}")
        node = graph.nodes[key]
        total = np.full_like(x, node.bias)
        for source, weight in incoming[key]:
            total = total + weight * _value(source, path + (key,))
        values[key] = _REFERENCE_ACTIVATIONS[node.activation](total)
        return values[key]

    v = _value(graph.outputs["v"], ())  # type: ignore[arg-type]
    h = np.zeros_like(x) if graph.outputs["h"] is None else _value(graph.outputs["h"], ())
    s = np.zeros_like(x) if graph.outputs["s"] is None else _value(graph.outputs["s"], ())
    rgb = _hsv_to_rgb_reference(np.mod(h, 1.0), np.clip(s, 0.0, 1.0), np.clip(np.abs(v), 0.0, 1.0))
    return {"raw": np.stack([h, s, v], axis=0), "rgb": rgb}


def picbreeder_graph_to_genome(
    graph: PicbreederGraph,
    cppn_cfg: CPPNConfig,
    genome_id: int = 0,
) -> tuple[Genome, dict[str, Any]]:
    """Convert a Picbreeder graph to a feedforward ``Genome`` with the same image function.

    Node ids are 0 to 3 for the inputs ``(x, y, d, bias)``, 4 to 6 for the outputs ``(h, s, v)`` and
    7 upward for hidden nodes in XML order, followed by the hidden halves of split outputs. Returns
    the genome and a record of what was pruned, split and merged.
    """
    if cppn_cfg.num_inputs != 4 or cppn_cfg.num_outputs != 3:
        raise ValueError("Picbreeder import needs a CPPN config with 4 inputs and 3 outputs")
    if cppn_cfg.activation_preset != "picbreeder" or cppn_cfg.color_mode != "picbreeder_hsv":
        raise ValueError("Picbreeder import needs activation_preset='picbreeder' and color_mode='picbreeder_hsv'")

    input_keys = set(graph.inputs.values())
    output_keys = [k for k in graph.outputs.values() if k is not None]
    incoming: dict[str, list[PicbreederLink]] = {key: [] for key in graph.nodes}
    for link in graph.links:
        if link.target in input_keys:
            raise ValueError(f"link into input node {link.target}")
        incoming[link.target].append(link)

    kept: set[str] = set()
    stack = list(output_keys)
    while stack:
        key = stack.pop()
        if key in kept:
            continue
        kept.add(key)
        stack.extend(link.source for link in incoming[key])
    kept_links = [link for link in graph.links if link.source in kept and link.target in kept]

    in_degree = Counter(link.target for link in kept_links)
    successors: dict[str, list[str]] = {key: [] for key in kept}
    for link in kept_links:
        successors[link.source].append(link.target)
    queue = deque(key for key in kept if in_degree[key] == 0)
    visited = 0
    while queue:
        key = queue.popleft()
        visited += 1
        for nxt in successors[key]:
            in_degree[nxt] -= 1
            if in_degree[nxt] == 0:
                queue.append(nxt)
    if visited != len(kept):
        raise ValueError("the Picbreeder graph has a cycle; recurrent genomes are not supported")

    identity = ACTIVATION_NAME_TO_ID["identity"]
    nodes: dict[int, NodeGene] = {}
    node_id: dict[str, int] = {}
    for slot, label in enumerate(INPUT_LABELS):
        nodes[slot] = NodeGene(id=slot, kind=NodeKind.INPUT, activation_id=identity, bias=0.0)
        node_id[graph.inputs[label]] = slot

    next_id = 4 + len(OUTPUT_ROLES)
    for key, node in graph.nodes.items():
        if key in kept and key not in input_keys and key not in output_keys:
            nodes[next_id] = NodeGene(id=next_id, kind=NodeKind.HIDDEN,
                                      activation_id=ACTIVATION_NAME_TO_ID[node.activation], bias=node.bias)
            node_id[key] = next_id
            next_id += 1

    edges: list[tuple[int, int, float]] = []
    split_outputs: list[str] = []
    for slot, role in enumerate(OUTPUT_ROLES, start=4):
        key = graph.outputs[role]
        if key is None:  # ink genome: hue and saturation are the constant zero
            nodes[slot] = NodeGene(id=slot, kind=NodeKind.OUTPUT, activation_id=identity, bias=0.0)
            edges.append((node_id[graph.inputs["bias"]], slot, 0.0))
            continue
        node = graph.nodes[key]
        if successors[key]:  # an output that feeds other nodes becomes hidden plus an identity readout
            nodes[next_id] = NodeGene(id=next_id, kind=NodeKind.HIDDEN,
                                      activation_id=ACTIVATION_NAME_TO_ID[node.activation], bias=node.bias)
            node_id[key] = next_id
            nodes[slot] = NodeGene(id=slot, kind=NodeKind.OUTPUT, activation_id=identity, bias=0.0)
            edges.append((next_id, slot, 1.0))
            split_outputs.append(role)
            next_id += 1
        else:
            nodes[slot] = NodeGene(id=slot, kind=NodeKind.OUTPUT,
                                   activation_id=ACTIVATION_NAME_TO_ID[node.activation], bias=node.bias)
            node_id[key] = slot

    edges.extend((node_id[link.source], node_id[link.target], link.weight) for link in kept_links)
    merged: dict[tuple[int, int], float] = {}
    for u, v, w in edges:
        merged[(u, v)] = merged.get((u, v), 0.0) + float(w)
    connections = {
        innov: ConnGene(in_id=u, out_id=v, weight=w, enabled=True, innovation_id=innov)
        for innov, ((u, v), w) in enumerate(merged.items())
    }
    genome = Genome(genome_id=int(genome_id), nodes=nodes, connections=connections)
    hidden_acts = Counter(
        next(name for name, idx in ACTIVATION_NAME_TO_ID.items() if idx == nodes[h].activation_id)
        for h in genome.hidden_ids()
    )
    info: dict[str, Any] = {
        "xml_nodes": len(graph.nodes),
        "xml_links": len(graph.links),
        "pruned_nodes": len(graph.nodes) - len(kept),
        "pruned_links": len(graph.links) - len(kept_links),
        "split_outputs": split_outputs,
        "merged_duplicate_links": len(edges) - len(merged),
        "grayscale": bool(graph.grayscale),
        "num_hidden": len(genome.hidden_ids()),
        "num_conns": len(genome.enabled_connections()),
        "zero_weight_links": sum(1 for c in genome.enabled_connections() if c.weight == 0.0),
        "hidden_activation_counts": dict(sorted(hidden_acts.items())),
        "max_depth": max(genome.topological_depths().values()),
    }
    return genome, info


def _reachable(starts: list[int], edges: set[tuple[int, int]]) -> set[int]:
    """Nodes that a directed path from ``starts`` reaches, ``starts`` included."""
    successors: dict[int, list[int]] = {}
    for u, v in edges:
        successors.setdefault(u, []).append(v)
    seen, stack = set(starts), list(starts)
    while stack:
        for v in successors.get(stack.pop(), ()):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def _is_acyclic(edges: set[tuple[int, int]]) -> bool:
    in_degree = Counter(v for _, v in edges)
    queue = [u for u in {n for e in edges for n in e} if in_degree[u] == 0]
    left = set(edges)
    while queue:
        u = queue.pop()
        for e in [e for e in left if e[0] == u]:
            left.discard(e)
            in_degree[e[1]] -= 1
            if in_degree[e[1]] == 0:
                queue.append(e[1])
    return not left


def _edge_swap_wiring(
    edges: list[tuple[int, int]],
    inputs: list[int],
    outputs: list[int],
    rng: random.Random,
    attempts_per_edge: int = 10,
) -> tuple[set[tuple[int, int]], dict[str, Any]]:
    r"""Rewire a DAG by degree-preserving double edge swaps.

    A swap replaces $(a, b), (c, d)$ by $(a, d), (c, b)$, so that every in-degree and out-degree is
    kept. It is accepted if it makes no self-loop, duplicate edge or cycle and if every node that lay
    on a path from an input to an output still does. ``attempts_per_edge`` times the number of edges
    pairs are tried. If none is accepted, all pairs are listed: one of the admissible swaps is made at
    random, or, if there is none, the wiring stays as it is.
    """
    def _on_path(wiring: set[tuple[int, int]]) -> set[int]:
        return _reachable(inputs, wiring) & _reachable(outputs, {(v, u) for u, v in wiring})

    current = set(edges)
    ordered = sorted(current)
    required = _on_path(current)

    def _swapped(i: int, j: int) -> set[tuple[int, int]] | None:
        (a, b), (c, d) = ordered[i], ordered[j]
        new = {(a, d), (c, b)}
        if a == c or b == d or a == d or c == b or new & current:
            return None
        wiring = (current - {(a, b), (c, d)}) | new
        return wiring if _is_acyclic(wiring) and required <= _on_path(wiring) else None

    attempts = int(attempts_per_edge) * len(ordered)
    accepted = 0
    if len(ordered) >= 2:
        for _ in range(attempts):
            wiring = _swapped(*rng.sample(range(len(ordered)), 2))
            if wiring is not None:
                current, ordered, accepted = wiring, sorted(wiring), accepted + 1
    if accepted == 0:
        n = len(ordered)
        possible = [w for i in range(n) for j in range(i + 1, n) if (w := _swapped(i, j)) is not None]
        if possible:
            current, accepted = rng.choice(possible), 1
    return current, {"attempted_swaps": attempts, "accepted_swaps": accepted, "swap_possible": accepted > 0}


def _split_free_connections(source: Genome) -> tuple[list[tuple[int, int, float]], list[int], list[ConnGene]]:
    """``(fixed, live_outputs, free_conns)`` of a source to be rewired.

    An output that the source feeds only through zero-weight links from inputs (hue and saturation of a grayscale
    genome) is not live: its links are ``fixed`` and it takes part in no rewiring. ``free_conns`` are the rest.
    """
    outputs = source.output_ids()
    conns = source.enabled_connections()
    input_set = set(source.input_ids())
    fixed: list[tuple[int, int, float]] = []
    live_outputs: list[int] = []
    for o in outputs:
        into = [c for c in conns if c.out_id == o]
        if into and all(c.weight == 0.0 and c.in_id in input_set for c in into):
            fixed.extend((c.in_id, o, 0.0) for c in into)
        else:
            live_outputs.append(o)
    return fixed, live_outputs, [c for c in conns if not (c.out_id in outputs and c.out_id not in live_outputs)]


def _rebuild(
    source: Genome,
    edges: set[tuple[int, int]],
    free_weights: list[float],
    fixed: list[tuple[int, int, float]],
    rng: random.Random,
    *,
    shuffle_biases: bool,
    genome_id: int,
) -> Genome:
    """A genome on the wiring ``edges`` with the source's parts; the draws are activations, weights, biases, in this order."""
    inputs, outputs, hidden = source.input_ids(), source.output_ids(), source.hidden_ids()
    activations = [source.nodes[h].activation_id for h in hidden]
    rng.shuffle(activations)
    rng.shuffle(free_weights)
    biases = [float(source.nodes[h].bias) if shuffle_biases else 0.0 for h in hidden]
    if shuffle_biases:  # drawn last, so that the wiring and the weights do not depend on this option
        rng.shuffle(biases)
    nodes: dict[int, NodeGene] = {
        i: NodeGene(id=i, kind=NodeKind.INPUT, activation_id=source.nodes[i].activation_id, bias=0.0) for i in inputs
    }
    for o in outputs:
        bias = float(source.nodes[o].bias) if shuffle_biases else 0.0
        nodes[o] = NodeGene(id=o, kind=NodeKind.OUTPUT, activation_id=source.nodes[o].activation_id, bias=bias)
    for h, act, bias in zip(hidden, activations, biases):
        nodes[h] = NodeGene(id=h, kind=NodeKind.HIDDEN, activation_id=act, bias=bias)
    wired = [(u, v, w) for (u, v), w in zip(sorted(edges), free_weights)] + fixed
    connections = {
        innov: ConnGene(in_id=u, out_id=v, weight=w, enabled=True, innovation_id=innov)
        for innov, (u, v, w) in enumerate(wired)
    }
    return Genome(genome_id=int(genome_id), nodes=nodes, connections=connections)


def degree_preserving_rewiring(
    source: Genome,
    rng: random.Random,
    genome_id: int = 0,
    *,
    info: dict[str, Any] | None = None,
) -> Genome:
    r"""The source's parts on a wiring that keeps every node's in- and out-degree.

    The wiring is rewired by double edge swaps (:func:`_edge_swap_wiring`, ten attempted swaps per free link).
    Hidden activations, connection weights and hidden biases are reassigned at random among their places and an
    output keeps its own activation and bias, as in the rewirings of :func:`matched_marginal_random_genome` with
    ``shuffle_biases``. ``info``, if given, is filled with the swap counts, ``free_connections`` (the links that
    take part) and ``wiring_kept``. With ``swap_possible`` false the wiring is that of the source.
    ``source`` must hold no pair of nodes twice; merge duplicates first (``canonicalize_for_renderer``).
    """
    fixed, live_outputs, free_conns = _split_free_connections(source)
    pairs = [(c.in_id, c.out_id) for c in free_conns]
    if len(set(pairs)) != len(pairs):
        raise ValueError("the source holds a pair of nodes twice; merge duplicate connections first")
    edges, swaps = _edge_swap_wiring(pairs, source.input_ids(), live_outputs, rng)
    if info is not None:
        info.update(swaps)
        info.update({"free_connections": len(pairs), "wiring_kept": edges == set(pairs)})
    weights = [float(c.weight) for c in free_conns]
    return _rebuild(source, edges, weights, fixed, rng, shuffle_biases=True, genome_id=genome_id)


def matched_marginal_random_genome(
    source: Genome,
    cppn_cfg: CPPNConfig,
    rng: random.Random,
    genome_id: int = 0,
    max_tries: int = 1000,
    *,
    shuffle_biases: bool = False,
    swap_fallback: bool = False,
    info: dict[str, Any] | None = None,
) -> Genome:
    r"""Random feedforward DAG that shares every marginal of ``source`` except its wiring.

    The result has the source's hidden-node count $N$, enabled-connection count $E$, multiset of
    hidden activations (reassigned to nodes at random), output activations, zero biases, and multiset
    of connection weights (reassigned to edges at random). An output that the source feeds only
    through zero-weight links from inputs (hue and saturation of a grayscale genome) keeps exactly
    those links and receives no others, so a grayscale source yields grayscale graphs.

    The wiring follows :func:`efe_picbreeder.diagnostics.selection_growth_factorial.random_sparse_dag`:
    hidden nodes get a random order, each receives one edge from an input or an earlier hidden node
    and sends one to a live output or a later hidden node, each live output without an incoming edge
    receives one, and the remaining edges are drawn uniformly from the unused order-respecting pairs.

    With ``shuffle_biases`` the biases of the hidden nodes are reassigned at random among them and an
    output keeps its own bias. With ``swap_fallback`` a source whose connections are too few to cover
    every hidden node is rewired by :func:`_edge_swap_wiring` instead of raising. ``info``, if given, is
    filled with ``from_fallback``, ``wiring_kept`` (the free edges are those of the source) and the swap
    counts, which are ``None`` without the fallback. With all three at their defaults the function
    returns the same genomes from the same random state as before they existed.
    """
    inputs, hidden = source.input_ids(), source.hidden_ids()
    fixed, live_outputs, free_conns = _split_free_connections(source)
    free_weights = [float(c.weight) for c in free_conns]
    num_free = len(free_conns)
    if not hidden or not live_outputs:
        raise ValueError("the source genome needs at least one hidden node and one live output")

    edges: set[tuple[int, int]] = set()
    swaps: dict[str, Any] | None = None
    for _ in range(int(max_tries)):
        order = list(hidden)
        rng.shuffle(order)
        rank = {h: i for i, h in enumerate(order)}
        edges = set()
        for i, h in enumerate(order):
            edges.add((rng.choice(inputs + order[:i]), h))
        for i, h in enumerate(order):
            edges.add((h, rng.choice(live_outputs + order[i + 1:])))
        for o in live_outputs:
            if not any(v == o for _, v in edges):
                edges.add((rng.choice(inputs + order), o))
        if len(edges) > num_free:
            continue
        candidates = [
            (u, v)
            for u in inputs + order
            for v in order + live_outputs
            if u != v and not (u in rank and v in rank and rank[u] >= rank[v]) and (u, v) not in edges
        ]
        if len(edges) + len(candidates) < num_free:
            raise ValueError(f"{num_free} connections do not fit a DAG on {len(hidden)} hidden nodes")
        rng.shuffle(candidates)
        edges.update(candidates[: num_free - len(edges)])
        break
    else:
        if not swap_fallback:
            raise ValueError(f"path coverage needs more than {num_free} connections after {max_tries} tries")
        edges, swaps = _edge_swap_wiring([(c.in_id, c.out_id) for c in free_conns], inputs, live_outputs, rng)
    if info is not None:
        info.update({"from_fallback": swaps is not None, "wiring_kept": edges == {(c.in_id, c.out_id) for c in free_conns}})
        info.update(swaps or {"attempted_swaps": None, "accepted_swaps": None, "swap_possible": None})

    return _rebuild(source, edges, free_weights, fixed, rng, shuffle_biases=shuffle_biases, genome_id=genome_id)
