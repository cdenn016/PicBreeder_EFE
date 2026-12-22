r"""Reader of the human Picbreeder archive of Earle et al. (``genomes.json.gz``).

The file is a dict of networks ``img_000001`` upward in order of publication. A network has ``nodes`` (``key``,
``activation``) and ``connections`` (``from``, ``to``, ``weight``, ``enabled``); the inputs $x, y, d$ and bias have the
keys $-1$ to $-4$, hue, saturation and brightness the keys 0 to 2, and hidden nodes the keys from 3 upward.

Its weights were rescaled for a web viewer whose grid runs over $x, y \in [-127/128, 127/128]$ and whose distance is
$\sqrt{2}\,\sqrt{x^2 + y^2}$, whereas the original renderer has $x, y \in [-1, 1]$ and $d = 1.4 \sqrt{x^2 + y^2}$:

$$ w^{\mathrm{file}}_{xj} = \tfrac{128}{127} w_{xj}, \qquad w^{\mathrm{file}}_{yj} = \tfrac{128}{127} w_{yj}, \qquad
   w^{\mathrm{file}}_{dj} = \tfrac{128}{127} \cdot \tfrac{1.4}{\sqrt 2}\, w_{dj}. $$

These factors are divided out here, and the network then takes the path of the three released networks
(:func:`efe_picbreeder.cppn.picbreeder_import.picbreeder_graph_to_genome`), so that pruning, the split of an output that
feeds other nodes and the treatment of grayscale networks are the same. The file marks a grayscale network by identity
nodes for hue and saturation that receive one link of weight zero from brightness; both are dropped, as in an ``ink``
genome of the released files.

The archive is downloaded data under a license that forbids redistribution: nothing of it belongs into the repository.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.genome import Genome, NodeKind
from efe_picbreeder.cppn.picbreeder_import import (
    PicbreederGraph,
    PicbreederLink,
    PicbreederNode,
    picbreeder_graph_to_genome,
)

INPUT_KEYS: dict[str, int] = {"x": -1, "y": -2, "d": -3, "bias": -4}
OUTPUT_KEYS: dict[str, int] = {"h": 0, "s": 1, "v": 2}
FIRST_HIDDEN_KEY = 3
ACTIVATIONS: frozenset[str] = frozenset({"sin", "cos", "sigmoid", "gaussian", "tanh", "identity"})
# Factor by which the file multiplied the weights of links from an input.
WEIGHT_SCALE: dict[int, float] = {-1: 128 / 127, -2: 128 / 127, -3: 128 / 127 * 1.4 / math.sqrt(2)}


def read_genomes(path: str | Path) -> dict[str, dict[str, Any]]:
    """The entries of ``genomes.json.gz`` by id, in order of publication."""
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def read_parents(path: str | Path) -> dict[str, str | None]:
    """Parent of every entry of ``archive_metadata.json``, ``None`` for a network started from scratch."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))["entries"]
    several = [e["id"] for e in entries if len(e["source_entry_ids"]) > 1]
    if several:
        raise ValueError(f"entries with more than one parent: {several[:3]}")
    return {e["id"]: (e["source_entry_ids"][0] if e["source_entry_ids"] else None) for e in entries}


def founding_root(network: str, parents: Mapping[str, str | None]) -> str:
    """The id at which the chain of parents ends; a parent named without an entry of its own ends it."""
    seen = {network}
    while (parent := parents.get(network)) is not None:
        if parent in seen:
            raise ValueError(f"the parents of {network} form a cycle")
        seen.add(parent)
        network = parent
    return network


def entry_to_graph(entry: Mapping[str, Any]) -> PicbreederGraph:
    """An entry of the archive as a :class:`PicbreederGraph` with the weights of the original network."""
    nodes: dict[str, PicbreederNode] = {}
    for n in entry["nodes"]:
        key, activation = int(n["key"]), str(n["activation"])
        if activation not in ACTIVATIONS:
            raise ValueError(f"unsupported activation '{activation}'")
        kind = "in" if key < 0 else "out" if key < FIRST_HIDDEN_KEY else "hidden"
        if str(key) in nodes:
            raise ValueError(f"duplicate node {key}")
        nodes[str(key)] = PicbreederNode(key=str(key), label="", node_type=kind, activation=activation, bias=0.0)
    missing = [k for k in (*INPUT_KEYS.values(), *OUTPUT_KEYS.values()) if str(k) not in nodes]
    if missing:
        raise ValueError(f"missing input or output nodes {missing}")
    links = [PicbreederLink(str(c["from"]), str(c["to"]), float(c["weight"]) / WEIGHT_SCALE.get(int(c["from"]), 1.0))
             for c in entry["connections"] if c["enabled"]]

    hue, saturation, brightness = (str(OUTPUT_KEYS[r]) for r in ("h", "s", "v"))
    grayscale = all(
        nodes[k].activation == "identity" and [(c.source, c.weight) for c in links if c.target == k] == [(brightness, 0.0)]
        and not any(c.source == k for c in links)
        for k in (hue, saturation)
    )
    if grayscale:
        nodes = {k: n for k, n in nodes.items() if k not in (hue, saturation)}
        links = [c for c in links if c.target not in (hue, saturation)]
    return PicbreederGraph(
        nodes=nodes,
        links=tuple(links),
        inputs={label: str(k) for label, k in INPUT_KEYS.items()},
        outputs={"h": None if grayscale else hue, "s": None if grayscale else saturation, "v": brightness},
        grayscale=grayscale,
    )


def graph_to_entry(graph: PicbreederGraph) -> dict[str, Any]:
    """The inverse of :func:`entry_to_graph`: a network in the archive's format, hidden nodes in the order of ``graph``."""
    if any(n.bias != 0.0 for n in graph.nodes.values()):
        raise ValueError("the archive's format has no biases")
    number = {k: INPUT_KEYS[label] for label, k in graph.inputs.items()}
    number.update({k: OUTPUT_KEYS[role] for role, k in graph.outputs.items() if k is not None})
    hidden = (k for k in graph.nodes if k not in number)
    number.update({k: i for i, k in enumerate(hidden, start=FIRST_HIDDEN_KEY)})
    nodes = [(number[k], n.activation) for k, n in graph.nodes.items()]
    links = [(number[c.source], number[c.target], c.weight * WEIGHT_SCALE.get(number[c.source], 1.0)) for c in graph.links]
    for role in ("h", "s"):
        if graph.outputs[role] is None:
            nodes.append((OUTPUT_KEYS[role], "identity"))
            links.append((OUTPUT_KEYS["v"], OUTPUT_KEYS[role], 0.0))
    return {
        "nodes": [{"key": k, "activation": a, "affinity": "color" if k in (0, 1) else "grey", "input": k < 0} for k, a in nodes],
        "connections": [{"from": u, "to": v, "weight": w, "enabled": True} for u, v, w in links],
    }


def import_entry(entry: Mapping[str, Any], cppn_cfg: CPPNConfig, genome_id: int = 0) -> tuple[Genome, dict[str, Any]]:
    """An entry as a ``Genome`` and the record of what was pruned and split, by the path of the released networks."""
    return picbreeder_graph_to_genome(entry_to_graph(entry), cppn_cfg, genome_id=genome_id)


def wiring_signature(genome: Genome) -> str:
    """Hash of activations, weights (nine digits) and wiring that does not depend on the ids of hidden nodes."""
    incoming: dict[int, list[tuple[int, float]]] = {n: [] for n in genome.nodes}
    for c in genome.enabled_connections():
        incoming[c.out_id].append((c.in_id, float(c.weight) + 0.0))
    digest: dict[int, str] = {}
    depths = genome.topological_depths()
    for n in sorted(genome.nodes, key=lambda i: depths[i]):
        node = genome.nodes[n]
        name = "" if node.kind == NodeKind.HIDDEN else str(n)
        sources = sorted(f"{w:.9g}*{digest[u]}" for u, w in incoming[n])
        text = f"{int(node.kind)}|{name}|{node.activation_id}|{node.bias:.9g}|{'+'.join(sources)}"
        digest[n] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashlib.sha256("".join(sorted(digest.values())).encode("utf-8")).hexdigest()
