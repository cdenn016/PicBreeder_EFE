r"""Reader of the runs of the picbreeder-vlm archive of Earle et al., bred by a rebuilt Picbreeder engine.

``genomes.json.gz`` of a run is a dict of networks ``img_000001`` upward with ``nodes``, ``connections`` and ``outAct``.
The format is that of the human archive (:mod:`efe_picbreeder.cppn.picbreeder_archive`) with these differences, taken
from the engine's source (neat-python 0.92 and ``blog/breed/cppn.js`` of smearle/picbreeder-vlm):

* ``outAct`` names an activation $g$ that is applied to an output after the network, so that the drawn value is
  $g(f(z))$, while links that leave the output carry $f(z)$.
* Input nodes carry activation names that the engine applies only if the entry has ``inAct``.
* A node is evaluated only if it has an incoming link and all its sources are evaluated. Every other node has the value
  zero and not $f(0)$, so that an output of this kind is drawn as $g(0)$.
* Whether a picture is in color is recorded per image (``color_enabled`` in ``archive_metadata.json``). A grayscale
  picture is drawn from the brightness output.

The pictures are drawn on the grid of the human archive's viewer, so that the input weights are divided by the same
factors (:data:`efe_picbreeder.cppn.picbreeder_archive.WEIGHT_SCALE`). An output with $g$ other than the identity
becomes a hidden node with $f$ and an output with $g$ that reads it with weight one, as the importer does with an output
that feeds other nodes.

The archive is downloaded data under CC BY-NC 4.0: nothing of it belongs into the repository.
"""

from __future__ import annotations

from typing import Any, Mapping

from efe_picbreeder.config import CPPNConfig
from efe_picbreeder.cppn.genome import Genome
from efe_picbreeder.cppn.picbreeder_archive import ACTIVATIONS, INPUT_KEYS, OUTPUT_KEYS, WEIGHT_SCALE
from efe_picbreeder.cppn.picbreeder_import import (
    PicbreederGraph,
    PicbreederLink,
    PicbreederNode,
    picbreeder_graph_to_genome,
)

_AFTER = "after:"  # key prefix of the hidden half of an output whose value passes through outAct


def evaluated_nodes(inputs: set[int], links: list[tuple[int, int, float]]) -> set[int]:
    """The nodes that the engine evaluates: the inputs, and every node with a link whose sources are all evaluated."""
    sources: dict[int, list[int]] = {}
    for source, target, _ in links:
        sources.setdefault(target, []).append(source)
    known = set(inputs)
    while True:
        more = {n for n, s in sources.items() if n not in known and all(k in known for k in s)}
        if not more:
            return known
        known |= more


def entry_to_graph(entry: Mapping[str, Any], color: bool) -> PicbreederGraph:
    """An entry of a run as a :class:`PicbreederGraph` that computes what the engine draws."""
    if entry.get("inAct"):
        raise ValueError("input activations are applied by the engine for this entry and are not supported")
    names = {int(n["key"]): str(n["activation"]) for n in entry["nodes"]}
    out_act = [str(a) for a in (entry.get("outAct") or ["identity"] * 3)]
    if len(out_act) != 3 or not set(out_act) <= ACTIVATIONS:
        raise ValueError(f"unsupported outAct {out_act}")
    missing = [k for k in (*INPUT_KEYS.values(), *OUTPUT_KEYS.values()) if k not in names]
    if missing:
        raise ValueError(f"missing input or output nodes {missing}")
    links = [(int(c["from"]), int(c["to"]), float(c["weight"]) / WEIGHT_SCALE.get(int(c["from"]), 1.0))
             for c in entry["connections"] if c["enabled"]]
    known = evaluated_nodes(set(INPUT_KEYS.values()), links)
    links = [(u, v, w) for u, v, w in links if u in known and v in known]

    nodes: dict[str, PicbreederNode] = {}
    for key, activation in names.items():
        if key >= 3 and key not in known:
            continue  # its value is zero and nothing that is evaluated reads it
        if key < 0:
            activation = "identity"
        elif activation not in ACTIVATIONS:
            raise ValueError(f"unsupported activation '{activation}'")
        kind = "in" if key < 0 else "hidden"
        nodes[str(key)] = PicbreederNode(key=str(key), label="", node_type=kind, activation=activation, bias=0.0)
    out_links = [PicbreederLink(str(u), str(v), w) for u, v, w in links]

    outputs: dict[str, str | None] = {"h": None, "s": None, "v": None}
    for role, key in OUTPUT_KEYS.items():
        if not color and role != "v":
            continue  # drawn from brightness alone; the node stays if brightness reads it
        name, g = str(key), out_act[key]
        if key not in known:
            nodes[name] = PicbreederNode(key=name, label="", node_type="out", activation=g, bias=0.0)
        elif g == "identity":
            nodes[name] = PicbreederNode(key=name, label="", node_type="out", activation=nodes[name].activation, bias=0.0)
        else:
            inner = _AFTER + name
            nodes[inner] = PicbreederNode(key=inner, label="", node_type="hidden", activation=nodes[name].activation, bias=0.0)
            out_links = [PicbreederLink(inner if link.source == name else link.source,
                                        inner if link.target == name else link.target, link.weight) for link in out_links]
            nodes[name] = PicbreederNode(key=name, label="", node_type="out", activation=g, bias=0.0)
            out_links.append(PicbreederLink(inner, name, 1.0))
        outputs[role] = name
    if not color:
        for key in (0, 1):
            if key not in known:
                nodes.pop(str(key), None)
    return PicbreederGraph(
        nodes=nodes,
        links=tuple(out_links),
        inputs={label: str(k) for label, k in INPUT_KEYS.items()},
        outputs=outputs,
        grayscale=not color,
    )


def import_entry(entry: Mapping[str, Any], color: bool, cppn_cfg: CPPNConfig, genome_id: int = 0) -> tuple[Genome, dict[str, Any]]:
    """An entry as a ``Genome`` and the record of what was pruned and split, by the path of the released networks."""
    return picbreeder_graph_to_genome(entry_to_graph(entry, color), cppn_cfg, genome_id=genome_id)
