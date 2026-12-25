r"""How much of the encoder drift after masked fine-tuning is the requested edit itself?

The probe of the selection-versus-growth factorial fine-tunes a network toward an edit of the right half of its picture and
stores the DINOv2 drift of the whole picture, $1 - \cos(z_{\text{after}}, z_{\text{before}})$. A network that learns the
edit and forgets nothing drifts as well. This script repeats the fine-tuning on the audited networks and measures beside
it the drift of the picture in which the edited half has its starting pixels again (``held_out_cosine_drift`` of
:func:`run_layerized_masked_forgetting`).

Networks. An audited genome is taken from the stored run if a file holds it (last checkpoint, or the audit itself in later
runs), random graphs are drawn again from their seeds, and the grown cell with random parents is evolved again without
pictures (``replay_random_parents.py``). ``--genomes-from`` names the ``summary.json`` of a later run that evolved the same
networks and stored them; it supplies those that are still missing, by genome id. Every network must agree with its audit
in hidden nodes, connections, layer widths and the standard deviation of its picture. A network of the later run that does
not is left out; any other stops the script.

Measured per network, at the learning rate of the stored run and at ``--second-lr``:

- the errors and both drifts after the stored number of steps, by the function of the audit;
- both drifts where the error inside the mask has fallen to 0.75 and 0.5 of its start. For these the fine-tuning is run
  again and ended at that step, so that no second implementation of the probe is needed;
- the drift of the target picture itself, i.e. of a network that learned the edit fully and forgot nothing.

At the stored rate the fine-tuning should return the stored errors and the stored drift. Many of these runs diverge, and
then a rounding error of the last bit grows into a visible difference, so that the repetition needs the number of threads
of the stored run (eight). Networks that do not return their stored values are counted and stay in, because leaving them
out would remove the diverging runs of one cell more often than those of another. If too few return them (check 2), the
repetition is read as a second run of the same probe, and is valid only if the two printed contrasts of the whole-picture
drift come back (check 4). The checks are printed before any outcome. The seed is the unit, and all contrasts are those
of ``analyze_selection_growth_factorial.py``, computed by its functions.

The stored run did not keep the error inside the mask before the fine-tuning, which follows from the network. The script
computes it for every rebuilt network and repeats the comparisons of the stored values without the networks whose stored
final error is no lower than that. This is a statement about the stored run, needs no encoder, and is printed by a dry run too.

Every network is one file under ``units/``; ``--resume`` takes finished ones if the settings are the same, the number of
threads included. ``--dry-run`` rebuilds the networks, compares them with their audits, prints the stored values without
failed networks and the plan, and writes nothing. The encoder is loaded only if a network has to be measured.

    python scripts/repeat_factorial_forgetting.py --run-dir RUN --output-dir OUT [--genomes-from SUMMARY] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def _early_threads(argv: list[str], default: int = 8) -> int:
    for i, tok in enumerate(argv):
        if tok == "--num-threads" and i + 1 < len(argv):
            return int(argv[i + 1])
        if tok.startswith("--num-threads="):
            return int(tok.split("=", 1)[1])
    return default


if __name__ == "__main__":
    for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_var] = str(_early_threads(sys.argv[1:]))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")]

import analyze_selection_growth_factorial as analysis  # noqa: E402
import recount_live_units as stored_runs  # noqa: E402
import replay_random_parents as replays  # noqa: E402
from run_selection_growth_factorial import select_genomes  # noqa: E402

from efe_picbreeder.cppn import CPPNRenderer, Genome  # noqa: E402
from efe_picbreeder.diagnostics.layerize import LayerizedCPPN, run_layerized_masked_forgetting  # noqa: E402
from efe_picbreeder.diagnostics.selector_ufr import (  # noqa: E402
    canonicalize_for_renderer,
    dense_forgetting_metrics,
    matched_forgetting_readings,
)
from efe_picbreeder.diagnostics.ufr_tests import make_masked_target_edit, make_spatial_mask  # noqa: E402
from efe_picbreeder.encoder import PixelEncoder  # noqa: E402
from efe_picbreeder.provenance import build_provenance, file_sha256, json_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import paired_t_interval  # noqa: E402

EXPERIMENT = "factorial_forgetting_repeated"
SHARES: tuple[float, ...] = (0.75, 0.5)  # of the initial error inside the mask: the primary and the secondary reading
DRIFTS: tuple[str, ...] = ("dense_forget_dinov2_drift", "dense_forget_held_out_dinov2_drift")
STORED_FIELDS: tuple[str, ...] = ("dense_forget_in_mask_mse_final", "dense_forget_held_out_mse", "dense_forget_dinov2_drift")
STORED_TOLERANCE = 0.01  # relative, or 1e-4 absolute for a drift near zero
STORED_ATOL = 1e-4
MIN_REPRODUCED = 0.9  # share of the networks that must return their stored values
STD_TOLERANCE = 1e-6
# The two contrasts of the whole-picture drift that the paper prints.
PRINTED: tuple[tuple[str, str], ...] = (("S1: G-EFE < G-DRIFT", "RFF-BLR genomes against genomes of random parents"),
                                        ("G-EFE vs R-MATCHED[G-EFE]", "RFF-BLR genomes against random graphs of their sizes"))
# Per network: 5 to 12 s on one thread for the six fine-tuning runs, and 20 pictures for the encoder.
SECONDS_PER_NETWORK = 9.0


# --- networks --------------------------------------------------------------------------------------------------------

def replayed_drift(protocol: Mapping[str, Any], seed: int) -> list[Genome]:
    """The audited genomes of the grown cell with random parents, evolved again without pictures."""
    args = replays.build_parser().parse_args([
        "--generations", str(protocol["generations"]), "--pop-size", str(protocol["pop_size"]), "--num-parents", str(protocol["num_parents"])])
    config = replays.run_config("eligible", protocol.get("drift_crossover", "both"), seed, args)
    _, pool = replays.replay(config, bar_copies=False)
    return select_genomes("G-DRIFT", pool, int(protocol["genomes_per_cell"]), int(protocol["n_hidden"]), 0)[0]


def difference_from_audit(genome: Genome, audit: Mapping[str, Any], renderer: CPPNRenderer) -> str | None:
    """What distinguishes a rebuilt network from the audited one, or ``None``."""
    g = canonicalize_for_renderer(genome)
    found = {"num_hidden_nodes": len(g.hidden_ids()), "num_enabled_conns": len(g.enabled_connections()), "layer_widths": list(LayerizedCPPN(g, renderer).layer_widths)}
    differs = [f"{k} {v} instead of {audit[k]}" for k, v in found.items() if v != audit[k]]
    std = float(renderer.render_batch([genome], render_size=renderer.cfg.render_size).float().std().item())
    if abs(std - float(audit["render_std"])) > STD_TOLERANCE:
        differs.append(f"standard deviation of the picture {std:.6f} instead of {float(audit['render_std']):.6f}")
    return "; ".join(differs) or None


def rebuild(run_dir: Path, summary: dict[str, Any], seed: str, renderer: CPPNRenderer, later: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The networks of one seed: cell (random graphs with the cell they are matched to), position, audit and genome or ``None``."""
    out = []
    for cell, rec in summary["records"][seed].items():
        genomes = stored_runs.factorial_genomes(run_dir, summary, seed, cell, renderer.cfg)
        if cell == "G-DRIFT" and None in genomes:
            genomes = [*replayed_drift(summary["protocol"], int(seed))]
            if [g.genome_id for g in genomes] != [a["genome_id"] for a in rec["audits"]]:
                raise SystemExit(f"{cell}, seed {seed}: the repeated evolution gives other genomes than the stored run")
        if later is not None and None in genomes:
            known = {int(a["genome_id"]): Genome.from_dict(a["genome"]) for a in later["records"].get(seed, {}).get(cell, {}).get("audits", []) if "genome" in a}
            for k, audit in enumerate(rec["audits"]):
                other = known.get(int(audit["genome_id"]))
                if genomes[k] is None and other is not None:
                    problem = difference_from_audit(other, audit, renderer)
                    genomes[k] = other if problem is None else None
                    if problem:
                        print(f"[repeat] {cell}, seed {seed}, network {k}: the later run holds another network under this id ({problem})", flush=True)
        for k, (genome, audit) in enumerate(zip(genomes, rec["audits"], strict=True)):
            label = f"R-MATCHED[{rec['matched_to'][k]['cell']}]" if cell == "R-MATCHED" else cell
            if genome is not None and (problem := difference_from_audit(genome, audit, renderer)):
                raise SystemExit(f"{cell}, seed {seed}, network {k} is not the audited one: {problem}")
            out.append({"name": f"{cell}_seed{seed}_{k}", "seed": seed, "cell": label, "audit": audit, "genome": genome})
    return out


# --- the stored values, with the starting error of the rebuilt networks -----------------------------------------------

def starting_error(genome: Genome, renderer: CPPNRenderer) -> float:
    """Error inside the mask before the first step, by the probe itself with no step; its picture encoder plays no part."""
    model = LayerizedCPPN(canonicalize_for_renderer(genome), renderer)
    return float(run_layerized_masked_forgetting(model, renderer, PixelEncoder(), steps=0, render_size=int(renderer.cfg.render_size)).in_mask_mse_initial)


def stored_values_without_failed_networks(networks: Sequence[Mapping[str, Any]], renderer: CPPNRenderer) -> dict[str, Any]:
    """:func:`analysis.forgetting` of the stored run, with the starting errors of the rebuilt networks filled in.

    A network that is not rebuilt stays in unless its stored final error exceeds the largest possible starting error.
    """
    rows: dict[str, dict[str, list[dict[str, Any]]]] = {n["seed"]: {} for n in networks}
    ratios: dict[str, list[float]] = {}
    for n in networks:
        evolved = dict(n["audit"]["evolved"])
        if n["genome"] is not None and analysis.usable(n["audit"]):
            ratio = float(evolved["dense_forget_in_mask_mse_final"]) / starting_error(n["genome"], renderer)
            evolved["dense_forget_in_mask_adaptation_ratio"] = ratio
            ratios.setdefault(n["cell"], []).append(ratio)
        rows[n["seed"]].setdefault(n["cell"], []).append({**{k: n["audit"][k] for k in ("genome_id", "layerize_fp32_sensitivity")}, "evolved": evolved})
    contrasts = tuple((name, a, b) for name, a, b, *_ in analysis.SUPERIORITY) + analysis.growth_against_own_graphs()
    out = {**analysis.forgetting(rows, contrasts), "median_final_over_starting_error": {c: float(np.median(v)) for c, v in sorted(ratios.items())}}
    print("[stored run] error inside the mask no lower after the steps than before them: " + ", ".join(
        f"{c} {v['not_learned']} of {v['networks']}" + (f" ({v['unknown']} not rebuilt)" if v["unknown"] else "")
        + (f", median ratio {out['median_final_over_starting_error'][c]:.2f}" if c in ratios else "") for c, v in sorted(out["networks_per_cell"].items())))
    for m in ("dense_forget_held_out_mse", DRIFTS[0]):
        for label in ("all_networks", "without_networks_that_did_not_learn"):
            for name, v in out[label][m]["contrasts"].items():
                print(f"[stored run] {m}, {label.replace('_', ' ')}, {name}: {v['mean_a']:.4f} against {v['mean_b']:.4f}, lower on {v['a_wins']}/{v['n']}, "
                      f"p={v['p_two_sided']:.3f}", flush=True)
    return out


# --- measurement -----------------------------------------------------------------------------------------------------

@torch.no_grad()
def drift_of_the_edit(model: LayerizedCPPN, encoder: Any, size: int) -> float:
    """Encoder drift of the target picture: the edit learned fully and nothing forgotten."""
    base = model(render_size=size)  # (1, 3, H, W)
    target = make_masked_target_edit(base, make_spatial_mask(size))
    a, b = (torch.nn.functional.normalize(encoder.encode(x).float().cpu(), dim=-1)[0] for x in (base, target))
    return float(1.0 - torch.dot(a, b).clamp(-1.0, 1.0).item())


def measure(genome: Genome, renderer: CPPNRenderer, encoder: Any, rates: Sequence[float], steps: int) -> dict[str, Any]:
    """Errors and drifts of one network at every rate, after ``steps`` steps and at equal shares of the edit."""
    size = int(renderer.cfg.render_size)
    model = LayerizedCPPN(canonicalize_for_renderer(genome), renderer)

    def fine_tune(rate: float, n: int) -> dict[str, Any]:
        return dense_forgetting_metrics(run_layerized_masked_forgetting(model, renderer, encoder, steps=n, lr=rate, render_size=size))

    out: dict[str, Any] = {"edit_dinov2_drift": drift_of_the_edit(model, encoder, size), "rates": {}}
    for rate in rates:
        run = fine_tune(rate, steps)
        inside, outside = run["dense_forget_in_mask_mse_path"], run["dense_forget_held_out_mse_path"]
        for share in SHARES:
            at = next((i for i, v in enumerate(inside) if v <= share * inside[0]), None)
            ended = fine_tune(rate, at) if at is not None else {}
            run[f"step_at_{share:g}"] = at
            run[f"path_error_at_{share:g}"] = abs(ended["dense_forget_held_out_mse"] - outside[at]) if ended else 0.0
            for m in DRIFTS:
                run[f"{m}_at_{share:g}"] = ended.get(m, math.nan)
        out["rates"][f"{rate:g}"] = run
    return out


def reproduces(run: Mapping[str, Any], stored: Mapping[str, Any]) -> bool:
    """Whether a repeated fine-tuning returns the stored errors and the stored drift of the whole picture."""
    return all(abs(float(run[f]) - float(stored[f])) <= max(STORED_ATOL if "drift" in f else 0.0, STORED_TOLERANCE * abs(float(stored[f]))) for f in STORED_FIELDS)


# --- analysis --------------------------------------------------------------------------------------------------------

def remaining_share(rows: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]], cell: str) -> dict[str, Any] | None:
    r"""Held-out drift over whole drift of a cell: geometric mean over seeds of the ratio of the seed means, with its 95% interval."""
    whole, held_out = ({s: analysis.cell_seed_mean(row.get(cell, []), m) for s, row in rows.items()} for m in DRIFTS)
    logs = [math.log(held_out[s] / whole[s]) for s in rows if whole[s] > 0.0 and held_out[s] > 0.0]  # NaN fails both tests
    if len(logs) < 2:
        return None
    lo, hi = paired_t_interval(logs)
    return {"seeds": len(logs), "ratio": math.exp(float(np.mean(logs))), "ci_low": math.exp(lo), "ci_high": math.exp(hi)}


def part_of_the_edit(share: Mapping[str, Any] | None) -> str:
    """The reading of :func:`remaining_share`, fixed before the run."""
    if share is None:
        return "not read, fewer than two seeds"
    if share["ci_high"] < 0.5:
        return "most of the drift is the edit"
    return "most of the drift is change outside the mask" if share["ci_low"] > 0.5 else "undecided"


def same_reading(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Whether two versions of a contrast fall on the same side of the significance level, and on the same side of zero if it is reached."""
    shown = [c["p_two_sided"] <= analysis.ALPHA for c in (a, b)]
    return shown[0] == shown[1] and (not shown[0] or a["mean_diff"] * b["mean_diff"] > 0.0)


def reading(name: str, stored_rate: Mapping[str, Any], matched: Mapping[str, Any], seeds: int) -> str:
    """The reading of one printed contrast, fixed before the run.

    ``stored_rate`` is the block of :func:`analysis.forgetting` at the stored rate, ``matched`` that of
    :func:`analysis.matched_forgetting` for the held-out drift at the second rate.
    """
    blocks = [stored_rate[k].get(DRIFTS[1], {"contrasts": {}})["contrasts"].get(name) for k in ("all_networks", "without_networks_that_did_not_learn")]
    if blocks[0] is None or blocks[0]["n"] < seeds:
        return f"not read: networks of both sides on {blocks[0]['n'] if blocks[0] else 0} of {seeds} seeds"
    sign = math.copysign(1.0, blocks[0]["mean_diff"])
    at = matched[f"{SHARES[0]:g}"]
    where, last = at["contrasts_where_reached"][name], at["contrasts_missing_ranked_last"][name]
    same = [b is not None and b["mean_diff"] * sign > 0.0 for b in (blocks[1], where)] + [(last["losses"] - last["wins"]) * sign > 0]
    side = "larger" if sign > 0 else "smaller"
    if blocks[0]["p_two_sided"] > analysis.ALPHA:
        return "no difference in the drift outside the edit is shown"
    if all(same):
        return f"a difference in forgetting is shown: the drift outside the edit is {side} for RFF-BLR in every version"
    return f"undecided: the drift outside the edit is {side} for RFF-BLR over all networks, but not in every version"


def analyze(networks: Sequence[Mapping[str, Any]], units: Mapping[str, Mapping[str, Any]], rates: Sequence[float], num_seeds: int) -> tuple[dict[str, Any], list[str]]:
    """Checks first, then the outcome; returns the JSON report and the printed lines."""
    lines: list[str] = []

    def _say(text: str) -> None:
        lines.append(text)
        print(text, flush=True)

    stored_key = f"{rates[0]:g}"
    usable = [n for n in networks if analysis.usable(n["audit"])]
    done = [n for n in usable if n["name"] in units]
    lost = [n["name"] for n in done if not reproduces(units[n["name"]]["rates"][stored_key], n["audit"]["evolved"])]
    cells = sorted({n["cell"] for n in networks})
    count = {c: [sum(n["cell"] == c for n in group) for group in (done, usable)] for c in cells}
    gap = max((u["rates"][r][f"path_error_at_{s:g}"] for u in units.values() for r in u["rates"] for s in SHARES), default=0.0)
    checks = {
        "1": {"pass": True, "text": "networks rebuilt, each equal to its audit in hidden nodes, connections, layer widths and spread of the picture: "
              + ", ".join(f"{c} {a} of {b}" for c, (a, b) in count.items())},
        "2": {"pass": bool(done) and 1.0 - len(lost) / len(done) >= MIN_REPRODUCED,
              "text": f"{len(done) - len(lost)} of {len(done)} networks return their stored errors and drift within {STORED_TOLERANCE:.0%} at {stored_key} "
                      f"(at least {MIN_REPRODUCED:.0%} wanted); the others: {', '.join(lost) or 'none'}"},
        "3": {"pass": gap <= 1e-6, "text": f"runs that end at a share have the held-out error of the full run at that step, largest difference {gap:.1e}"},
    }
    contrasts = tuple((name, a, b) for name, a, b, *_ in analysis.SUPERIORITY) + analysis.growth_against_own_graphs()
    result: dict[str, Any] = {"experiment": EXPERIMENT, "checks": checks, "rates": {}}
    by_rate: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for rate in (f"{r:g}" for r in rates):
        rows: dict[str, dict[str, list[dict[str, Any]]]] = {n["seed"]: {} for n in networks}
        for n in done:
            unit = units[n["name"]]
            run = {**unit["rates"][rate], "edit_dinov2_drift": unit["edit_dinov2_drift"], "stored_dinov2_drift": n["audit"]["evolved"][DRIFTS[0]]}
            run |= matched_forgetting_readings(run)
            rows[n["seed"]].setdefault(n["cell"], []).append({**{k: n["audit"][k] for k in ("genome_id", "layerize_fp32_sensitivity")}, "evolved": run})
        by_rate[rate] = rows
        result["rates"][rate] = {
            "forgetting": analysis.forgetting(rows, contrasts),
            "matched": {stem: analysis.matched_forgetting(rows, contrasts, stem, SHARES) for stem in ("dense_forget_held_out_mse", *DRIFTS)},
            "share_of_the_drift_outside_the_edit": {c: {"all_networks": (s := remaining_share(rows, c)), "reading": part_of_the_edit(s)} for c in cells},
        }
    result["drift_of_the_edit_alone"] = {
        c: float(np.mean(v)) for c in cells
        if (v := [x for row in by_rate[f"{rates[-1]:g}"].values() if math.isfinite(x := analysis.cell_seed_mean(row.get(c, []), "edit_dinov2_drift"))])}

    stored_means = {s: {c: analysis.cell_seed_mean(al, "stored_dinov2_drift") for c, al in row.items()} for s, row in by_rate[stored_key].items()}
    result["stored_whole_drift_of_these_networks"] = stored = {}
    for name, a, b in contrasts:
        xa, xb, used = analysis.paired_arrays(stored_means, a, b)
        if len(xa) >= 2:
            stored[name] = {**analysis.paired_comparison(xa, xb, higher_is_better=False), "seeds_used": used}
    again = result["rates"][stored_key]["forgetting"]["all_networks"].get(DRIFTS[0], {"contrasts": {}})["contrasts"]
    pairs = [(name, stored[name], again[name]) for name, _ in PRINTED if name in stored and name in again]
    checks["4"] = {"pass": all(same_reading(x, y) for _, x, y in pairs), "text": "drift of the whole picture on these networks, stored and repeated: " + ("; ".join(
        f"{name}: {x['mean_a']:.3f} against {x['mean_b']:.3f} (p={x['p_two_sided']:.3f}, {x['n']} seeds) and {y['mean_a']:.3f} against {y['mean_b']:.3f} "
        f"(p={y['p_two_sided']:.3f})" for name, x, y in pairs) or "no contrast has two seeds")}
    for k, c in checks.items():
        _say(f"CHECK {k} [{'PASS' if c['pass'] else 'FAIL'}] {c['text']}")
    result["failed_checks"] = failed = [k for k, c in checks.items() if not c["pass"]]
    mark = " [a second run of the probe, which does not return the stored values]" if failed == ["2"] else ""
    if set(failed) - {"2"}:
        mark = f" [NOT VALID AS IT STANDS: check {', '.join(failed)} failed]"
    for rate, block in result["rates"].items():
        means = {m: block["forgetting"]["all_networks"].get(m, {"cell_means": {}})["cell_means"] for m in DRIFTS}
        _say(f"learning rate {rate}, means over seeds: drift of the whole picture, drift outside the edit, their ratio [95% interval]; drift of the edit alone")
        for c in cells:
            s = block["share_of_the_drift_outside_the_edit"][c]
            if c in means[DRIFTS[0]]:
                ratio = "" if s["all_networks"] is None else f", {s['all_networks']['ratio']:.2f} [{s['all_networks']['ci_low']:.2f}, {s['all_networks']['ci_high']:.2f}]"
                _say(f"  {c}: {means[DRIFTS[0]][c]:.3f}, {means[DRIFTS[1]][c]:.3f}{ratio}; {result['drift_of_the_edit_alone'][c]:.3f}; {s['reading']}")
        n = block["forgetting"]["networks_per_cell"]
        _say("  networks whose fine-tuning did not lower the error inside the mask: " + ", ".join(f"{c} {n[c]['not_learned']}/{n[c]['networks']}" for c in cells if c in n))
        for name, _, _ in contrasts:
            for label in ("all_networks", "without_networks_that_did_not_learn"):
                for m in ("dense_forget_held_out_mse", *DRIFTS):
                    v = block["forgetting"][label].get(m, {"contrasts": {}})["contrasts"].get(name)
                    if v:
                        _say(f"  [{m}, {label.replace('_', ' ')}] {name}: {v['mean_a']:.4f} against {v['mean_b']:.4f}, lower on {v['a_wins']}/{v['n']}, p={v['p_two_sided']:.4f}")
            for stem, shares in block["matched"].items():
                for share, at in shares.items():
                    v, r = at["contrasts_where_reached"][name], at["contrasts_missing_ranked_last"][name]
                    text = (f"{v['mean_a']:.4f} against {v['mean_b']:.4f}, lower on {v['a_wins']}/{v['n']}, p={v['p_two_sided']:.4f}" if v else "fewer than two seeds")
                    _say(f"  [{stem} at {share}] {name}: {text}; missing ranked last: lower {r['wins']}, higher {r['losses']}, equal {r['ties']}, p={r['p_sign_two_sided']:.4f}")
    result["readings"] = {}
    for name, text in PRINTED:
        r = reading(name, result["rates"][stored_key]["forgetting"], result["rates"][f"{rates[-1]:g}"]["matched"][DRIFTS[1]], num_seeds)
        result["readings"][name] = r
        _say(f"READING, {text}: {r}{mark}")
    return result, lines


# --- entry point -----------------------------------------------------------------------------------------------------

def _load_encoder() -> Any:
    from efe_picbreeder.encoder import DINOv2Encoder

    return DINOv2Encoder(model_name="facebook/dinov2-small", device="cpu", pooling="cls", cpu_bf16=True)  # as in the audits


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    tmp.replace(path)


def _path(s: str) -> Path:
    return Path(s) if Path(s).is_absolute() else REPO_ROOT / s


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", type=_path, default="outputs/paper1/selection_growth_factorial", help="Folder of the stored factorial; read only.")
    p.add_argument("--genomes-from", type=_path, default=None, help="summary.json of a later run with the same networks that stored them; read only.")
    p.add_argument("--output-dir", type=_path, default="outputs/paper1/factorial_forgetting_repeated")
    p.add_argument("--second-lr", type=float, default=1e-4, help="Second learning rate, at which forgetting is read at equal shares of the edit.")
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="Default: all seeds of the run.")
    p.add_argument("--num-threads", type=int, default=8, help="Those of the stored run, which the repetition needs to return its values.")
    p.add_argument("--resume", action="store_true", help="Take the networks that are finished; only the others are measured.")
    p.add_argument("--dry-run", action="store_true", help="Rebuild the networks, compare them with their audits, print the stored values without failed networks and the plan; write nothing.")
    args = p.parse_args(argv)
    if args.num_threads > 8:
        raise SystemExit("--num-threads above 8 is not allowed on this machine")
    torch.set_num_threads(int(args.num_threads))

    source = args.run_dir / "summary.json"
    summary = json.loads(source.read_text(encoding="utf-8"))
    protocol = summary["protocol"]
    later = json.loads(args.genomes_from.read_text(encoding="utf-8")) if args.genomes_from else None
    rates = (float(protocol["forget_lr"]), float(args.second_lr))
    if rates[0] == rates[1]:
        raise SystemExit("--second-lr is the learning rate of the stored run")
    seeds = [str(s) for s in args.seeds or summary["seeds"]]
    cfg = stored_runs.factorial_config(summary)
    cfg.render_size = int(protocol["render_size"])
    renderer = CPPNRenderer(cfg, device="cpu")
    settings = {"run_sha256": file_sha256(source), "steps": int(protocol["forget_steps"]), "render_size": cfg.render_size, "rates": list(rates), "shares": list(SHARES),
                "encoder": "facebook/dinov2-small cls bf16", "num_threads": int(args.num_threads)}
    key = json_sha256(settings)[:16]
    unit_dir = args.output_dir / "units"
    if unit_dir.exists() and any(unit_dir.glob("*.json")) and not (args.resume or args.dry_run):
        raise SystemExit(f"{unit_dir} holds measured networks; pass --resume or choose another --output-dir")

    t0 = time.perf_counter()
    networks: list[dict[str, Any]] = []
    for seed in seeds:
        networks += rebuild(args.run_dir, summary, seed, renderer, later)
        print(f"[repeat] seed {seed}: {sum(n['genome'] is not None for n in networks if n['seed'] == seed)} of {sum(n['seed'] == seed for n in networks)} networks "
              f"rebuilt, {time.perf_counter() - t0:.0f} s", flush=True)
    todo = [n for n in networks if n["genome"] is not None and analysis.usable(n["audit"])]
    units: dict[str, dict[str, Any]] = {}
    for n in todo:
        path = unit_dir / f"{n['name']}.json"
        if path.exists():
            unit = json.loads(path.read_text(encoding="utf-8"))
            if unit["settings_key"] != key or unit["genome_id"] != n["audit"]["genome_id"]:
                raise SystemExit(f"{path} was measured under other settings, the number of threads included; choose another --output-dir")
            units[n["name"]] = unit
    stored_run = stored_values_without_failed_networks(networks, renderer)
    per_cell = {c: [sum(n["cell"] == c for n in group) for group in (todo, networks)] for c in sorted({n["cell"] for n in networks})}
    print("[repeat] networks: " + ", ".join(f"{c} {a} of {b}" for c, (a, b) in per_cell.items()))
    print(f"[repeat] {len(todo)} networks at {rates[0]:g} and {rates[1]:g}, {len(units)} finished, about {(len(todo) - len(units)) * SECONDS_PER_NETWORK / 3600:.1f} h; "
          f"output folder {args.output_dir}", flush=True)
    if args.dry_run:
        return

    provenance = build_provenance({"settings": settings, "seeds": seeds, "run_dir": args.run_dir, "genomes_from": args.genomes_from},
                                  repo_root=REPO_ROOT, upstream={"genomes_from": file_sha256(args.genomes_from)} if args.genomes_from else None)
    started = args.output_dir / "started.json"
    before = json.loads(started.read_text(encoding="utf-8")) if started.exists() else []
    _write(started, [*before, {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **provenance}])
    encoder = None
    t0 = time.perf_counter()
    for i, n in enumerate(todo, start=1):
        if n["name"] in units:
            continue
        encoder = encoder or _load_encoder()
        unit = {"settings_key": key, "seed": int(n["seed"]), "cell": n["cell"], "genome_id": n["audit"]["genome_id"],
                "stored": {f: n["audit"]["evolved"][f] for f in STORED_FIELDS}, **measure(n["genome"], renderer, encoder, rates, settings["steps"])}
        _write(unit_dir / f"{n['name']}.json", unit)
        units[n["name"]] = json.loads((unit_dir / f"{n['name']}.json").read_text(encoding="utf-8"))
        if i % 10 == 0 or i == len(todo):
            print(f"[repeat] {i}/{len(todo)}, {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    result, lines = analyze(networks, units, rates, len(summary["seeds"]))
    result |= {"stored_run": stored_run, "settings": settings, "seeds": seeds, "run_dir": args.run_dir.as_posix(), "genomes_from": args.genomes_from.as_posix() if args.genomes_from else None}
    target = args.output_dir / "analysis.json"
    _write(target, result)
    write_provenance(target, provenance)
    (args.output_dir / "REPORT.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {target}", flush=True)


if __name__ == "__main__":
    main()
