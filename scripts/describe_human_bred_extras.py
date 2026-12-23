r"""Three described readings beside the tests of protocol 8 (human-bred networks, Paper 1). They decide nothing.

Specification: "Added on 22 December, still before any run" in section 8 of ``docs/hypotheses_2026-12-21_protocols.md``.

(a) The composite of the neutral growths over the rewirings of the same network. With $\bar g_i$ and $\bar r_i$ the means
of the growths and rewirings of network $i$ and $s$ the pooled SD within rewirings, all per component,

$$ z_i = \frac{\bar g_i - \bar r_i}{s}, $$

averaged over the four components of the composite: the unit of the primary outcome.
(b) The number of bred networks whose composite lies below the mean of their own rewirings, and the SD of that lead over
founding roots beside its mean.
(c) The primary outcome of stage 2 on the networks whose rewirings all have a first-tier task, since a bred network is
admitted with such a task only.

Input: the finished folders of ``run_human_bred_control.py`` and ``analyze_human_bred_forgetting.py``. Each part needs the
``analysis.json`` of its stage, whose checks are named first; a stage without one is reported as not read. The leads of the
networks are computed again from the stored units and must equal those of the analysis, else the script stops. Means carry
95% t intervals over founding roots and no p-value. Output: ``extra_readings.json`` with a provenance sidecar.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_human_bred_forgetting as forgetting  # noqa: E402
import run_human_bred_control as control  # noqa: E402
from efe_picbreeder.diagnostics.factorial_ufr import write_json_atomic  # noqa: E402
from efe_picbreeder.provenance import build_provenance, file_sha256, write_provenance  # noqa: E402
from efe_picbreeder.stats import paired_t_interval, sample_sd  # noqa: E402

DEFAULT_CONTROL = "outputs/paper1/human_bred_control"
DEFAULT_FORGETTING = forgetting.DEFAULT_OUTPUT
DEFAULT_OUTPUT = "outputs/paper1/human_bred_extras/extra_readings.json"
SAME = 1e-9  # largest difference between a lead computed again and the stored one


def described(values: Sequence[float], roots: Sequence[str]) -> dict[str, Any] | None:
    """Mean over founding roots with a 95% t interval; ``None`` below two roots."""
    by_root = control.root_means(np.asarray(values, dtype=np.float64)[:, None], roots)[:, 0] if len(values) else np.empty(0)
    if len(by_root) < 2:
        return None
    lo, hi = paired_t_interval(by_root)
    return {"networks": len(values), "roots": len(by_root), "mean": float(by_root.mean()), "sd": sample_sd(by_root), "ci_low": lo, "ci_high": hi}


def _require_same(again: Mapping[str, float], stored: Mapping[str, float], what: str) -> None:
    if set(again) != set(stored) or any(abs(again[k] - stored[k]) > SAME for k in stored):
        raise SystemExit(f"{what}: the leads computed from the units differ from those of analysis.json; run the analysis again.")


def growths_over_rewirings(growths: np.ndarray, rewirings: np.ndarray) -> np.ndarray:
    """Composite of the mean growth over the rewirings, ``(n,)``, from components toward reuse ``(n, J, 4)``."""
    return control.excess(growths.mean(axis=1), rewirings)[0].mean(axis=1)


def read_control(folder: Path) -> dict[str, Any]:
    """Readings (a) and (b)."""
    analysis, sample = (control._json(folder / name) for name in ("analysis.json", "sample.json"))
    units = [control._json(folder / "units" / f"{n['id']}.json") for n in sample["networks"]]
    kept = [(n, u) for n, u in zip(sample["networks"], units, strict=True) if control.is_complete(u)]
    roots = [n["root"] for n, _ in kept]
    x = control.arrays([u for _, u in kept], control.components)
    lead = control.excess(x["network"], x["rewirings"])[0].mean(axis=1)  # (n,)
    _require_same({n["id"]: float(v) for (n, _), v in zip(kept, lead)},
                  {k: v["rewirings"] for k, v in analysis["composite_by_network"].items()}, "stage 1")
    own = described(lead, roots)
    return {"failed_checks": analysis["failed_checks"], "departures": analysis["departures"],
            "growths_over_rewirings": described(growths_over_rewirings(x["growths"], x["rewirings"]), roots),
            "below_own_rewirings": {"networks": int((lead < 0.0).sum()), "of": len(lead), "lead": own}}


def read_forgetting(folder: Path) -> dict[str, Any]:
    """Reading (c). Leads are in decades, positive if the bred network forgets less."""
    analysis = control._json(folder / "analysis.json")
    sweeps, forget, units, problems = forgetting.load_run(folder)
    if problems:
        raise SystemExit("stage 2 cannot be read:\n  " + "\n  ".join(problems))
    cycles, wanted = int(forget["settings"]["cycles"]), int(forget["settings"]["rewired_per_genome"])
    root = {u["name"]: u["root"] for u in sweeps["units"] if u["group"] == "human_bred"}
    leads, first_tier = {}, []
    for (group, name), unit in units.items():
        rewired = [u for (g, _), u in units.items() if g == "rewired" and u["parent"] == name]
        if group != "human_bred" or len(rewired) != wanted:
            continue
        leads[name] = float(np.mean([forgetting.log_error(u, cycles) for u in rewired])) - forgetting.log_error(unit, cycles)
        if all(u["tier"] == 1 for u in rewired):
            first_tier.append(name)
    _require_same({n: -v for n, v in leads.items()}, analysis["differences"]["rewirings"], "stage 2")
    return {"failed_checks": analysis["failed_checks"], "departures": analysis["departures"], "networks_with_both_rewirings": len(leads),
            "first_tier_rewirings": described([leads[n] for n in first_tier], [root[n] for n in first_tier]), "first_tier_networks": len(first_tier)}


def _status(part: Mapping[str, Any]) -> str:
    return ((f"[NOT VALID AS IT STANDS: {', '.join(part['failed_checks'])} failed]" if part["failed_checks"] else "no check failed")
            + (f" [NOT THE PROTOCOL: {'; '.join(part['departures'])}]" if part["departures"] else ""))


def report_lines(readings: Mapping[str, Any], folders: Mapping[str, Path]) -> list[str]:
    lines = ["Described beside the tests of protocol 8; nothing here enters a verdict."]
    one, two = readings["control"], readings["forgetting"]
    if one is None:
        lines.append(f"STAGE 1 not read: no analysis.json in {folders['control']}")
    else:
        g, b = one["growths_over_rewirings"], one["below_own_rewirings"]
        lines += [f"STAGE 1, {_status(one)}",
                  "(a) composite of the neutral growths over the rewirings: " + ("not computed, fewer than two founding roots" if g is None else
                  f"{g['mean']:+.3f} SD [{g['ci_low']:+.3f}, {g['ci_high']:+.3f}], SD {g['sd']:.3f}, {g['networks']} networks of {g['roots']} founding roots"),
                  f"(b) bred networks below the mean of their rewirings: {b['networks']} of {b['of']}"
                  + ("" if b["lead"] is None else f"; lead {b['lead']['mean']:+.3f} SD, SD of the lead over founding roots {b['lead']['sd']:.3f}")]
    if two is None:
        lines.append(f"STAGE 2 not read: no analysis.json in {folders['forgetting']}")
    else:
        c = two["first_tier_rewirings"]
        lines += [f"STAGE 2, {_status(two)}",
                  f"(c) networks whose rewirings all have a first-tier task, {two['first_tier_networks']} of {two['networks_with_both_rewirings']}: "
                  + ("not computed, fewer than two founding roots" if c is None else
                     f"lead {c['mean']:+.3f} decades [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}], i.e. factor {10**c['mean']:.2f} "
                     f"[{10**c['ci_low']:.2f}, {10**c['ci_high']:.2f}], {c['roots']} founding roots")]
    return lines


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--control-dir", type=control._path, default=DEFAULT_CONTROL, help="Folder of stage 1; read only.")
    p.add_argument("--forgetting-dir", type=control._path, default=DEFAULT_FORGETTING, help="Folder of stage 2; read only.")
    p.add_argument("--output", type=control._path, default=DEFAULT_OUTPUT, help="JSON file to write, outside the two folders.")
    args = p.parse_args(argv)
    folders = {"control": args.control_dir, "forgetting": args.forgetting_dir}
    if any(args.output.resolve().is_relative_to(d.resolve()) for d in folders.values()):
        raise SystemExit("--output lies in a folder of the runs; choose another place.")
    done = {k: d / "analysis.json" for k, d in folders.items() if (d / "analysis.json").exists()}
    if not done:
        raise SystemExit("run the analyses first, since they hold the checks; no analysis.json in\n  " + "\n  ".join(map(str, folders.values())))
    readers = {"control": read_control, "forgetting": read_forgetting}
    readings = {k: readers[k](d) if k in done else None for k, d in folders.items()}
    lines = report_lines(readings, folders)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output, {"experiment": "human_bred_extras", **readings, "lines": lines})
    write_provenance(args.output, build_provenance({"same": SAME}, repo_root=REPO_ROOT, upstream={k: file_sha256(f) for k, f in done.items()}))
    print("\n".join(lines))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
