"""What the run files of the observer and score comparisons of Paper 2 hold beside their metrics.

A run file names the code and the frozen artifact it was made with (``code_record``). The texts of its archive and their
vectors are stored next to it, so that an archive can be scored again and archives of different size can be compared at a
common number of texts. The record is not part of the fingerprint that decides whether a run can be resumed; runs of
different code are counted at aggregation and named in the report.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch

from efe_picbreeder.provenance import code_diff_sha256, file_sha256, git_commit


def code_record(repo_root: Path, artifact: Path) -> dict[str, Any]:
    """Commit, hash of uncommitted code changes (``None`` if there are none), and hash of the frozen artifact."""
    return {
        "git_commit": git_commit(repo_root),
        "code_diff_sha256": code_diff_sha256(repo_root),
        "artifact_sha256": file_sha256(artifact),
    }


def group_by_code(runs: dict[str, dict[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    """The runs ``runs[arm][seed]`` grouped by their ``code_record``, which is ``None`` for files that hold none."""
    groups: dict[str, dict[str, Any]] = {}
    for arm, by_seed in runs.items():
        for seed, run in by_seed.items():
            record = run.get("code_record")
            group = groups.setdefault(json.dumps(record, sort_keys=True), {"code_record": record, "runs": []})
            group["runs"].append(f"{arm}_seed{seed}")
    return list(groups.values())


def code_line(groups: list[dict[str, Any]]) -> str:
    """One report line on the code that made the runs, with a warning if they were not all made by the same code."""

    def name(group: dict[str, Any]) -> str:
        record = group["code_record"]
        if record is None:
            return "not recorded"
        changed = " with uncommitted changes" if record["code_diff_sha256"] else ""
        return f"commit {record['git_commit'][:8]}{changed}, artifact {record['artifact_sha256'][:8]}"

    if len(groups) == 1:
        return f"- **Code of the runs:** {name(groups[0])}."
    return "- **WARNING: the runs were made by different code or artifacts:** " + "; ".join(f"{name(g)}: {len(g['runs'])} runs" for g in groups) + "."


def save_archive_vectors(run_file: Path, vectors: dict[str, Any]) -> str:
    """Write the archived texts and their vectors next to ``run_file`` and return the name of the new file."""
    path = run_file.with_name(f"{run_file.stem}_archive.pt")
    tmp = path.with_name(path.name + ".tmp")
    torch.save(vectors, tmp)
    os.replace(tmp, path)
    return path.name


def load_archive_vectors(runs_dir: Path, runs: dict[str, dict[int, dict[str, Any]]]) -> dict[str, dict[int, torch.Tensor]]:
    """``z_white`` ``(N, d)`` of every run whose file names stored vectors.

    Run files can be copied into another folder without their vectors; such a run is left out, with a printed note.
    """
    vectors: dict[str, dict[int, torch.Tensor]] = {arm: {} for arm in runs}
    for arm, by_seed in runs.items():
        for seed, run in by_seed.items():
            name = run.get("archive_vectors_file")
            if name and (runs_dir / name).exists():
                vectors[arm][seed] = torch.load(runs_dir / name, map_location="cpu", weights_only=True)["z_white"]
            elif name:
                print(f"[archive vectors] {name} is not in the runs folder; the comparison at equal size leaves this run out", flush=True)
    return vectors
