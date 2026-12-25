"""Structured run logging: JSONL telemetry, lineage graph, and safe atomic checkpointing."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any, Sequence

import torch

from efe_picbreeder.cppn.genome import ConnGene, Genome, NodeGene, NodeKind


def serialize_population(population: Sequence[Any]) -> list[dict[str, Any]]:
    """Serialize a list of ``Genome`` instances (or plain dicts) to plain dicts for safe saving."""
    out: list[dict[str, Any]] = []
    for item in population:
        if isinstance(item, Genome):
            out.append(item.to_dict())
        elif isinstance(item, dict):
            out.append(item)
        else:
            raise TypeError(f"Unsupported population entry type for serialization: {type(item).__name__}")
    return out


def deserialize_population(raw_pop: Sequence[Any]) -> list[Genome]:
    """Deserialize a checkpoint ``population`` list (plain dicts or legacy ``Genome`` objects)."""
    out: list[Genome] = []
    for item in raw_pop:
        if isinstance(item, Genome):
            out.append(item)
        elif isinstance(item, dict):
            out.append(Genome.from_dict(item))
        else:
            raise TypeError(f"Unsupported population entry type in checkpoint: {type(item).__name__}")
    return out


def _legacy_safe_globals() -> list[Any]:
    """Strict allowlist of project data classes permitted when loading legacy checkpoints."""
    allowed: list[Any] = [Genome, NodeGene, ConnGene, NodeKind, frozenset]
    try:
        from efe_picbreeder.engine.branching_archive import NicheEntry

        allowed.append(NicheEntry)
    except Exception:
        pass
    try:
        from efe_picbreeder.diagnostics.gallery import GenomeRecord

        allowed.append(GenomeRecord)
    except Exception:
        pass
    return allowed


def safe_load_checkpoint(
    path: str | Path,
    *,
    map_location: Any = "cpu",
    allow_legacy_safe_globals: bool = True,
    deserialize_genomes: bool = True,
) -> dict[str, Any]:
    """Load a PyTorch checkpoint safely with ``weights_only=True`` (VA-01).

    1. First attempts pure ``torch.load(..., weights_only=True)`` (plain dicts/tensors).
    2. If legacy pickled ``Genome``/``NicheEntry`` objects are present and
       ``allow_legacy_safe_globals=True``, retries with ``weights_only=True`` inside a
       strict ``torch.serialization.safe_globals(...)`` allowlist of project dataclasses
       (still blocking arbitrary pickle code execution).
    3. Converts dict-encoded ``payload["population"]`` entries back into ``Genome`` objects
       when ``deserialize_genomes=True``.
    """
    ckpt_path = Path(path)
    try:
        payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    except Exception as first_exc:
        if not allow_legacy_safe_globals:
            raise
        safe_ctx = getattr(torch.serialization, "safe_globals", None)
        if safe_ctx is None:
            raise first_exc
        with safe_ctx(_legacy_safe_globals()):
            payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)

    if isinstance(payload, dict) and deserialize_genomes:
        raw_pop = payload.get("population")
        if isinstance(raw_pop, (list, tuple)):
            payload = dict(payload)
            payload["population"] = deserialize_population(raw_pop)
    return payload


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


class RunLogger:
    """Manages per-run output directory, JSONL metrics, lineage tree, and checkpoints.

    Directory layout:
        <run_dir>/
            config.json
            metrics.jsonl
            lineage.json
            grids/gen_{t:04d}.png
            plots/summary.png
            plots/lineage.png
            checkpoints/gen_{t:04d}.pt
    """

    def __init__(self, run_dir: str | Path, config_dict: dict[str, Any] | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.grids_dir = self.run_dir / "grids"
        self.plots_dir = self.run_dir / "plots"
        self.checkpoints_dir = self.run_dir / "checkpoints"

        for d in (self.run_dir, self.grids_dir, self.plots_dir, self.checkpoints_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.lineage_path = self.run_dir / "lineage.json"
        self._lineage_records: list[dict[str, Any]] = []

        if config_dict is not None:
            _atomic_write_text(
                self.run_dir / "config.json",
                json.dumps(config_dict, indent=2, default=str),
            )

    def log_generation(self, record: dict[str, Any]) -> None:
        """Append one generation's scalar metrics to ``metrics.jsonl``."""
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def record_lineage(self, entries: list[dict[str, Any]], flush: bool = True) -> None:
        """Append selected-winner lineage entries and optionally write ``lineage.json``."""
        self._lineage_records.extend(entries)
        if flush:
            self.save_lineage()

    def save_lineage(self) -> None:
        """Atomically write full accumulated lineage records to ``lineage.json`` (VE-17)."""
        _atomic_write_text(
            self.lineage_path,
            json.dumps(self._lineage_records, indent=2, default=str),
        )

    @property
    def lineage(self) -> list[dict[str, Any]]:
        return self._lineage_records

    def save_checkpoint(self, generation: int, payload: dict[str, Any]) -> Path:
        """Atomically save a safe plain-dict checkpoint at ``checkpoints/gen_{generation:04d}.pt``."""
        path = self.checkpoints_dir / f"gen_{generation:04d}.pt"
        safe_payload = dict(payload)
        if "population" in safe_payload and isinstance(safe_payload["population"], (list, tuple)):
            safe_payload["population"] = serialize_population(safe_payload["population"])
        tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        torch.save(safe_payload, tmp_path)
        os.replace(tmp_path, path)
        return path

    def start_fresh(self) -> None:
        """Drop the metrics rows and generation checkpoints that an earlier run left in this directory.

        Called by a runner that starts at generation 0: :meth:`log_generation` appends, so the rows of both
        runs would be averaged, and a checkpoint of a longer earlier run would pass for this run's last one.
        """
        self.truncate_from_gen(0)
        for stale in sorted(self.checkpoints_dir.glob("gen_*.pt")):
            stale.unlink()

    def load_metrics(self) -> list[dict[str, Any]]:
        """Read all valid logged generation records from ``metrics.jsonl`` (VE-17 / B2)."""
        if not self.metrics_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.metrics_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(json.loads(stripped))
                except json.JSONDecodeError:
                    warnings.warn(
                        f"Ignoring malformed JSONL line {line_no} in {self.metrics_path}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
        return records

    def truncate_from_gen(self, start_gen: int) -> int:
        """Remove any rows in ``metrics.jsonl`` with ``gen >= start_gen`` atomically.

        Called during ``--resume`` so resumed generations never duplicate existing
        JSONL entries, and repairs any torn/malformed lines or missing trailing
        newline (B2). Returns the number of valid rows removed.
        """
        if not self.metrics_path.exists():
            return 0
        cutoff = int(start_gen)
        raw_text = self.metrics_path.read_text(encoding="utf-8")
        missing_trailing_nl = bool(raw_text) and not raw_text.endswith("\n")
        saw_malformed = False
        records: list[dict[str, Any]] = []
        for line_no, line in enumerate(raw_text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError:
                saw_malformed = True
                warnings.warn(
                    f"Removing malformed JSONL line {line_no} in {self.metrics_path}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
        kept: list[dict[str, Any]] = []
        for rec in records:
            gen_val = rec.get("gen", rec.get("generation", None))
            try:
                if gen_val is not None and int(gen_val) >= cutoff:
                    continue
            except (TypeError, ValueError):
                pass
            kept.append(rec)
        removed = len(records) - len(kept)
        if removed > 0 or saw_malformed or missing_trailing_nl:
            lines = "".join(json.dumps(rec, default=str) + "\n" for rec in kept)
            _atomic_write_text(self.metrics_path, lines)
        return removed
