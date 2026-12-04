"""Structured run logging: JSONL telemetry, lineage graph, and checkpointing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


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
            with (self.run_dir / "config.json").open("w", encoding="utf-8") as f:
                json.dump(config_dict, f, indent=2, default=str)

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
        """Write full accumulated lineage records to ``lineage.json``."""
        with self.lineage_path.open("w", encoding="utf-8") as f:
            json.dump(self._lineage_records, f, indent=2, default=str)

    @property
    def lineage(self) -> list[dict[str, Any]]:
        return self._lineage_records

    def save_checkpoint(self, generation: int, payload: dict[str, Any]) -> Path:
        """Save a PyTorch checkpoint at ``checkpoints/gen_{generation:04d}.pt``."""
        path = self.checkpoints_dir / f"gen_{generation:04d}.pt"
        torch.save(payload, path)
        return path

    def load_metrics(self) -> list[dict[str, Any]]:
        """Read all logged generation records from ``metrics.jsonl``."""
        if not self.metrics_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.metrics_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def truncate_from_gen(self, start_gen: int) -> int:
        """Remove any rows in ``metrics.jsonl`` with ``gen >= start_gen``.

        Called during ``--resume`` so resumed generations never duplicate existing
        JSONL entries. Returns the number of rows removed.
        """
        if not self.metrics_path.exists():
            return 0
        cutoff = int(start_gen)
        records = self.load_metrics()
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
        if removed > 0:
            with self.metrics_path.open("w", encoding="utf-8") as f:
                for rec in kept:
                    f.write(json.dumps(rec, default=str) + "\n")
        return removed
