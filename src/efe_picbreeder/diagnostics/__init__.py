"""Diagnostics, telemetry metrics, structured logging, and visualization."""

from efe_picbreeder.diagnostics.logger import RunLogger
from efe_picbreeder.diagnostics.metrics import (
    compute_cppn_complexity,
    effective_parent_count,
    effective_rank,
    koleo_entropy,
    mean_pairwise_cosine_distance,
    revisit_rate,
)
from efe_picbreeder.diagnostics.visualize import (
    save_generation_grid,
    save_lineage_tree,
    save_summary_dashboard,
)

__all__ = [
    "RunLogger",
    "compute_cppn_complexity",
    "effective_parent_count",
    "effective_rank",
    "koleo_entropy",
    "mean_pairwise_cosine_distance",
    "revisit_rate",
    "save_generation_grid",
    "save_lineage_tree",
    "save_summary_dashboard",
]
