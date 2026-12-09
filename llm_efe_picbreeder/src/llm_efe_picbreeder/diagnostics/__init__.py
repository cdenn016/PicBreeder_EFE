"""Track-1 Weight-Space LayerizedDAG & Kumar / Lehman-Stanley UFR Diagnostics."""

from __future__ import annotations

from llm_efe_picbreeder.diagnostics.layerize_dag import (
    DifferentiableDAG,
    LayerizedDAG,
    LayerNeuronSpec,
    ReLUDAG,
    compute_field_psnr,
    compute_field_r2,
    train_dense_sgd_twin,
    train_relu_sgd_twin,
)
from llm_efe_picbreeder.diagnostics.ufr_suite import (
    ColumnSweepReport,
    ForgettingComparisonReport,
    ForgettingConditionResult,
    HiddenMapsPCAReport,
    PairedSeedStats,
    analyze_hidden_maps_and_pca,
    compute_fact_r,
    paired_seed_stats,
    run_active_column_sweeps,
    run_ufr_x_forgetting_suite,
    sample_layer_column_specs,
)

__all__ = [
    "ColumnSweepReport",
    "DifferentiableDAG",
    "ForgettingComparisonReport",
    "ForgettingConditionResult",
    "HiddenMapsPCAReport",
    "LayerNeuronSpec",
    "LayerizedDAG",
    "PairedSeedStats",
    "ReLUDAG",
    "analyze_hidden_maps_and_pca",
    "compute_fact_r",
    "compute_field_psnr",
    "compute_field_r2",
    "paired_seed_stats",
    "run_active_column_sweeps",
    "run_ufr_x_forgetting_suite",
    "sample_layer_column_specs",
    "train_dense_sgd_twin",
    "train_relu_sgd_twin",
]
