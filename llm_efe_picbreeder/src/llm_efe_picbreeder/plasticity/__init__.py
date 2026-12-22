"""Paper 4 Plasticity-Frontier Engine (``llm_efe_picbreeder.plasticity``).

Clean, modular implementation of Paper 4 Theorems 1-4 and Suites C1-C3 for frozen
LLMs (``google/gemma-3-1b-pt`` and ``google/gemma-2-2b``):

  - ``trigger_routing``: Theorem 3 trigger/key routers (``GraceCosineBallGate``,
    ``SoftSAEDifferentialGate``, ``ShrinkageLDAGate``, ``HybridSAEKeyGate``) and
    Theorem 2 target-window exponential ``TokenDecayGate``.
  - ``dynamic_sae_graft``: Task-adaptive differential SAE atom recruitment,
    ``DynamicModularSAEGraft``, and Suite C3 unfrozen shared-bank architectures
    (``SharedBankUFR``, ``SharedBankRandomSparse``, ``SharedBankDense``).
  - ``kv_residual_graft``: Matched-trigger free-residual ``KVFreeResidualGraft``
    (rank ``r=1`` and ``r=4``) and ``MultiLayerGraftEnsemble``.
  - ``baselines_p4``: Continual editing baselines (``GRACEAdapter``, ``WISEAdapter``,
    and Paper 3 ``LoReFT``/``O-LoRA``/``LoRA`` wrappers).
  - ``stress_tasks_p4``: Deterministic SHA-256 zero-leakage Suites C1, C2 (12 tasks +
    4 conflicting pairs + 192 unseen paraphrases + 96 adversarial near-misses + N=16
    scaling probe), and C3.
  - ``dark_matter_audit``: Exact Pythagorean dark-matter decomposition, cross-block
    coherence, 2-pass BF16 + FP32 ``SafeTailEvaluator``, exact multi-seed statistics,
    and 48-token blind ``Pythia-160M``/``GPT-2`` fluency evaluation.
"""

from llm_efe_picbreeder.plasticity.baselines_p4 import (
    ContinualPEFTController,
    GRACEAdapter,
    PEFTKind,
    WISEAdapter,
    build_p4_lora,
    build_p4_loreft,
    build_p4_olora,
    compute_off_topic_kl_reg,
)
from llm_efe_picbreeder.plasticity.dark_matter_audit import (
    BlindCrossFamilyEvaluator,
    SafeTailEvaluator,
    assert_clean_report_text,
    compute_cross_block_coherence,
    compute_dark_matter_audit,
    compute_orthogonal_decomposition,
    exact_wilcoxon_signed_rank,
    full_paired_comparison,
    generate_grafted_with_decay,
    paired_bootstrap_ci,
    paired_sign_flip_test,
    summarize_seeds,
)
from llm_efe_picbreeder.plasticity.dynamic_sae_graft import (
    DynamicModularSAEGraft,
    SAELoaderKind,
    SAESpanTaskValueModule,
    SharedBankDense,
    SharedBankPlasticityRouter,
    SharedBankRandomSparse,
    SharedBankUFR,
    SharedTopology,
    compute_shared_bank_conduit_stats,
    compute_shared_bank_w2_grad_overlap,
    load_cached_sae,
    make_shared_bank_optimizer,
    recruit_differential_sae_atoms,
    recruit_nested_sae_atoms,
)
from llm_efe_picbreeder.plasticity.kv_residual_graft import (
    FreeResidualTaskValueModule,
    KVFreeResidualGraft,
    MultiLayerGraftEnsemble,
)
from llm_efe_picbreeder.plasticity.p4_runner_core import (
    atomic_write_json,
    build_p4_arg_parser,
    run_p4_cli,
    score_pre_registered_hypotheses,
)
from llm_efe_picbreeder.plasticity.stress_tasks_p4 import (
    NearMissProbeItem,
    StressTaskSpec,
    SuiteC1Stream,
    SuiteC2Stream,
    SuiteC3Stream,
    build_suite_c1_stream,
    build_suite_c2_stream,
    build_suite_c3_stream,
    verify_p4_zero_leakage,
)
from llm_efe_picbreeder.plasticity.trigger_routing import (
    AutoregressiveDecayContext,
    BaseTriggerGate,
    DecayMode,
    GraceCosineBallGate,
    GraceThresholdMode,
    HeldOpenSlotGate,
    HybridSAEKeyGate,
    LayerBackgroundStats,
    RoutingOutput,
    ShrinkageLDAGate,
    SoftSAEDifferentialGate,
    TokenDecayGate,
    fit_layer_background_stats,
    unit_norm_h,
)

__all__ = [
    "AutoregressiveDecayContext",
    "BaseTriggerGate",
    "BlindCrossFamilyEvaluator",
    "ContinualPEFTController",
    "DecayMode",
    "DynamicModularSAEGraft",
    "FreeResidualTaskValueModule",
    "GRACEAdapter",
    "GraceCosineBallGate",
    "GraceThresholdMode",
    "HeldOpenSlotGate",
    "HybridSAEKeyGate",
    "KVFreeResidualGraft",
    "LayerBackgroundStats",
    "MultiLayerGraftEnsemble",
    "NearMissProbeItem",
    "PEFTKind",
    "RoutingOutput",
    "SAELoaderKind",
    "SAESpanTaskValueModule",
    "SafeTailEvaluator",
    "SharedBankDense",
    "SharedBankPlasticityRouter",
    "SharedBankRandomSparse",
    "SharedBankUFR",
    "SharedTopology",
    "ShrinkageLDAGate",
    "SoftSAEDifferentialGate",
    "StressTaskSpec",
    "SuiteC1Stream",
    "SuiteC2Stream",
    "SuiteC3Stream",
    "TokenDecayGate",
    "WISEAdapter",
    "assert_clean_report_text",
    "atomic_write_json",
    "build_p4_arg_parser",
    "build_p4_lora",
    "build_p4_loreft",
    "build_p4_olora",
    "build_suite_c1_stream",
    "build_suite_c2_stream",
    "build_suite_c3_stream",
    "compute_cross_block_coherence",
    "compute_dark_matter_audit",
    "compute_off_topic_kl_reg",
    "compute_orthogonal_decomposition",
    "compute_shared_bank_conduit_stats",
    "compute_shared_bank_w2_grad_overlap",
    "exact_wilcoxon_signed_rank",
    "fit_layer_background_stats",
    "full_paired_comparison",
    "generate_grafted_with_decay",
    "load_cached_sae",
    "make_shared_bank_optimizer",
    "paired_bootstrap_ci",
    "paired_sign_flip_test",
    "recruit_differential_sae_atoms",
    "recruit_nested_sae_atoms",
    "run_p4_cli",
    "score_pre_registered_hypotheses",
    "summarize_seeds",
    "unit_norm_h",
    "verify_p4_zero_leakage",
]
