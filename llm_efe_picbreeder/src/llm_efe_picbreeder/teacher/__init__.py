"""Frozen LLM + PureTorchSAE teacher components for LLM Latent-Space Picbreeder."""

from llm_efe_picbreeder.teacher.concept_curator import (
    CuratedConceptBank,
    CurationConfig,
    DiffMeanProbeBank,
    curate_concept_bank,
    fit_diffmean_probes,
)
from llm_efe_picbreeder.teacher.discrete_eot import (
    DEFAULT_EOT_WRAPPERS_V2,
    DEFAULT_EOT_WRAPPERS_V3,
    DEFAULT_EOT_WRAPPERS_V5,
    MultiViewEoTBatch,
    MultiWrapperDiscreteEoT,
    NaturalnessConfig,
    compute_aleatoric_variance,
    compute_ngram_repetition,
    compute_r_nat,
    compute_rkhs_eot_variance,
    compute_u_eot_sd,
    compute_zlib_ratio,
)
from llm_efe_picbreeder.teacher.llm_sae_encoder import (
    LLMTeacherSAEEncoder,
    PrefixKVCache,
    TeacherEncodedBatch,
    trimmed_top_q_pool,
)
from llm_efe_picbreeder.teacher.pure_sae import (
    PureTorchSAE,
    SAEMetadata,
    load_chanind_matryoshka_sae,
    load_gemma_scope1_sae,
    load_gemma_scope2_sae,
    load_jbloom_gpt2_sae,
)
from llm_efe_picbreeder.teacher.whitening import (
    FrozenWhiteningProjection,
    IsotropyDiagnostics,
    compute_isoscore,
    compute_isotropy_diagnostics,
    compute_rbf_gram_erank,
)

__all__ = [
    "CuratedConceptBank",
    "CurationConfig",
    "DEFAULT_EOT_WRAPPERS_V2",
    "DEFAULT_EOT_WRAPPERS_V3",
    "DEFAULT_EOT_WRAPPERS_V5",
    "DiffMeanProbeBank",
    "FrozenWhiteningProjection",
    "IsotropyDiagnostics",
    "LLMTeacherSAEEncoder",
    "MultiViewEoTBatch",
    "MultiWrapperDiscreteEoT",
    "NaturalnessConfig",
    "PrefixKVCache",
    "PureTorchSAE",
    "SAEMetadata",
    "TeacherEncodedBatch",
    "compute_aleatoric_variance",
    "compute_isoscore",
    "compute_isotropy_diagnostics",
    "compute_ngram_repetition",
    "compute_r_nat",
    "compute_rbf_gram_erank",
    "compute_rkhs_eot_variance",
    "compute_u_eot_sd",
    "compute_zlib_ratio",
    "curate_concept_bank",
    "fit_diffmean_probes",
    "load_chanind_matryoshka_sae",
    "load_gemma_scope1_sae",
    "load_gemma_scope2_sae",
    "load_jbloom_gpt2_sae",
    "trimmed_top_q_pool",
]
