"""Option C / Track 2A Deepity-Cure Substrate: SAE Concept Scrubber + Base-LLM Mutator."""

from llm_efe_picbreeder.substrates.track2_llm_mutator.llm_mutator import (
    BaseLLMMutator,
    DEFAULT_NEUTRAL_SEEDS,
    LLMMutatorConfig,
    MUTATION_OPERATOR_PREFIXES,
    PropositionGenome,
    PropositionIDTracker,
    build_llm_mutator_hooks,
    clean_generated_proposition,
    count_proposition_words,
    localized_proposition_edit,
    split_proposition_clauses,
    verify_zero_prompt_trigger_leakage,
)
from llm_efe_picbreeder.substrates.track2_llm_mutator.sae_scrubber import (
    CODE_FORMAT_AND_MARKUP,
    FOREIGN_OR_NONWORD_TOKENS,
    GENERIC_DISCOURSE_FILLERS,
    MORPHOLOGICAL_AFFIXES_AND_FRAGMENTS,
    SAEScrubConfig,
    ScrubbedConceptReport,
    ScrubbedFeatureAudit,
    _is_whole_semantic_word,
    is_whole_semantic_word,
    load_and_scrub_phase0_bank,
    load_phase0_bank_readonly,
    scrub_concept_bank,
)

__all__ = [
    # sae_scrubber
    "CODE_FORMAT_AND_MARKUP",
    "FOREIGN_OR_NONWORD_TOKENS",
    "GENERIC_DISCOURSE_FILLERS",
    "MORPHOLOGICAL_AFFIXES_AND_FRAGMENTS",
    "SAEScrubConfig",
    "ScrubbedConceptReport",
    "ScrubbedFeatureAudit",
    "_is_whole_semantic_word",
    "is_whole_semantic_word",
    "load_and_scrub_phase0_bank",
    "load_phase0_bank_readonly",
    "scrub_concept_bank",
    # llm_mutator
    "BaseLLMMutator",
    "DEFAULT_NEUTRAL_SEEDS",
    "LLMMutatorConfig",
    "MUTATION_OPERATOR_PREFIXES",
    "PropositionGenome",
    "PropositionIDTracker",
    "build_llm_mutator_hooks",
    "clean_generated_proposition",
    "count_proposition_words",
    "localized_proposition_edit",
    "split_proposition_clauses",
    "verify_zero_prompt_trigger_leakage",
]
