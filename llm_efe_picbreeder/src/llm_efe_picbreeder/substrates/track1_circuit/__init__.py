"""Track 1: Weight-Space FER-Teacher -> UFR-Student Neural Circuit Substrates.

Provides:
- ``concept_routing_dag``: Goal-free unlabeled-field NEAT student evolving over
  frozen early-layer whitened corpus coordinates against curated mid-to-late
  Teacher SAE concept fields (split-corpus EoT with ddof=0 + frozen-whitened
  RFF-BLR BatchBALD + symmetric MultiNicheBranchingArchive + Cascading bursts).
- ``algo_symbol_circuit``: Corpus-independent controlled modular algebraic /
  Boolean-arithmetic circuit companion for weight-space UFR verification.
"""

from __future__ import annotations

from llm_efe_picbreeder.substrates.track1_circuit.concept_routing_dag import (
    TRACK1_ACTIVATION_FNS,
    TRACK1_ACTIVATION_NAME_TO_ID,
    TRACK1_ACTIVATION_NAMES,
    TeacherConceptDataset,
    Track1CircuitEvaluator,
    Track1EvolutionConfig,
    Track1EvolutionResult,
    Track1FieldScorer,
    create_initial_track1_genome,
    extract_teacher_corpus_dataset,
    load_multidomain_corpus,
    make_synthetic_teacher_dataset,
    mutate_track1_genome,
    reproduce_track1_population,
    run_track1_evolution,
    validate_dag_invariants,
)

__all__ = [
    "TRACK1_ACTIVATION_FNS",
    "TRACK1_ACTIVATION_NAMES",
    "TRACK1_ACTIVATION_NAME_TO_ID",
    "TeacherConceptDataset",
    "Track1CircuitEvaluator",
    "Track1EvolutionConfig",
    "Track1EvolutionResult",
    "Track1FieldScorer",
    "create_initial_track1_genome",
    "extract_teacher_corpus_dataset",
    "load_multidomain_corpus",
    "make_synthetic_teacher_dataset",
    "mutate_track1_genome",
    "reproduce_track1_population",
    "run_track1_evolution",
    "validate_dag_invariants",
]
