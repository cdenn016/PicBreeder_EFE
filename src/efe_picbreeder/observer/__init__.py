"""Online Bayesian observers and baseline critics for EFE-Picbreeder."""

from efe_picbreeder.observer.base import BaseObserver, ObserverScores, slice_encoded_batch
from efe_picbreeder.observer.baselines import (
    JitterMatchedKnnObserver,
    KnnNoveltyObserver,
    PixelSurprisalObserver,
    RandomObserver,
)
from efe_picbreeder.observer.exact_gp import ExactGpObserver
from efe_picbreeder.observer.replay import StratifiedReplayBuffer
from efe_picbreeder.observer.rff_blr import RffBlrObserver
from efe_picbreeder.observer.rnd_ensemble import RndEnsembleObserver
from efe_picbreeder.observer.semantic_efe import (
    ABSTRACT_CONTROL_LABELS_10,
    ABSTRACT_CONTROL_PROMPTS_10,
    CONCRETE_CONCEPT_LABELS_64,
    CONCRETE_CONCEPT_PROMPTS_64,
    EoTSemanticBatchDetails,
    EoTSemanticEfeObserver,
    compute_broad_log_odds,
    compute_eot_pragmatic_utility,
)

__all__ = [
    "ABSTRACT_CONTROL_LABELS_10",
    "ABSTRACT_CONTROL_PROMPTS_10",
    "BaseObserver",
    "CONCRETE_CONCEPT_LABELS_64",
    "CONCRETE_CONCEPT_PROMPTS_64",
    "EoTSemanticBatchDetails",
    "EoTSemanticEfeObserver",
    "ExactGpObserver",
    "JitterMatchedKnnObserver",
    "KnnNoveltyObserver",
    "ObserverScores",
    "PixelSurprisalObserver",
    "RandomObserver",
    "RffBlrObserver",
    "RndEnsembleObserver",
    "StratifiedReplayBuffer",
    "compute_broad_log_odds",
    "compute_eot_pragmatic_utility",
    "slice_encoded_batch",
]
