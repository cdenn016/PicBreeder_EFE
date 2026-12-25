"""EFE-Picbreeder: Expected Free Energy / BALD-driven automated Picbreeder."""

from efe_picbreeder.provenance import note_started_script

note_started_script()  # before anything else is imported: stops a script that runs with another checkout's package

from efe_picbreeder.config import (  # noqa: E402
    BranchingConfig,
    CPPNConfig,
    DiagnosticsConfig,
    EncoderConfig,
    EvolutionConfig,
    ExperimentConfig,
    NEATConfig,
    ObserverConfig,
    SelectionConfig,
    load_config,
    resolve_device,
    save_config,
    seed_everything,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BranchingConfig",
    "CPPNConfig",
    "DiagnosticsConfig",
    "EncoderConfig",
    "EvolutionConfig",
    "ExperimentConfig",
    "NEATConfig",
    "ObserverConfig",
    "SelectionConfig",
    "load_config",
    "resolve_device",
    "save_config",
    "seed_everything",
]
