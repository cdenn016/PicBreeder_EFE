"""Typed configuration dataclasses, YAML I/O, device resolution, and deterministic seeding."""

from __future__ import annotations

import dataclasses
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


@dataclass
class CPPNConfig:
    """Configuration for CPPN spatial grid, output mode, and activation set."""

    render_size: int = 112
    color_mode: str = "rgb"  # "rgb", "hsv", or "picbreeder_hsv"
    num_inputs: int = 4  # (x, y, d, b)
    num_outputs: int = 3  # (r, g, b) or (h, s, v)
    activations: list[str] = field(
        default_factory=lambda: [
            "gaussian",
            "sin",
            "cos",
            "tanh",
            "sigmoid",
            "abs",
            "identity",
        ]
    )
    init_hidden_nodes: int = 2
    init_weight_std: float = 1.0
    init_bias_std: float = 0.5
    activation_preset: str = "default"  # "default" or "picbreeder" (Kumar et al. 2025 App. A.1)
    radial_scale: float = 1.0  # 1.0 (default) or 1.4 (Kumar et al. 2025 App. A.2)


@dataclass
class NEATConfig:
    """Configuration for NEAT structural mutations, crossover, and delta-speciation."""

    weight_mutate_rate: float = 0.8
    weight_mutate_power: float = 0.3
    weight_replace_rate: float = 0.1
    weight_min: float = -5.0
    weight_max: float = 5.0

    bias_mutate_rate: float = 0.5
    bias_mutate_power: float = 0.25
    bias_replace_rate: float = 0.05
    bias_min: float = -3.0
    bias_max: float = 3.0

    activation_mutate_rate: float = 0.15
    add_conn_rate: float = 0.15
    add_node_rate: float = 0.08
    toggle_conn_rate: float = 0.05
    crossover_rate: float = 0.5

    max_nodes: int = 64
    max_conns: int = 256

    # Compatibility distance: delta = c1*E/N + c2*D/N + c3*W_bar
    compat_c1: float = 1.0
    compat_c2: float = 1.0
    compat_c3: float = 0.4
    compat_threshold: float = 2.0
    target_species: int = 6
    compat_threshold_step: float = 0.1
    compat_threshold_min: float = 0.3
    compat_threshold_max: float = 8.0
    elitism: int = 2
    use_species_sharing: bool = True
    # Crossover of two parents with equal scores: the genes that only one of them has come from both (True, as in
    # the stored runs) or from one parent drawn at random (False). It decides every crossover under random selection.
    tie_inherits_both: bool = True


@dataclass
class SelectionConfig:
    """Configuration for scale-invariant Boltzmann parent selection."""

    mode: str = "boltzmann"  # "boltzmann" or "uniform"
    num_parents: int = 8  # M winners selected per generation
    beta: float = 2.0  # inverse temperature on z-scored BALD
    adaptive_beta: bool = False  # if True, solve beta_t via bisection so N_eff = M
    eps: float = 1e-8


@dataclass
class EncoderConfig:
    """Configuration for the frozen perceptual encoder phi(o)."""

    backend: str = "dinov2"  # "dinov2", "clip", "dinov2_clip", "pixel"
    model_name: str = "facebook/dinov2-small"
    dinov2_pool: str = "cls"  # "cls" or "cls_mean"
    pixel_downsample_size: int = 32
    pixel_normalize: bool = False  # False preserves distinct solid grayscales (VC-01)
    use_amp_bf16: bool = True
    cpu_bf16: bool = True
    # Spatial-jitter empirical aleatoric variance coefficient:
    # sigma^2_alea(o) = observer.sigma0_sq + alpha_jit * (1/V) * sum_v ||z(T_v(o)) - z_bar(o)||_2^2
    alpha_jit: float = 2.0
    jitter_views: int = 2
    jitter_max_shift_px: float = 1.0


@dataclass
class ObserverConfig:
    """Configuration for the online Bayesian observer q_t(theta) and baselines."""

    kind: str = "rff_blr"  # "rff_blr", "rnd_ensemble", "knn_novelty", "pixel_surprisal", "random", "eot_semantic_efe"

    # Option C: Multi-Scale RFF-BLR / Exact Online GP
    rff_dim: int = 1024
    rff_lengthscales: list[float] = field(default_factory=lambda: [0.4, 0.8, 1.4])
    prior_precision: float = 1.0  # lambda in Lambda_0 = lambda * I_p
    cholesky_refresh_interval: int = 50
    preseed_trivial: bool = True
    sigma0_sq: float = 0.05

    # Option B: Anchored Heteroscedastic RND Ensemble
    ensemble_size: int = 5  # K
    rnd_hidden_dim: int = 256
    rnd_out_dim: int = 64  # m
    prior_scale: float = 1.0  # alpha_prior for randomized prior p_k(z)
    beta_nll: float = 0.5
    lambda_anc: float = 1e-3
    sigma_sq_min: float = 1e-2
    sigma_sq_max: float = 10.0
    ensemble_lr: float = 1e-3
    update_steps: int = 15
    batch_size: int = 32
    use_replay: bool = True
    max_archive_size: int = 10_000  # B_max (reservoir sampled)
    replay_new_fraction: float = 0.5

    # Baseline A/B: Pixel surprisal & k-NN novelty
    knn_k: int = 15
    knn_metric: str = "cosine"  # "cosine" or "l2"
    pixel_surprisal_static: bool = False
    pixel_surprisal_bottleneck_dim: int = 32
    pixel_surprisal_lr: float = 1e-3
    pixel_surprisal_update_steps: int = 5

    # Phase 10: EoT-Hardened Semantic EFE pragmatic prior parameters
    lambda_epi: float = 1.0
    lambda_prag: float = 1.0
    use_eot: bool = True
    tau: float = 20.0
    gamma_amb: float = 50.0
    # Epistemic term of the semantic observer: "rff" (rff_dim random features, as in the stored runs) or "exact" (the
    # Gaussian process with the same kernel, prior and noise). The features saturate once the winners outnumber them, and
    # exact copies of old winners then no longer score low. "exact" keeps an N x N factor of the N winners in memory and in
    # every checkpoint: 1.2 GB at 12,000 winners, 4.6 GB at 24,000.
    epistemic_kernel: str = "rff"

    # Offspring expected free energy: view noise taken off the spectrum of the measured displacements. False subtracts
    # 2 sigma_a^2 / V after the division by the leverage normalizer (stored runs); True the noise of a difference of two
    # single views, 2 sigma_a^2, before it, and takes the same noise out of the scales of the children. Read by
    # scripts/run_efe_offspring.py.
    offspring_single_view_noise: bool = False


@dataclass
class BranchingConfig:
    """Configuration for Phase 10 Multi-Niche Picbreeder Branching Archive."""

    margin_threshold: float = 0.0
    elites_per_niche: int = 3
    max_frontier_size: int = 64
    branch_interval: int = 5
    branch_inject_count: int = 3
    branch_children_per_parent: int = 2
    showcase_tile_size: int = 512
    showcase_max_items: int = 16
    # True keeps out of the frontier pool a genome whose genotype the pool already holds under another id.
    reject_frontier_copies: bool = False
    # True assigns species before the genomes are archived. False archives first, as in the stored runs: a crossover
    # child then enters the archive without a species and, as a branch parent, is not mated within its own.
    speciate_before_archive: bool = False
    # True gives archived branch parents the top winner's score and, in that generation, draws one parent of a tie at
    # random for the unmatched genes. False ranks them above every current winner, as in the stored runs, so that a
    # child of an archived and a current parent gets no gene that only the current one has.
    archived_parents_tie: bool = False


@dataclass
class EvolutionConfig:
    """Top-level evolutionary loop budget."""

    pop_size: int = 64
    generations: int = 300
    seed: int = 0
    device: str = "auto"  # "auto", "cpu", "cuda"


@dataclass
class DiagnosticsConfig:
    """Logging, checkpointing, and visualization cadence."""

    output_dir: str = "runs"
    exp_name: str = "default_rff_dinov2"
    grid_interval: int = 25
    checkpoint_interval: int = 50
    revisit_min_gen_gap: int = 20
    revisit_cos_threshold: float = 0.95
    # True keeps each archive row's nearest distance for the KoLeo entropy instead of forming the whole Gram matrix
    # every generation. The value can differ from the stored runs' in the last bits.
    incremental_koleo: bool = False


# Fields that are newer than the stored runs, with the value that describes those runs. ``ExperimentConfig.to_dict``
# leaves them out at that value, so that the fingerprints of stored runs, which hash the whole config, still match.
# A script that hashes a config must therefore hash ``cfg.to_dict()`` and not the object.
_LATER_FIELDS: tuple[tuple[str, str, Any], ...] = (
    ("neat", "tie_inherits_both", True),
    ("observer", "offspring_single_view_noise", False),
    ("observer", "epistemic_kernel", "rff"),
    ("branching", "reject_frontier_copies", False),
    ("branching", "speciate_before_archive", False),
    ("branching", "archived_parents_tie", False),
    ("diagnostics", "incremental_koleo", False),
)


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""

    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    cppn: CPPNConfig = field(default_factory=CPPNConfig)
    neat: NEATConfig = field(default_factory=NEATConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    observer: ObserverConfig = field(default_factory=ObserverConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    branching: BranchingConfig = field(default_factory=BranchingConfig)

    def to_dict(self) -> dict[str, Any]:
        """All fields as a nested dict, without the ``_LATER_FIELDS`` that hold the value of the stored runs."""
        out = asdict(self)
        for section, name, stored in _LATER_FIELDS:
            if out[section][name] == stored:
                del out[section][name]
        return out


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    """Recursively instantiate a dataclass from a partial dict."""
    if data is None:
        return cls()
    # VC-09: Reconcile deprecated top-level encoder.sigma0_sq into observer.sigma0_sq
    if cls is ExperimentConfig:
        data = dict(data)
        enc_raw = data.get("encoder")
        if isinstance(enc_raw, dict) and "sigma0_sq" in enc_raw:
            enc_copy = dict(enc_raw)
            legacy_sigma0 = float(enc_copy.pop("sigma0_sq"))
            data["encoder"] = enc_copy
            obs_raw = data.get("observer")
            obs_copy = dict(obs_raw) if isinstance(obs_raw, dict) else {}
            if "sigma0_sq" in obs_copy:
                obs_sigma0 = float(obs_copy["sigma0_sq"])
                if abs(obs_sigma0 - legacy_sigma0) > 1e-12:
                    raise ValueError(
                        f"Conflicting sigma0_sq values: encoder.sigma0_sq={legacy_sigma0} "
                        f"!= observer.sigma0_sq={obs_sigma0}. Specify only observer.sigma0_sq."
                    )
            else:
                obs_copy["sigma0_sq"] = legacy_sigma0
            data["observer"] = obs_copy

    valid_fields = {f.name: f for f in dataclasses.fields(cls)}
    kwargs: dict[str, Any] = {}
    for key, val in data.items():
        if key not in valid_fields:
            raise ValueError(f"Unknown config key '{key}' for {cls.__name__}")
        # Handle nested dataclasses strictly on ExperimentConfig (VC-25)
        sub_cls = _SUBCONFIG_MAP.get(key) if cls is ExperimentConfig else None
        if sub_cls is not None:
            if val is None:
                kwargs[key] = sub_cls()
            elif isinstance(val, dict):
                kwargs[key] = _merge_dataclass(sub_cls, val)
            elif isinstance(val, sub_cls):
                kwargs[key] = val
            else:
                raise ValueError(
                    f"Config section '{key}' must be a mapping or empty, got {type(val).__name__}"
                )
        else:
            kwargs[key] = val
    return cls(**kwargs)


_SUBCONFIG_MAP: dict[str, type] = {
    "evolution": EvolutionConfig,
    "cppn": CPPNConfig,
    "neat": NEATConfig,
    "selection": SelectionConfig,
    "encoder": EncoderConfig,
    "observer": ObserverConfig,
    "diagnostics": DiagnosticsConfig,
    "branching": BranchingConfig,
}


def load_config(path: str | Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file, filling unspecified fields with defaults."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw is None:
        return ExperimentConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"Config YAML at {path} must be a mapping, got {type(raw).__name__}")
    return _merge_dataclass(ExperimentConfig, raw)


def save_config(cfg: ExperimentConfig, path: str | Path) -> None:
    """Serialize an ExperimentConfig to YAML."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve 'auto' to CUDA if available, otherwise CPU."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device, but torch.cuda.is_available() is False.")
    return dev


def seed_everything(seed: int) -> None:
    """Set deterministic RNG seeds for Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
