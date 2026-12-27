"""End-to-end EFE-Picbreeder evolutionary loop.

Wires together:
    CPPN-NEAT population -> Batched CPPNRenderer -> Frozen Perceptual Encoder phi(o)
    -> Online Bayesian Observer q_t(theta) -> Scale-Invariant Boltzmann Gumbel-top-M
    -> Posterior Update q_t -> q_{t+1} -> NEAT Speciation & Reproduction -> Diagnostics.
"""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import torch

from efe_picbreeder.config import (
    ExperimentConfig,
    resolve_device,
    seed_everything,
)
from efe_picbreeder.cppn import (
    CPPNRenderer,
    Genome,
    InnovationTracker,
    Speciator,
    boltzmann_select,
    create_initial_genome,
    reproduce_population,
)
from efe_picbreeder.diagnostics import (
    RunLogger,
    compute_cppn_complexity,
    save_generation_grid,
    save_lineage_tree,
    save_summary_dashboard,
)
from efe_picbreeder.diagnostics.metrics import IncrementalArchiveStats
from efe_picbreeder.diagnostics.rank_fidelity import RankFidelityProbe
from efe_picbreeder.encoder import (
    BaseEncoder,
    CLIPEncoder,
    DINOv2Encoder,
    EncodedBatch,
    MultiBackboneEncoder,
    PixelEncoder,
)
from efe_picbreeder.observer import (
    BaseObserver,
    ExactGpObserver,
    JitterMatchedKnnObserver,
    KnnNoveltyObserver,
    PixelSurprisalObserver,
    RandomObserver,
    RffBlrObserver,
    RndEnsembleObserver,
)


def make_trivial_stimuli(
    render_size: int = 112,
    device: torch.device | str = "cpu",
    seed: int = 0,
) -> torch.Tensor:
    """Create 16 trivial stimuli (solid colors, linear ramps, IID white noise) in ``[0, 1]``.

    Used to optionally pre-condition ``Lambda_0`` / ``Sigma_0`` of ``RffBlrObserver``
    so degenerate blank and white-noise clusters start with low epistemic variance.
    """
    dev = torch.device(device)
    h = w = int(render_size)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    stimuli: list[torch.Tensor] = []

    # 6 solid-color blank images
    colors = [
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (0.5, 0.5, 0.5),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ]
    for r, g, b in colors:
        img = torch.empty((3, h, w), dtype=torch.float32)
        img[0].fill_(r)
        img[1].fill_(g)
        img[2].fill_(b)
        stimuli.append(img)

    # 4 smooth linear ramps
    xs = torch.linspace(0.0, 1.0, w, dtype=torch.float32).view(1, 1, w).expand(3, h, w)
    ys = torch.linspace(0.0, 1.0, h, dtype=torch.float32).view(1, h, 1).expand(3, h, w)
    stimuli.append(xs.clone())
    stimuli.append(ys.clone())
    stimuli.append(0.5 * (xs + ys))
    stimuli.append(0.5 * ((1.0 - xs) + ys))

    # 6 IID white noise images (3 uniform, 3 clipped Gaussian)
    for _ in range(3):
        stimuli.append(torch.rand((3, h, w), generator=gen, dtype=torch.float32))
    for _ in range(3):
        noise = (0.5 + 0.25 * torch.randn((3, h, w), generator=gen, dtype=torch.float32)).clamp(0.0, 1.0)
        stimuli.append(noise)

    return torch.stack(stimuli, dim=0).to(dev)


def build_encoder(cfg: ExperimentConfig, device: torch.device) -> BaseEncoder:
    """Instantiate the configured frozen perceptual encoder ``phi(o)``."""
    backend = cfg.encoder.backend.lower()
    if backend == "dinov2":
        return DINOv2Encoder(
            model_name=cfg.encoder.model_name,
            device=device,
            pooling=cfg.encoder.dinov2_pool,
            use_amp_bf16=cfg.encoder.use_amp_bf16,
            cpu_bf16=cfg.encoder.cpu_bf16,
        )
    if backend == "clip":
        return CLIPEncoder(
            model_name=cfg.encoder.model_name,
            device=device,
            use_amp_bf16=cfg.encoder.use_amp_bf16,
            cpu_bf16=cfg.encoder.cpu_bf16,
        )
    if backend == "dinov2_clip":
        if "+" in cfg.encoder.model_name:
            dino_name, clip_name = [part.strip() for part in cfg.encoder.model_name.split("+", 1)]
        else:
            dino_name = "facebook/dinov2-small"
            clip_name = "openai/clip-vit-base-patch32"
        return MultiBackboneEncoder(
            dinov2_model_name=dino_name,
            clip_model_name=clip_name,
            device=device,
            dinov2_pooling=cfg.encoder.dinov2_pool,
            use_amp_bf16=cfg.encoder.use_amp_bf16,
            cpu_bf16=cfg.encoder.cpu_bf16,
        )
    if backend == "pixel":
        # H2: RFF-BLR assumes unit-sphere embeddings; keep normalize=False strictly for
        # PixelSurprisalObserver (VC-01) and non-RFF pixel observers.
        pixel_norm = (
            True
            if cfg.observer.kind.lower() in ("rff_blr", "exact_gp")
            else cfg.encoder.pixel_normalize
        )
        return PixelEncoder(
            target_size=cfg.encoder.pixel_downsample_size,
            device=device,
            normalize=pixel_norm,
        )
    raise ValueError(f"Unknown encoder backend: {cfg.encoder.backend!r}")


def build_observer(
    cfg: ExperimentConfig,
    embed_dim: int,
    device: torch.device,
    encoder: BaseEncoder | None = None,
) -> BaseObserver:
    """Instantiate the configured online Bayesian observer or baseline critic."""
    kind = cfg.observer.kind.lower()
    if kind == "rff_blr":
        return RffBlrObserver(
            embed_dim=embed_dim,
            num_features=cfg.observer.rff_dim,
            lengthscales=cfg.observer.rff_lengthscales,
            prior_precision=cfg.observer.prior_precision,
            sigma0_sq=cfg.observer.sigma0_sq,
            alpha_jit=cfg.encoder.alpha_jit,
            cholesky_refresh_interval=cfg.observer.cholesky_refresh_interval,
            seed=cfg.evolution.seed,
            device=device,
        )
    if kind == "exact_gp":
        return ExactGpObserver(
            embed_dim=embed_dim,
            lengthscales=cfg.observer.rff_lengthscales,
            prior_precision=cfg.observer.prior_precision,
            sigma0_sq=cfg.observer.sigma0_sq,
            alpha_jit=cfg.encoder.alpha_jit,
            device=device,
        )
    if kind == "rnd_ensemble":
        return RndEnsembleObserver(
            embed_dim=embed_dim,
            hidden_dim=cfg.observer.rnd_hidden_dim,
            out_dim=cfg.observer.rnd_out_dim,
            ensemble_size=cfg.observer.ensemble_size,
            alpha_prior=cfg.observer.prior_scale,
            beta_nll=cfg.observer.beta_nll,
            lambda_anc=cfg.observer.lambda_anc,
            sigma_min_sq=cfg.observer.sigma_sq_min,
            sigma_max_sq=cfg.observer.sigma_sq_max,
            sigma0_sq=cfg.observer.sigma0_sq,
            alpha_jit=cfg.encoder.alpha_jit,
            lr=cfg.observer.ensemble_lr,
            update_steps=cfg.observer.update_steps,
            batch_size=cfg.observer.batch_size,
            use_replay=cfg.observer.use_replay,
            max_archive_size=cfg.observer.max_archive_size,
            new_fraction=cfg.observer.replay_new_fraction,
            seed=cfg.evolution.seed,
            device=device,
        )
    if kind == "eot_semantic_efe":
        if encoder is not None and hasattr(encoder, "dino_dim") and hasattr(encoder, "clip_dim"):
            from efe_picbreeder.observer.semantic_efe import (
                ABSTRACT_CONTROL_LABELS_10,
                ABSTRACT_CONTROL_PROMPTS_10,
                CONCRETE_CONCEPT_LABELS_64,
                CONCRETE_CONCEPT_PROMPTS_64,
                EoTSemanticEfeObserver,
            )

            clip_name = getattr(encoder, "clip_model_name", "openai/clip-vit-base-patch32")
            return EoTSemanticEfeObserver.from_clip_model(
                clip_model_name=clip_name,
                object_prompts=CONCRETE_CONCEPT_PROMPTS_64,
                concept_labels=CONCRETE_CONCEPT_LABELS_64,
                abstract_prompts=ABSTRACT_CONTROL_PROMPTS_10,
                abstract_labels=ABSTRACT_CONTROL_LABELS_10,
                dino_dim=int(getattr(encoder, "dino_dim")),
                lambda_epi=cfg.observer.lambda_epi,
                lambda_prag=cfg.observer.lambda_prag,
                use_eot=cfg.observer.use_eot,
                epistemic_kernel=cfg.observer.epistemic_kernel,
                tau=cfg.observer.tau,
                gamma_amb=cfg.observer.gamma_amb,
                num_features=cfg.observer.rff_dim,
                lengthscales=cfg.observer.rff_lengthscales,
                prior_precision=cfg.observer.prior_precision,
                sigma0_sq=cfg.observer.sigma0_sq,
                alpha_jit=cfg.encoder.alpha_jit,
                cholesky_refresh_interval=cfg.observer.cholesky_refresh_interval,
                seed=cfg.evolution.seed,
                device=device,
            )
        raise ValueError(
            "Observer kind 'eot_semantic_efe' requires a dual-backbone encoder "
            "(e.g., backend='dinov2_clip' via BranchingEvolutionRunner or "
            "scripts/run_branching_efe.py)."
        )
    if kind == "knn_novelty":
        return KnnNoveltyObserver(
            k=cfg.observer.knn_k,
            metric=cfg.observer.knn_metric,
            max_archive_size=cfg.observer.max_archive_size,
            seed=cfg.evolution.seed,
        )
    if kind == "knn_novelty_jitter":
        return JitterMatchedKnnObserver(
            k=cfg.observer.knn_k,
            metric=cfg.observer.knn_metric,
            max_archive_size=cfg.observer.max_archive_size,
            seed=cfg.evolution.seed,
            sigma0_sq=cfg.observer.sigma0_sq,
            alpha_jit=cfg.encoder.alpha_jit,
        )
    if kind == "pixel_surprisal":
        return PixelSurprisalObserver(
            embed_dim=embed_dim,
            bottleneck_dim=cfg.observer.pixel_surprisal_bottleneck_dim,
            static=cfg.observer.pixel_surprisal_static,
            lr=cfg.observer.pixel_surprisal_lr,
            update_steps=cfg.observer.pixel_surprisal_update_steps,
            seed=cfg.evolution.seed,
            device=device,
        )
    if kind == "random":
        return RandomObserver()
    raise ValueError(f"Unknown observer kind: {cfg.observer.kind!r}")


class EvolutionRunner:
    """Executes the full EFE/BALD-driven CPPN-NEAT evolutionary loop."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        encoder: BaseEncoder | None = None,
        observer: BaseObserver | None = None,
        run_dir: str | Path | None = None,
        rank_fidelity_interval: int = 0,
    ) -> None:
        """Build the loop.

        ``rank_fidelity_interval > 0`` attaches a :class:`RankFidelityProbe`: shadow RFF-BLR and
        exact-GP observers (sharing kernel, prior and noise with ``cfg``) are conditioned on the
        same winners, and every ``rank_fidelity_interval`` generations the current candidates are
        scored under both and ``rankfid_*`` keys are added to that generation's metrics record.
        The probe does not touch selection or any RNG stream used by evolution.
        """
        self.cfg = cfg
        seed_everything(cfg.evolution.seed)
        self.device = resolve_device(cfg.evolution.device)

        self.rng = random.Random(cfg.evolution.seed)
        # D4: diagnostic grid sampling draws from its own stream so that the grid cadence
        # (``diagnostics.grid_interval``) cannot change the evolutionary trajectory.
        self.diag_rng = random.Random(cfg.evolution.seed + 7919)
        self.torch_gen = torch.Generator(device="cpu").manual_seed(cfg.evolution.seed + 101)

        self.renderer = CPPNRenderer(cfg.cppn, device=self.device)
        self.tracker = InnovationTracker(initial_node_id=cfg.cppn.num_inputs + cfg.cppn.num_outputs)
        self.speciator = Speciator(cfg.neat)

        self.encoder = encoder if encoder is not None else build_encoder(cfg, self.device)
        self.observer = (
            observer
            if observer is not None
            else build_observer(cfg, embed_dim=self.encoder.dim, device=self.device, encoder=self.encoder)
        )

        # Optional Bayesian prior seeding with trivial stimuli
        if cfg.observer.preseed_trivial and hasattr(self.observer, "preseed"):
            trivial_imgs = make_trivial_stimuli(
                render_size=cfg.cppn.render_size,
                device=self.device,
                seed=cfg.evolution.seed,
            )
            # When using EoTSemanticEfeObserver with a dual encoder, preseed via DINOv2 only
            dino_sub = getattr(self.encoder, "dinov2", None)
            if hasattr(self.observer, "rff_observer") and isinstance(dino_sub, BaseEncoder):
                trivial_batch = self._encode_with_encoder(dino_sub, trivial_imgs)
            else:
                trivial_batch = self._encode_images(trivial_imgs)
            self.observer.preseed(trivial_batch)

        self.rank_fidelity_interval = max(0, int(rank_fidelity_interval))
        self.rank_fidelity_probe: RankFidelityProbe | None = None
        if self.rank_fidelity_interval > 0:
            self.rank_fidelity_probe = RankFidelityProbe.for_observer(
                self.observer,
                embed_dim=self.encoder.dim,
                num_features=cfg.observer.rff_dim,
                lengthscales=cfg.observer.rff_lengthscales,
                prior_precision=cfg.observer.prior_precision,
                sigma0_sq=cfg.observer.sigma0_sq,
                alpha_jit=cfg.encoder.alpha_jit,
                cholesky_refresh_interval=cfg.observer.cholesky_refresh_interval,
                seed=cfg.evolution.seed,
                device=self.device,
            )
            if cfg.observer.preseed_trivial:
                trivial_imgs = make_trivial_stimuli(
                    render_size=cfg.cppn.render_size,
                    device=self.device,
                    seed=cfg.evolution.seed,
                )
                self.rank_fidelity_probe.preseed(self._encode_images(trivial_imgs))

        out_dir = (
            Path(run_dir)
            if run_dir is not None
            else Path(cfg.diagnostics.output_dir)
            / f"{cfg.diagnostics.exp_name}_seed{cfg.evolution.seed}"
        )
        self.logger = RunLogger(out_dir, config_dict=cfg.to_dict())

        # Initialize Gen 0 CPPN population
        self.population: list[Genome] = [
            create_initial_genome(cfg.cppn, self.tracker, self.rng)
            for _ in range(cfg.evolution.pop_size)
        ]

        # Incremental winner archive for O(1)-append coverage and revisit diagnostics
        self._archive_stats = IncrementalArchiveStats(
            dim=self.encoder.dim, initial_capacity=256, incremental_koleo=cfg.diagnostics.incremental_koleo
        )

    def _encode_with_encoder(self, enc: BaseEncoder, images: torch.Tensor) -> EncodedBatch:
        # Views are needed when the shift penalty is on, and also when the observer consumes the views
        # itself even at alpha_jit = 0: the EoT observer averages over them, and the RND ensemble trains
        # on view targets (use_view_targets). The zero-penalty RFF-BLR lens arm keeps a single view.
        observer_uses_views = bool(getattr(self.observer, "use_eot", False)) or (
            str(self.cfg.observer.kind) == "rnd_ensemble"
        )
        use_jitter = (
            (self.cfg.encoder.alpha_jit > 0.0 or observer_uses_views)
            and self.cfg.encoder.jitter_views >= 1
            and self.cfg.encoder.jitter_max_shift_px > 0.0
        )
        if use_jitter:
            return enc.encode_with_jitter(
                images,
                num_views=self.cfg.encoder.jitter_views,
                max_shift_px=self.cfg.encoder.jitter_max_shift_px,
            )
        return enc.encode_with_jitter(images, num_views=1, max_shift_px=0.0)

    def _encode_images(self, images: torch.Tensor) -> EncodedBatch:
        return self._encode_with_encoder(self.encoder, images)

    def run(self, verbose: bool = True, on_generation_end: Any = None) -> dict[str, Any]:
        """Run evolution for ``cfg.evolution.generations`` generations."""
        num_gens = self.cfg.evolution.generations
        grid_interval = self.cfg.diagnostics.grid_interval
        ckpt_interval = self.cfg.diagnostics.checkpoint_interval

        self.logger.start_fresh()
        t_run_start = time.perf_counter()
        last_record: dict[str, Any] = {}

        for gen in range(num_gens):
            t_gen0 = time.perf_counter()

            # 1. Render CPPN phenotypes (B, 3, H, W) in [0, 1]
            t0 = time.perf_counter()
            images = self.renderer.render_batch(self.population)
            render_ms = (time.perf_counter() - t0) * 1000.0

            # 2. Frozen perceptual encoding (+ optional spatial jitter)
            t0 = time.perf_counter()
            encoded = self._encode_images(images)
            encode_ms = (time.perf_counter() - t0) * 1000.0

            # 3. Observer BALD / novelty scoring
            t0 = time.perf_counter()
            scores = self.observer.score(encoded)

            # 4. Scale-invariant Boltzmann Gumbel-top-M parent selection
            sel = boltzmann_select(scores.score, self.cfg.selection, generator=self.torch_gen)
            winner_idx = sel.parent_indices

            # 5. Revisit rate against >min_gen_gap old archive BEFORE appending current winners
            winner_z = encoded.embeddings[winner_idx].detach().cpu()
            rev_rate = self._archive_stats.revisit_rate(
                current_embeddings=winner_z,
                current_gen=gen,
                min_gen_gap=self.cfg.diagnostics.revisit_min_gen_gap,
                cos_threshold=self.cfg.diagnostics.revisit_cos_threshold,
            )

            self._archive_stats.append(winner_z, gen=gen)

            # 5b. Optional RFF-versus-exact-GP rank fidelity (scored before this generation's update)
            rankfid: dict[str, float] = {}
            if self.rank_fidelity_probe is not None:
                if gen % self.rank_fidelity_interval == 0 or gen == num_gens - 1:
                    rankfid = self.rank_fidelity_probe.measure(encoded)
                self.rank_fidelity_probe.update(encoded, winner_idx, generation=gen)

            # 6. Online posterior update on selected winners O_{S_t}
            obs_stats = self.observer.update(encoded, winner_idx, generation=gen)
            observer_ms = (time.perf_counter() - t0) * 1000.0

            # 7. Speciation & complexity telemetry
            species = self.speciator.speciate(self.population, self.rng)
            complexity = compute_cppn_complexity(self.population)

            bald_t = scores.score.detach().float().cpu()
            epi_t = scores.epistemic.detach().float().cpu()
            alea_t = scores.aleatoric.detach().float().cpu()
            bald_fin = bald_t[torch.isfinite(bald_t)]
            epi_fin = epi_t[torch.isfinite(epi_t)]
            alea_fin = alea_t[torch.isfinite(alea_t)]

            cov_erank = self._archive_stats.effective_rank()
            cov_koleo = self._archive_stats.koleo_entropy()
            cov_cos = self._archive_stats.mean_pairwise_cosine_distance()

            wall_s = time.perf_counter() - t_run_start
            record: dict[str, Any] = {
                "gen": gen,
                "wall_time_s": wall_s,
                "gen_time_ms": (time.perf_counter() - t_gen0) * 1000.0,
                "render_ms": render_ms,
                "encode_ms": encode_ms,
                "observer_ms": observer_ms,
                "bald_mean": float(bald_fin.mean().item()) if bald_fin.numel() else 0.0,
                "bald_max": float(bald_fin.max().item()) if bald_fin.numel() else 0.0,
                "bald_std": float(bald_fin.std(unbiased=False).item()) if bald_fin.numel() else 0.0,
                "epistemic_mean": float(epi_fin.mean().item()) if epi_fin.numel() else 0.0,
                "aleatoric_mean": float(alea_fin.mean().item()) if alea_fin.numel() else 0.0,
                "n_eff": float(sel.n_eff),
                "beta_used": float(sel.beta_used),
                "active_species": len(species),
                "mean_nodes": float(complexity["mean_nodes"]),
                "max_nodes": int(complexity["max_nodes"]),
                "mean_conns": float(complexity["mean_conns"]),
                "max_conns": int(complexity["max_conns"]),
                "mean_depth": float(complexity["mean_depth"]),
                "max_depth": int(complexity["max_depth"]),
                "activation_hist": complexity["activation_hist"],
                "effective_rank": cov_erank,
                "koleo_entropy": cov_koleo,
                "pairwise_cos_dist": cov_cos,
                "revisit_rate": rev_rate,
                "archive_size": int(self._archive_stats.n),
            }
            for k, v in obs_stats.items():
                record[k] = float(v)
            record.update(rankfid)

            self.logger.log_generation(record)
            last_record = record

            # 8. Lineage tracking & periodic visual grids
            grid_rel = ""
            should_grid = (
                gen == 0
                or gen == num_gens - 1
                or (grid_interval > 0 and gen % grid_interval == 0)
            )
            if should_grid:
                grid_path = self.logger.grids_dir / f"gen_{gen:04d}.png"
                grid_rel = str(grid_path.relative_to(self.logger.run_dir))
                winner_imgs = images[winner_idx]
                winner_meta = [
                    {
                        "bald": float(bald_t[i].item()),
                        "epistemic": float(epi_t[i].item()),
                        "num_nodes": len(self.population[i].nodes),
                        "num_conns": len(self.population[i].enabled_connections()),
                    }
                    for i in winner_idx
                ]
                non_winners = [i for i in range(len(self.population)) if i not in set(winner_idx)]
                sample_k = min(len(winner_idx), len(non_winners))
                sample_idx = self.diag_rng.sample(non_winners, sample_k) if sample_k > 0 else []
                sample_imgs = images[sample_idx] if sample_idx else None
                save_generation_grid(
                    winner_images=winner_imgs,
                    winner_meta=winner_meta,
                    sample_images=sample_imgs,
                    save_path=grid_path,
                    generation=gen,
                )

            lineage_entries = [
                {
                    "genome_id": self.population[i].genome_id,
                    "parent_ids": list(self.population[i].parent_ids),
                    "gen": gen,
                    "species_id": self.population[i].species_id,
                    "bald_score": float(bald_t[i].item()),
                    "epistemic": float(epi_t[i].item()),
                    "aleatoric": float(alea_t[i].item()),
                    "num_nodes": len(self.population[i].nodes),
                    "num_conns": len(self.population[i].enabled_connections()),
                    "image_path": grid_rel,
                }
                for i in winner_idx
            ]
            self.logger.record_lineage(lineage_entries, flush=(should_grid or gen == num_gens - 1))

            # 9. Periodic checkpointing
            should_ckpt = gen == num_gens - 1 or (ckpt_interval > 0 and (gen + 1) % ckpt_interval == 0)
            if should_ckpt:
                self.logger.save_checkpoint(
                    gen,
                    {
                        "generation": gen,
                        "config": self.cfg.to_dict(),
                        "population": self.population,
                        "tracker": self.tracker.state_dict(),
                        "speciator": self.speciator.state_dict(),
                        "observer": self.observer.state_dict(),
                        "archive_embeddings": self._archive_stats.archive_tensor().clone(),
                        "archive_gens": self._archive_stats.gens_list(),
                    },
                )

            if verbose and (gen == 0 or gen == num_gens - 1 or (gen + 1) % max(1, grid_interval) == 0):
                print(
                    f"[Gen {gen:4d}/{num_gens - 1}] "
                    f"BALD={record['bald_mean']:.4f} (max={record['bald_max']:.4f}) | "
                    f"epi={record['epistemic_mean']:.4f} alea={record['aleatoric_mean']:.4f} | "
                    f"erank={cov_erank:.2f} revisit={rev_rate:.2f} | "
                    f"nodes={record['mean_nodes']:.1f} sp={record['active_species']} | "
                    f"{record['gen_time_ms']:.0f}ms"
                )

            if on_generation_end is not None:
                on_generation_end(
                    gen=gen,
                    population=self.population,
                    winner_idx=winner_idx,
                    scores=scores,
                    images=images,
                    record=record,
                )

            # 10. Reproduce next generation
            if gen < num_gens - 1:
                self.population = reproduce_population(
                    population=self.population,
                    scores=bald_t.tolist(),
                    parent_indices=winner_idx,
                    pop_size=self.cfg.evolution.pop_size,
                    neat_cfg=self.cfg.neat,
                    cppn_cfg=self.cfg.cppn,
                    tracker=self.tracker,
                    rng=self.rng,
                )

        # Final summary dashboard & phylogenetic tree
        all_metrics = self.logger.load_metrics()
        save_summary_dashboard(all_metrics, self.logger.plots_dir / "summary.png")
        save_lineage_tree(self.logger.lineage, self.logger.plots_dir / "lineage.png")

        return {
            "run_dir": str(self.logger.run_dir),
            "generations": num_gens,
            "final_metrics": last_record,
        }
