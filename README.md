# EFE-Picbreeder

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cdenn016/PicBreeder_EFE/blob/main/notebooks/EFE_Picbreeder_Colab_GPU.ipynb)

Expected Free Energy (BALD) driven automated Picbreeder: an open-ended visual evolution system that combines a vectorized PyTorch CPPN-NEAT engine, frozen pretrained perceptual encoders (DINOv2, CLIP), and an online Bayesian observer $q_t(\theta)$ that selects evolutionary parents by Bayesian Active Learning by Disagreement (BALD) epistemic value.

The language-model companion package (Papers 2 to 4) lives in [`llm_efe_picbreeder/`](llm_efe_picbreeder/README.md), with the adapter-grafting study in [`GRAFTING_README.md`](llm_efe_picbreeder/GRAFTING_README.md) and the plasticity study in [`PLASTICITY_README.md`](llm_efe_picbreeder/PLASTICITY_README.md). The system design is in [`ARCHITECTURE.md`](ARCHITECTURE.md).



## 1. Overview and hypothesis

Human-in-the-loop Picbreeder (Secretan et al., 2008) produces open-ended visual morphologies because human selectors gravitate toward patterns that are structured yet surprising and lose interest in both uniformity and unstructured noise. Automated alternatives either lack semantic visual priors (pixel novelty, scratch autoencoders), lock onto fixed taxonomies (ImageNet classifiers), or use static distance metrics (ASAL-style $k$-NN) that do not separate reducible epistemic uncertainty from irreducible aleatoric noise.

The working hypothesis is that replacing the human selector with an online Bayesian observer $q_t(\theta)$ in a frozen foundation-model embedding space $z_i = \phi(o_i)/\|\phi(o_i)\|_2 \in \mathbb{S}^{d-1}$, selecting parents by the BALD mutual information $I_t(o_i; \theta)$, sustains CPPN structural complexification and semantic coverage while avoiding evolutionary limit cycles, white-noise and blank traps, and high-frequency aliasing. Whether it does is what the experiments test.

Main components:

| Component | Description |
| :--- | :--- |
| Vectorized CPPN-NEAT | Topological-layer batched renderer (`torch.bmm` with masked dispatch over seven primitives: `gaussian`, `sin`, `cos`, `tanh`, `sigmoid`, `abs`, `identity`), DAG invariants, global innovation tracking and $\delta$-speciation. |
| Multi-scale RFF-BLR observer | Rank-$M$ `float64` Woodbury updates with periodic Cholesky refresh and closed-form BALD. The posterior is exact for the finite random-feature model and approximates the kernel GP; an exact-kernel GP observer is available as the `full_exact_gp` regime. |
| Spatial-jitter aleatoric variance | Perceptual shift sensitivity under sub-pixel spatial perturbations, measured on $\mathbb{S}^{d-1}$ and used as the observation noise. |
| Neural observer | Anchored heteroscedastic RND ensemble ($K=5$) with a moment-matched Gaussian BALD upper bound, $\beta$-NLL, and 50/50 stratified reservoir replay. |

## 2. Mathematical formulation

### 2.1 Conditional predictive BALD (expected free energy)

To avoid the unconditional density trap (where $H[p(Z \mid \theta)]$ integrates out the candidate $o_i$), selecting candidate $o_i$ induces a conditional predictive distribution $p(Y \mid z_i, \theta)$ over a probe variable $Y \in \mathbb{R}^m$ given $z_i = \phi(o_i)/\|\phi(o_i)\|_2 \in \mathbb{S}^{d-1}$:

$$I_t(o_i; \theta) \triangleq I_t(Y; \Theta \mid z_i) = H\left[\mathbb{E}_{q_t(\theta)}[p(Y \mid z_i, \theta)]\right] - \mathbb{E}_{q_t(\theta)}\left[H[p(Y \mid z_i, \theta)]\right] \ge 0.$$

The first term is the total predictive uncertainty (epistemic plus aleatoric); subtracting the expected aleatoric uncertainty leaves the epistemic information gain.

### 2.2 Closed-form multi-scale RFF-BLR and spatial-jitter aleatoric variance

We map $z_i \in \mathbb{S}^{d-1}$ through a frozen multi-scale random Fourier feature map $\psi: \mathbb{S}^{d-1} \to \mathbb{R}^p$ ($p = 1024$ across lengthscales $\mathcal{L} = \{0.4, 0.8, 1.4\}$):

$$\psi(z) = \frac{1}{\sqrt{|\mathcal{L}|}} \bigoplus_{\ell \in \mathcal{L}} \sqrt{\frac{2}{p_\ell}} \cos(\Omega_\ell z + b_\ell), \qquad (\Omega_\ell)_{r,\cdot} \sim \mathcal{N}(0, \ell^{-2} I_d), \quad b_{\ell,r} \sim \mathcal{U}(0, 2\pi).$$

Under a factorized Gaussian linear model with prior precision $\Lambda_0 = \lambda I_p$ and empirical observation noise $\hat{\sigma}^2_{\text{alea}}(o_i)$, the posterior covariance $\Sigma_t = \Lambda_t^{-1}$ gives the closed-form BALD score (in nats per output dimension)

$$I_t(o_i; \theta) = \frac{1}{2} \log\left(1 + \frac{\psi(z_i)^\top \Sigma_t \psi(z_i)}{\hat{\sigma}^2_{\text{alea}}(o_i)}\right),$$

where the spatial-jitter aleatoric variance is measured over $V$ sub-pixel spatial shifts $\mathcal{T}_v$ (`jitter_views`, default 2 in the config dataclass),

$$\hat{\sigma}^2_{\text{alea}}(o_i) = \sigma^2_0 + \alpha_{\text{jit}} \cdot \frac{1}{V} \sum_{v=1}^V \left\| z(\mathcal{T}_v(o_i)) - \bar{z}(o_i) \right\|_2^2, \qquad \sigma^2_0 = 0.05.$$

After selecting $M$ winners $S_t$ with features $\Psi_{S_t} \in \mathbb{R}^{M \times p}$ and noise matrix $R_{S_t} = \mathrm{diag}(\hat{\sigma}^2_{\text{alea}}(o_i))_{i \in S_t}$, the posterior is updated by the rank-$M$ Woodbury identity,

$$\Lambda_{t+1} = \Lambda_t + \Psi_{S_t}^\top R_{S_t}^{-1} \Psi_{S_t}, \qquad \Sigma_{t+1} = \Sigma_t - \Sigma_t \Psi_{S_t}^\top \left(R_{S_t} + \Psi_{S_t} \Sigma_t \Psi_{S_t}^\top\right)^{-1} \Psi_{S_t} \Sigma_t.$$

Because $\Lambda_{t+1} \succeq \Lambda_t$ implies $\Sigma_{t+1} \preceq \Sigma_t$ in the Loewner order, the predictive variance of the random-feature model at any point never increases: the observer retains every past winner in its sufficient statistics. Whether this prevents revisits in the evolutionary loop is an empirical question.

### 2.3 Neural variant: anchored heteroscedastic RND ensemble with stratified replay

For the neural observer ($K=5$ members predicting $\mu_k(z) = f_{\theta_k}(z) + \alpha_{\text{prior}} p_k(z)$ and clamped $\log \sigma^2_k(z)$ against a frozen random target $f^*(z)$), we use the moment-matched Gaussian BALD upper bound, which avoids the $\log K$ saturation of the discrete-mixture estimate:

$$I_t^{\text{UB}}(o_i; \theta) = \frac{1}{2} \sum_{j=1}^m \left[\log\left(\sigma^2_{\text{epi},j}(z_i) + \sigma^2_{\text{alea},j}(z_i)\right) - \frac{1}{K}\sum_{k=1}^K \log \sigma^2_{k,j}(z_i)\right].$$

It is trained online with $\beta$-NLL ($\beta_{\text{nll}} = 0.5$) and anchored L2 regularization $\lambda_{\text{anc}}\|\theta_k - \theta_{k,0}\|_2^2$ on mini-batches that mix 50% newly selected winners with 50% uniform samples from a reservoir-sampled archive buffer.

### 2.4 Scale-invariant Boltzmann parent selection

To keep the selection pressure constant as $\Sigma_t$ contracts, BALD scores are standardized per generation and $M$ distinct parents are drawn without replacement by Gumbel-top-$M$:

$$\tilde{s}_i = \frac{I_t(o_i; \theta) - \mu_I}{\sigma_I + \epsilon}, \qquad p_t(i) \propto \exp(\beta \, \tilde{s}_i), \qquad S_t = \arg\mathrm{top}\text{-}M_i\left[\beta \tilde{s}_i + G_i\right].$$

## 3. Installation and tests

```bash
pip install -e ".[dev]"
pytest tests
```

Tests marked `slow` or `network` need real foundation-model downloads or network access. The language-model package and its tests are installed and run as described in [`llm_efe_picbreeder/README.md`](llm_efe_picbreeder/README.md#3-installation).

## 4. Hardware and precision

The development machine is CPU-only (AMD Ryzen 9 9900X, 12 cores, no NVIDIA GPU), and every local run executes on the CPU. On CPU the DINOv2 and CLIP encoders run under BF16 autocast when `cpu_bf16` is true (the config default; `run_ablations.py --no-cpu-bf16` turns it off), and CPPN rendering, observers and twins run in FP32 (observer precision matrices in `float64`). Thread counts are pinned per script: `run_ablations.py`, `run_phase10_ablation.py`, `run_cascading_exaptation.py` and `run_semantic_emergence.py` take `--num-threads`, `run_branching_efe.py`, `run_picbreeder_basis_branching.py` and `run_overnight_cpu.py` take `--threads`, and `run_kumar_alignment.py` uses six worker processes with two threads each on CPU.

The CUDA code paths are kept: the Paper 1 scripts take `--device` (`auto` resolves to CUDA when one is available), the encoders run under BF16 autocast on CUDA (a GPU without native BF16, such as a T4, is refused by the orchestrator unless `--allow-fp16-autocast` is given), and `scripts/launch_deterministic.py` enables deterministic CUDA kernels. These paths are not exercised on the development machine. The Colab notebook [`notebooks/Rerun_All_Colab.ipynb`](notebooks/Rerun_All_Colab.ipynb) runs the re-run campaign on Colab, with Paper 1 on the GPU; results from a CUDA campaign differ numerically from CPU results and must not be mixed with them. [`notebooks/EFE_Picbreeder_Colab_GPU.ipynb`](notebooks/EFE_Picbreeder_Colab_GPU.ipynb) is the older interactive GPU notebook, and [`notebooks/CPU_Determinism_Check_Colab.ipynb`](notebooks/CPU_Determinism_Check_Colab.ipynb) runs the determinism check on a Colab runtime.

## 5. Reproducing the experiments

The orchestrator [`scripts/run_all_reruns.py`](scripts/run_all_reruns.py) reproduces the registered protocol. It runs the steps of the re-run manifest in dependency order on one commit, records each step (status, times, exit code, log, commit, uncommitted files, device, PyTorch build) in a JSON state file, runs `scripts/check_determinism.py` before any step, refuses a checkout with uncommitted changes and output folders that hold stale files, and after the steps hashes every step's outputs into a provenance manifest and writes `rerun_summary.md` beside the state file. Running the same command again skips completed steps.

Several manuscript items come from later runs with corrected settings, which the orchestrator does not start. Their commands are in the manifest, section ["Corrected reruns (2026-12-23)"](docs/rerun-manifest_2026-12-09.md#corrected-reruns-2026-12-23), and [`outputs/INDEX.md`](outputs/INDEX.md) says which folder each manuscript item is printed from. Under a ten-seed preset the Paper 1 steps repeat the registered protocol with more seeds and do not turn the corrections on. The Paper 2 ten-seed configs other than Track 1 carry corrected settings, as do the Suite B settings in the Paper 3 ten-seed configs.

```bash
# Show the models, SAE files and dataset the steps load, then fetch them
python scripts/prefetch_assets.py --list
python scripts/prefetch_assets.py

# Plan: estimates and the exact command of every step; runs nothing
python scripts/run_all_reruns.py --dry-run

# Run everything locally on the CPU (default state file outputs/rerun_campaign/state.json)
python scripts/run_all_reruns.py --device cpu

# Progress of a campaign
python scripts/run_all_reruns.py --status --state-file runs/rerun_campaign/state.json
```

Useful options: `--papers p1` or `--only STEP ...` restrict the steps, `--seed-preset {registered,dev5,fresh10,dev5_plus_fresh5}` selects the seeds, `--with-controls` turns on the stage 2 controls, `--jobs N --thread-budget T` runs up to N steps at once within T threads, `--threads K` overrides each script's own thread pin, and `--keep-going` continues past a failed step with the steps that do not depend on it. `--rerun STEP ...` runs completed steps again, together with the completed steps of the same campaign that depend on them. A step that is repeated, or that was interrupted or failed, starts from scratch and replaces its own files; with `--resume-interrupted` an interrupted or failed step keeps its finished runs whose recorded settings match. Two steps keep stored runs in every case: `p1_ufr_forgetting` reuses the heroes it evolved under the same settings, and `p1c_selector_ablated_ufr` keeps every run that matches and stops at one that does not. To compute those again, move the step's output folder away first. Under a ten-seed preset every Paper 1 step that has a ten-seed run writes to its own `*_10seed` folder (`*_fresh10` for `fresh10`) and never into the registered five-seed folders. A step that cannot run under the selected preset, or that needs files made by hand (`p1x_factorial_ufr`), is left out and named in the output, unless `--only` names it. The preset `fresh10` exists for Paper 1 only (`--papers shared p1`).

[`scripts/launch_supplementary.ps1`](scripts/launch_supplementary.ps1) starts the two campaigns that follow the main one (the Paper 4 campaign at the registered seeds on `runs/p4_campaign/state.json`, then the supplementary ten-seed campaign on `runs/supplementary_campaign/state.json`). It prints the dry-run plans of both, waits while the main campaign on `runs/rerun_campaign/state.json` is alive, and then runs them:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\launch_supplementary.ps1
```

The manifest, section "Supplementary campaign (2026-12-10)", records the orchestrator commands planned then; the lists `$Steps` and `$P4Steps` in the launcher are the current ones.

### 5.1 Paper 1 steps and their outputs

Results are grouped by paper: Paper 1 writes under `outputs/paper1/`, and Papers 2 to 4 under `llm_efe_picbreeder/outputs/paper2/`, `paper3/` and `paper4/`, with the Phase 0 artifacts that several papers read under `llm_efe_picbreeder/outputs/shared/`. [`outputs/INDEX.md`](outputs/INDEX.md) maps every manuscript item of the four papers to its step, its folder under each seed preset and the campaigns in which it completed.

The table lists the orchestrator step for each Paper 1 item, the folder it writes in the registered (five-seed) run and in the `dev5_plus_fresh5` ten-seed run, the summary file, and the archived pre-re-run report where one exists. The step definitions in `default_steps()` of `scripts/run_all_reruns.py` are authoritative.

| Item | Step | Script | Registered output | Ten-seed output | Summary | Archived report |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Hero run (input of later steps) | `p1_hero_run` | `render_gallery.py --run-hero` | `outputs/paper1/hero_run` | | `hero_summary.json` | |
| Two-seed legacy ablation (input) | `p1_ablations_legacy` | `run_ablations.py` | `outputs/paper1/ablations` | | `summary.json` | |
| Table 1, five-regime ablation | `p1_ablations` | `run_ablations.py` | `outputs/paper1/ablations_5seed` | `outputs/paper1/ablations_10seed` | `summary.json`, `summary.csv` | [ABLATION_REPORT](docs/archive/reports_pre_rerun/ABLATION_REPORT.md) |
| Table 5, orthogonal Phase 10 ablation | `p1_phase10_ablation` | `run_phase10_ablation.py` | `outputs/paper1/phase10_ablation_5seed` | `outputs/paper1/phase10_ablation_10seed` | `summary.json`, `summary.csv` | [PHASE10_ABLATION_REPORT](docs/archive/reports_pre_rerun/PHASE10_ABLATION_REPORT.md) |
| Table 6, scaling to 500 generations | `p1_branching_500` | `run_branching_efe.py` | `outputs/paper1/phase10_branching_500` | | `summary.json` | [PHASE10_SCALEUP_REPORT](docs/archive/reports_pre_rerun/PHASE10_SCALEUP_REPORT.md) |
| Table 6, 1,000 generations (ViT-B/16) | `p1_branching_1000` | `run_branching_efe.py` | `outputs/paper1/phase10_branching_vitb16_1000` | | `summary.json` | [PHASE10_VITB16_1000_REPORT](docs/archive/reports_pre_rerun/PHASE10_VITB16_1000_REPORT.md) |
| Table 6, 2,000 generations (ViT-B/16) | `p1_branching_2000` | `run_branching_efe.py` | `outputs/paper1/phase10_branching_vitb16_2000` | | `summary.json` | [PHASE10_VITB16_2000_REPORT](docs/archive/reports_pre_rerun/PHASE10_VITB16_2000_REPORT.md) |
| Table 7, cascading vs. flat | `p1_cascading` | `run_cascading_exaptation.py` | `outputs/paper1/phase12_cascading_5seed` | `outputs/paper1/phase12_cascading_10seed` | `summary.json`, `summary.csv` | [PHASE12C_CASCADING_REPORT](docs/archive/reports_pre_rerun/PHASE12C_CASCADING_REPORT.md) |
| Table A4, UFR forgetting | `p1_ufr_forgetting` | `run_ufr_forgetting.py` | `outputs/paper1/ufr_forgetting` | `outputs/paper1/ufr_forgetting_10seed` | `summary.json` | [UFR_FORGETTING_REPORT](docs/archive/reports_pre_rerun/UFR_FORGETTING_REPORT.md) |
| Table A5, semantic emergence | `p1_semantic_emergence` | `run_semantic_emergence.py` | `outputs/paper1/semantic_emergence_5seed` | `outputs/paper1/semantic_emergence_10seed` | `summary.json`, `summary.csv` | [SEMANTIC_EMERGENCE_REPORT](docs/archive/reports_pre_rerun/SEMANTIC_EMERGENCE_REPORT.md) |
| Table A7, exaptation bursts | `p1_exaptation_bursts` | `run_exaptation_bursts.py` | `outputs/paper1/phase11_exaptation` | | `summary.json` | [PHASE11_EXAPTATION_REPORT](docs/archive/reports_pre_rerun/PHASE11_EXAPTATION_REPORT.md) |
| Picbreeder-basis branching | `p1_picbreeder_basis` | `run_picbreeder_basis_branching.py` | `outputs/paper1/phase12_picbreeder_basis` | | `summary.json` | [PHASE12B_PICBREEDER_BASIS_REPORT](docs/archive/reports_pre_rerun/PHASE12B_PICBREEDER_BASIS_REPORT.md) |
| Table 2, Kumar alignment | `p1_kumar` | `run_kumar_alignment.py` | `outputs/paper1/kumar_alignment` | `outputs/paper1/kumar_alignment_10seed` | `summary.json` | [KUMAR_ALIGNMENT_REPORT](docs/archive/reports_pre_rerun/KUMAR_ALIGNMENT_REPORT.md) |
| Table 3, object UFR | `p1_object_ufr` | `run_object_ufr_showdown.py` | `outputs/paper1/phase12_object_ufr` | | `summary.json` | [PHASE12A_OBJECT_UFR_REPORT](docs/archive/reports_pre_rerun/PHASE12A_OBJECT_UFR_REPORT.md) |
| Table A3, weight space | `p1_weight_space` | `run_weight_space_experiment.py` | `outputs/paper1/weight_space` | `outputs/paper1/weight_space_10seed` | `summary.json` | [WEIGHT_SPACE_REPORT](docs/archive/reports_pre_rerun/WEIGHT_SPACE_REPORT.md) |
| Lens and jitter ablation | `p1_phase5` | `run_phase5_experiments.py` | `outputs/paper1/phase5` | `outputs/paper1/phase5_10seed` | `summary.json` (`summary_multiseed.json` with a seed preset) | [PHASE5_REPORT](docs/archive/reports_pre_rerun/PHASE5_REPORT.md) |
| Table A1, observer sanity checks | `p1_sanity_checks` | `run_sanity_checks.py` | `outputs/paper1/sanity_checks` | | `sanity_report.json` | |
| RFF-BLR vs. exact-GP posterior variance | `p1_rff_vs_exact_gp` | `run_r2_verify_p1.py --stage block3` | `outputs/paper1/rff_vs_exact_gp` | none: it uses one archive (the `rff_vs_exact_gp_10seed` of 2026-12-12 repeats the registered values) | `summary.json` | |
| Stage 2 control: selector-ablated UFR | `p1c_selector_ablated_ufr` | `run_selector_ablated_ufr.py` | `outputs/paper1/selector_ablated_ufr` | `outputs/paper1/selector_ablated_ufr_10seed` | `summary.json` | |
| Stage 2 control: budget-matched exaptation | `p1c_exaptation_budget_matched` | `run_exaptation_bursts.py --budget-matched-controls` | `outputs/paper1/phase11_exaptation/budget_matched` | `outputs/paper1/phase11_exaptation_10seed/budget_matched` | | |

The two `p1c_*` steps run only with `--with-controls` or when named in `--only`. Their ten-seed runs of December 2026 were made before these steps had ten-seed folders and lie in the registered ones. With `--with-controls`, `p1_ablations` adds the `full_exact_gp` and `baseline_b_asal_knn_jitter` regimes and `p1_cascading` adds the `flat_matched_injection` arm.

## 6. Running individual scripts

The commands below are the registered Paper 1 invocations (the orchestrator passes the same arguments, without `--resume`). Each script's `--help` lists its full options.

### Observer sanity checks

Checks `RffBlrObserver` and `RndEnsembleObserver` on `facebook/dinov2-small` embeddings against the white-noise and blank trap and the decay and repulsion invariants of [`ARCHITECTURE.md`](ARCHITECTURE.md) section 6.1. The script exits 1 when a check fails; the report is written either way (default folder `runs/sanity_checks`).

```bash
python scripts/run_sanity_checks.py --device auto --render-size 112 --seed 0 --save-dir outputs/paper1/sanity_checks
```

### A single evolutionary run

```bash
# Multi-scale RFF-BLR + DINOv2-S/14 with HSV color output
python scripts/run_evolution.py --config configs/rff_dinov2_hsv.yaml --seed 42 --generations 100

# Kumar et al. (2025) App. A.1-A.2 Picbreeder-exact preset (zero-centered activations, d = 1.4r, picbreeder_hsv)
python scripts/run_evolution.py --config configs/picbreeder_exact_rff.yaml --seed 42 --generations 100

# Dual-backbone lens: DINOv2 + CLIP fused on S^{895}
python scripts/run_evolution.py --config configs/rff_dinov2_clip.yaml --seed 42 --generations 100

# RGB RFF-BLR and the neural RND ensemble
python scripts/run_evolution.py --config configs/default_rff_dinov2.yaml --seed 42 --generations 100
python scripts/run_evolution.py --config configs/ensemble_rnd_dinov2.yaml --seed 42 --generations 100
```

### Controlled multi-seed ablation (Table 1)

Regimes `baseline_a_pixel_surprisal`, `baseline_b_asal_knn`, `baseline_c_no_replay`, `full_ensemble_replay` and `full_rff_blr`; `--regimes` adds `full_exact_gp` and `baseline_b_asal_knn_jitter`, and `--seed-preset` replaces `--seeds`.

```bash
python scripts/run_ablations.py --seeds 42 137 256 512 1024 --pop-size 48 --num-parents 12 --generations 200 --num-threads 3 --output-dir outputs/paper1/ablations_5seed
```

### Lens and jitter ablation

Four RFF-BLR regimes (`rff_dinov2_jit0`, `rff_dinov2_jit2`, `rff_dinov2_hsv`, `rff_dinov2_clip`). With `--seeds` or `--seed-preset` it runs each seed into `<output-dir>/seed<seed>/` and pools them in `summary_multiseed.json`.

```bash
python scripts/run_phase5_experiments.py --seed 42 --pop-size 48 --num-parents 12 --generations 100
```

### Hero run and gallery rendering

```bash
# 200-generation HSV full_rff_blr hero run and 512x512 gallery (stepping stones, phylogeny tree, timelapse GIF)
python scripts/render_gallery.py --run-hero --run-dir outputs/paper1/hero_run

# Re-render the gallery from an existing run directory
python scripts/render_gallery.py --run-dir outputs/paper1/hero_run --render-size 512
```

### Weight-space, UFR forgetting and Kumar alignment

All three read the hero run (`outputs/paper1/hero_run`) for seed 42. `run_ufr_forgetting.py` evolves the heroes of its other seeds (default 42, 137, 256) under `<output-dir>/runs`, and `run_kumar_alignment.py` reads them from there (`--ufr-runs-dir`). Without a seed option `run_weight_space_experiment.py` probes the single hero and the seed-42 genomes of the legacy ablation in `outputs/paper1/ablations`; with `--seeds` or `--seed-preset` it probes one hero per seed from `--ufr-runs-dir` and the Table 1 winners from `--ablation-runs-dir`. `run_kumar_alignment.py` and `run_object_ufr_showdown.py` also train wide ReLU twins (2 and 4 times the layerized hidden widths; `--no-wide-control` turns them off, `--wide-factors` sets them).

```bash
python scripts/run_weight_space_experiment.py
python scripts/run_ufr_forgetting.py
python scripts/run_kumar_alignment.py --workers 6
```

### Semantic emergence and EoT-hardened multi-niche branching

```bash
# Goal-free semantic emergence vs. fixed-goal search
python scripts/run_semantic_emergence.py --seeds 42 137 256 512 1024 --pop-size 48 --num-parents 12 --generations 100 --render-size 112 --jitter-views 1 --num-threads 3 --output-dir outputs/paper1/semantic_emergence_5seed

# EoT-hardened semantic EFE with the multi-niche branching archive (ViT-B/32)
python scripts/run_branching_efe.py --generations 500 --render-size 112 --pop-size 48 --num-parents 12 --seed 42 --output-dir outputs/paper1/phase10_branching_500

# ViT-B/16 CLIP backbone, 1,000 and 2,000 generations
python scripts/run_branching_efe.py --config configs/semantic_branching_vitb16.yaml --generations 1000 --output-dir outputs/paper1/phase10_branching_vitb16_1000
python scripts/run_branching_efe.py --config configs/semantic_branching_vitb16.yaml --generations 2000 --output-dir outputs/paper1/phase10_branching_vitb16_2000

# Orthogonal ablation: no BALD vs. no EoT vs. full EoT-EFE (held-out views on by default, --heldout-views)
python scripts/run_phase10_ablation.py --seeds 42 137 256 512 1024 --generations 200 --num-threads 3 --output-dir outputs/paper1/phase10_ablation_5seed --force-reval
```

The branching observer is `EoTSemanticEfeObserver` (`src/efe_picbreeder/observer/semantic_efe.py`). It adds to the DINOv2 BALD term a CLIP pragmatic prior averaged over transformations (EoT) and penalized by its variance, over 64 concrete object concepts contrasted with 10 abstract and symmetry controls:

$$u_{\text{EoT}}(o_i) = \frac{1}{V+1}\sum_{v=0}^{V} u_{\text{broad}}\left(z_{\text{clip}}(\mathcal{T}_v(o_i))\right) - \gamma_{\text{amb}} \cdot \mathrm{Var}_{v}\left[u_{\text{broad}}\left(z_{\text{clip}}(\mathcal{T}_v(o_i))\right)\right], \qquad \mathrm{Score}(o_i) = \tilde{I}_t^{\text{DINOv2}}(o_i; \theta) + \lambda_{\text{prag}} \cdot \tilde{u}_{\text{EoT}}(o_i).$$

`MultiNicheBranchingArchive` and `BranchingEvolutionRunner` (`src/efe_picbreeder/engine/branching_archive.py`) keep per-concept elite niches plus an epistemic frontier pool and periodically inject stepping-stone parents from under-explored niches into the breeding pool.

### Exaptation bursts, object UFR, Picbreeder basis and cascading exaptation

`src/efe_picbreeder/engine/exaptation.py` forks short refinement clades from branching-run stepping stones under a detail-aware EoT critic, and `src/efe_picbreeder/engine/cascading_exaptation.py` closes that loop automatically against a flat branching control at matched evaluation budget.

```bash
# Exaptation bursts from the 2,000-generation run (reads its gen_1999.pt checkpoint)
python scripts/run_exaptation_bursts.py --no-resume

# Kumar-protocol UFR vs. FER on the evolved objects
python scripts/run_object_ufr_showdown.py

# Picbreeder-exact [-1, 1] basis branching with bursts
python scripts/run_picbreeder_basis_branching.py --no-resume

# Cascading exaptation vs. flat branching, five seeds
python scripts/run_cascading_exaptation.py --seeds 42 137 256 512 1024 --num-threads 3 --archive-rank-by u_detail_eot --archive-dedup-cos 0.995 --output-dir outputs/paper1/phase12_cascading_5seed
```

Stage 2 controls on these scripts: `run_cascading_exaptation.py --flat-matched-injection` and `--heldout-critic-model NAME`, `run_exaptation_bursts.py --budget-matched-controls`, `run_ablations.py --rank-fidelity-interval k`, and `scripts/run_selector_ablated_ufr.py`.

### Overnight CPU runner

```bash
python scripts/run_overnight_cpu.py --seeds 42 137 256 512 1024 --generations 500 --render-size 112 --pop-size 48 --num-parents 12 --jitter-views 1 --threads 8 --resume
```

`--dry-run` prints the plan; `--regimes` selects regimes; `--skip-ufr` and `--skip-clip-eval` drop the post-run probes. Its config is `configs/cpu_overnight_rff_hsv.yaml`.

### Interactive weight-space and hybrid explorer

A local web application (Python standard library `ThreadingHTTPServer` with a single-page front end) with three views: a weight-space articulator that loads a saved checkpoint (default `outputs/paper1/hero_run/checkpoints/gen_0199.pt`) and renders live sweeps of the most sensitive enabled weights; a hybrid human and EFE Picbreeder grid that scores $\tilde{I}_t(o_i;\theta) + \lambda_{\text{prag}} \cdot \tilde{u}_C(o_i)$ with $\tilde{u}_C$ from human clicks; and a gallery viewer.

```bash
python scripts/launch_explorer.py --host 127.0.0.1 --port 8765
python scripts/launch_explorer.py --host 127.0.0.1 --port 8765 --no-browser
```

## 7. Performance paths

The renderer, the UFR weight and layer-column sweeps, the archive telemetry and the explorer have batched fast paths whose numerical parity with the reference implementations is checked in [`tests/test_wave3_perf.py`](tests/test_wave3_perf.py): a depth-ordered `CPPNRenderer.render_batch` without device-to-host synchronization, `sweep_single_weight` through `render_weight_batch` (batched weights, one topological sort), prefix-cached `sweep_layer_column` for `LayerizedCPPN` and `ReLUCPPN`, `IncrementalArchiveStats` (doubling buffer, `float64` Chan covariance), a per-generation PNG cache in the explorer, and a shared `CLIPTextEncoderCache` for the text tower. The `transformers` import is deferred, so CPPN-only workflows do not load it. No timings are quoted here, because the earlier measurements ran on the faulty memory.

## 8. Repository structure

```text
EFE_Picbreeder/
├── README.md                         # This file: overview, method, how to run
├── ARCHITECTURE.md                   # System design, module interfaces, verification protocol
├── RESEARCH_NOTES.md                 # Literature notes and observer derivations
├── docs/                             # Re-run manifest, stage 2 decisions, audits and peer reviews
│   └── archive/reports_pre_rerun/    # Per-phase reports written before the 2026-12 re-run (superseded)
├── pyproject.toml                    # Package metadata and dependencies
├── LICENSE, CITATION.cff
├── configs/                          # YAML experiment configs (RFF-BLR, exact GP, baselines, branching, presets)
├── notebooks/                        # Colab notebooks (re-run campaign, determinism check, interactive GPU)
├── src/efe_picbreeder/               # Core package (cppn, encoder, observer, engine, diagnostics, app)
├── scripts/                          # CLI runners and the re-run orchestrator
├── tests/                            # Pytest suite
└── llm_efe_picbreeder/               # Language-model companion package (Papers 2 to 4)
```

## 9. Citation

If you use this software, please cite it using [`CITATION.cff`](CITATION.cff):

```bibtex
@software{efe_picbreeder_2026,
  author  = {Dennis, Robert C.},
  title   = {EFE-Picbreeder: Expected Free Energy (BALD)-Driven Automated Picbreeder},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/cdenn016/PicBreeder_EFE},
  license = {MIT}
}
```

## 10. License

This project is released under the MIT License; see [`LICENSE`](LICENSE).
