# EFE-Picbreeder Architecture Specification

**Project:** Expected Free Energy (EFE) / BALD-Driven Automated Picbreeder  
**Target Repository:** `EFE_Picbreeder/`  
**Core Loop:** Evolve Compositional Pattern Producing Networks (CPPN-NEAT) using a frozen pretrained visual backbone $\phi(o)$ (`DINOv2 ViT-S/14` or `CLIP`) and an online Bayesian observer $q_t(\theta)$ that selects parents by maximizing Bayesian Active Learning by Disagreement (BALD) epistemic value $I_t(o_i; \theta)$.


## 1. Project & Module Layout

```text
EFE_Picbreeder/
├── ARCHITECTURE.md                  # This file: system design, interfaces, sanity checks, ablations
├── RESEARCH_NOTES.md                # Literature audit, observer math & proofs, hardware benchmarks
├── pyproject.toml                   # Package metadata & dependencies
├── configs/
│   ├── default_rff_dinov2.yaml      # Primary Full Model: Multi-Scale RFF-BLR + DINOv2 (112x112)
│   ├── exact_gp_dinov2.yaml         # Exact-kernel GP observer, same kernel/prior/noise as default_rff_dinov2
│   ├── ensemble_rnd_dinov2.yaml     # Neural Full Model: Anchored Heteroscedastic RND Ensemble + Replay
│   ├── baseline_a_pixel_surprisal.yaml # Baseline A: pixel-space surprisal observer
│   ├── baseline_b_asal_knn.yaml     # Baseline B: Frozen DINOv2 k-NN Novelty Search (ASAL-style)
│   ├── baseline_b_asal_knn_jitter.yaml # Baseline B with jitter-matched k-NN scoring (stage 2 control)
│   ├── baseline_c_no_replay.yaml    # Baseline C: RND ensemble without archive replay (limit-cycle test)
│   ├── baseline_random.yaml, uniform_random_dinov2.yaml # Uniform random parent selection controls
│   ├── rff_dinov2_hsv.yaml, rff_dinov2_clip.yaml, picbreeder_exact_rff.yaml, cpu_overnight_rff_hsv.yaml
│   └── semantic_branching_efe.yaml, semantic_branching_vitb16.yaml # EoT semantic EFE + branching archive
├── src/
│   └── efe_picbreeder/
│       ├── __init__.py
│       ├── config.py                # Typed dataclasses + YAML loader + seed/device utilities
│       ├── cppn/
│       │   ├── __init__.py
│       │   ├── activations.py       # 7 vectorized PyTorch primitives (gaussian..identity)
│       │   ├── genome.py            # NEAT NodeGene, ConnGene, Genome, InnovationTracker
│       │   ├── neat.py              # Structural mutations, crossover, delta-speciation
│       │   ├── renderer.py          # Batched topological-layer PyTorch CPPN evaluator (CPU/CUDA)
│       │   └── selection.py         # Scale-invariant Boltzmann selection + Gumbel-top-M
│       ├── encoder/
│       │   ├── __init__.py
│       │   ├── base.py              # BaseEncoder ABC (encode, encode_with_jitter)
│       │   ├── dinov2.py            # Frozen facebook/dinov2-small (d=384, interpolate_pos_encoding)
│       │   ├── clip_enc.py          # Pluggable openai/clip-vit-base-patch32 (d=512)
│       │   └── pixel.py             # Baseline B raw/downsampled pixel-vector encoder
│       ├── observer/
│       │   ├── __init__.py
│       │   ├── base.py              # BaseObserver ABC (score -> ObserverScores, update)
│       │   ├── rff_blr.py           # Primary: Multi-Scale RFF-BLR / Exact Online GP (Woodbury)
│       │   ├── rnd_ensemble.py      # Neural variant: Anchored Heteroscedastic RND Ensemble (beta-NLL)
│       │   ├── replay.py            # Stratified Archive & Replay Buffer (50% new / 50% archive)
│       │   └── baselines.py         # RandomObserver (A) & KnnNoveltyObserver (B/C)
│       ├── engine/
│       │   ├── __init__.py
│       │   └── runner.py            # End-to-end evolutionary loop (render -> encode -> score -> select -> update)
│       └── diagnostics/
│           ├── __init__.py
│           ├── logger.py            # JSONL metrics, checkpointing, lineage graph tracking
│           ├── metrics.py           # Coverage, k-NN diversity, revisit / limit-cycle rate, complexity
│           └── visualize.py         # Generation grids, lineage trees, epistemic/aleatoric & ablation plots
├── scripts/
│   ├── run_evolution.py             # CLI entry point for any YAML config
│   ├── run_sanity_checks.py         # Phase 3 automated White Noise Trap & Decay/Repulsion checks
│   └── run_ablations.py             # Phase 4 multi-seed matched-budget ablation runner
└── tests/
    ├── test_cppn_renderer.py        # Equivalence of batched evaluator vs. scalar topological reference
    ├── test_neat_ops.py             # Acyclicity, innovation numbering, speciation, Boltzmann sampling
    ├── test_observers.py            # Woodbury vs. exact Cholesky, monotonicity, replay stratification
    └── test_sanity_checks.py        # Fast pytest wrappers for Phase 3 sanity invariants
```

The tree shows the core design. Later phases added, among others, `observer/exact_gp.py` (exact-kernel GP observer), `observer/semantic_efe.py` (EoT semantic EFE observer), `encoder/multi.py` (fused multi-backbone encoder), `engine/branching_archive.py`, `engine/exaptation.py`, `engine/cascading_exaptation.py` and `engine/matched_injection.py`, the UFR diagnostics in `diagnostics/` (layerization, weight-space sweeps, twin parity, wide control, rank fidelity), the interactive explorer in `app/`, `device.py` and `provenance.py`, the scripts of the later phases, and the re-run orchestrator `scripts/run_all_reruns.py`.

### Dependencies & Execution Environment
No JAX or `neat-python` is required:
- **Core:** `torch` (`pyproject.toml` requires `>=2.5`; a `+cpu` build or a CUDA build), `transformers` (`>=4.45` in `pyproject.toml`, loads both `facebook/dinov2-small` and `openai/clip-vit-base-patch32` directly without needing `timm` or `open_clip`), `numpy`, `scipy`, `pillow`, `pyyaml`.
- **Diagnostics & Visualization:** `matplotlib`, `networkx`.
- **Device & Precision Policy (`device: "auto"`):**
  - Resolves `"cuda"` if `torch.cuda.is_available()` else `"cpu"`.
  - On CPU, the execution environment of the development machine (AMD Ryzen 9 9900X, 12 cores, no NVIDIA GPU): the frozen perceptual encoders run under `torch.amp.autocast("cpu", dtype=torch.bfloat16)` when `cpu_bf16` is true (the default), and rendering and observers run in `float32` (observer precision matrices in `float64`); runs use `112x112` DINOv2 resolution.
  - On CUDA: enables `torch.amp.autocast("cuda", dtype=torch.bfloat16)` for the frozen perceptual encoder (a GPU without native BF16 is refused by the orchestrator unless `--allow-fp16-autocast` is given) while keeping observer precision matrices ($\Lambda_t, \Sigma_t$) in `float64` or `float32` for numerical stability. This path exists in the code but is not exercised on the development machine; the Colab notebook `notebooks/Rerun_All_Colab.ipynb` runs the Paper 1 re-run steps on a GPU.


## 2. CPPN-NEAT Engine (`src/efe_picbreeder/cppn/`)

### 2.1 Spatial Coordinate Grid & Resolution Handling
Each CPPN maps a 4-channel normalized coordinate grid of shape `(H, W, 4)` to RGB (or HSV-converted-to-RGB) pixel values in `[0, 1]`:
- Inputs: $(x, y, d, b)$ where:
  - $x \in [-1, 1]$ (horizontal coordinate),
  - $y \in [-1, 1]$ (vertical coordinate),
  - $d = \sqrt{x^2 + y^2} \in [0, \sqrt{2}]$ (radial distance from center, encouraging radial symmetry),
  - $b = 1.0$ (constant bias input).
- **DINOv2 `patch_size=14` Alignment:** Because `vit_small_patch14_dinov2` requires spatial dimensions divisible by 14:
  - Supported render resolutions: `64x64`, `70x70`, `112x112` (**recommended default**), `128x128`, `224x224`.
  - If `render_size` is not divisible by 14 (e.g., `64` or `128`), the encoder applies bilinear interpolation to the nearest configured ViT resolution (`70`, `112`, or `224`). Rendering directly at `112x112` eliminates resampling blur and yields 65 ViT tokens (`8x8 + [CLS]`).
- **Output Modes:**
  - `rgb` (default): 3 output nodes $(r, g, b)$ passed through $\sigma(z) \in (0, 1)$ (or $\frac{1}{2}(\tanh(z)+1)$).
  - `hsv`: 3 output nodes $(h, s, v)$ mapped to $h = (z_h \bmod 1)$, $s = \sigma(z_s)$, $v = \sigma(z_v)$, converted cleanly in PyTorch to RGB `[0, 1]` for richer Picbreeder-style color palettes.

### 2.2 Activation Function Set
Exactly 7 vectorized PyTorch primitives in `activations.py`, indexed `0..6`:
| ID | Name | Formula | Geometric Role |
|---|---|---|---|
| `0` | `gaussian` | $\exp(-2.5 \, x^2)$ | Bilateral symmetry, localized blobs |
| `1` | `sin` | $\sin(\pi x)$ | Periodic repetition, stripes, waves |
| `2` | `cos` | $\cos(\pi x)$ | Phase-shifted periodicity, radial rings |
| `3` | `tanh` | $\tanh(x)$ | Smooth signed transitions |
| `4` | `sigmoid` | $1 / (1 + \exp(-4.9 x))$ | Sharp thresholding / edges |
| `5` | `abs` | $|x|$ | Reflectional symmetry, sharp creases |
| `6` | `identity` | $x$ | Linear gradients, pass-through |

### 2.3 NEAT Genome, Complexification & Speciation (`genome.py`, `neat.py`)
- **Genotype:**
  - `NodeGene(id, kind in {INPUT, HIDDEN, OUTPUT}, activation_id, bias)`
  - `ConnGene(in_id, out_id, weight, enabled, innovation_id)`
  - Strict **feedforward DAG invariant**: `add_connection` rejects any edge creating a cycle (checked via reachability from `out_id` to `in_id`).
- **Global `InnovationTracker`:** Tracks `(in_id, out_id) -> innovation_id` and split-edge `(conn_innov) -> (new_node_id, innov_in, innov_out)` within each generation so identical structural innovations receive matching IDs.
- **Mutations:**
  - Weight perturbation (`p=0.8`: Gaussian jitter $\sigma_w=0.3$, or reset with `p=0.1`), bias perturbation (`p=0.5`), activation mutation on hidden/output nodes (`p=0.15`), `add_connection` (`p=0.15`), `add_node` (`p=0.08`, splits an enabled edge with weights `1.0` and `old_w` and gives the new node a random activation and bias `0`, so the image changes unless that activation is `identity`), connection enable/disable toggle (`p=0.05`).
- **Crossover:** Standard NEAT gene alignment by `innovation_id`; matching genes inherited randomly, disjoint/excess genes inherited from the higher-scoring parent (or both on ties).
- **Speciation:** Compatibility distance
  $$\delta(g_1, g_2) = \frac{c_1 E}{N_{\text{genes}}} + \frac{c_2 D}{N_{\text{genes}}} + c_3 \bar{W}$$
  with default $c_1=1.0, c_2=1.0, c_3=0.4$, dynamic threshold $\delta_t$ targeting `target_species` (e.g., 6–10) to protect nascent topological innovations. Optional explicit species fitness sharing or species-stratified parent sampling prevents a single high-scoring clade from collapsing population diversity.

### 2.4 Batched Topological-Layer PyTorch Evaluator (`renderer.py`)
To avoid both CPU Python loops (`neat-python`) and peak memory spikes from stacking 7 activation tensors:
1. **Compile Generation Batch (CPU, <2 ms for `B=64`):**
   - For each genome $b \in \{0, \dots, B-1\}$, compute topological depth `depth[u]` for every reachable node ($0$ for inputs, $1 + \max_{(v \to u)} \text{depth}[v]$ for hidden/output).
   - Let $N_{\max} = \max_b |V_b|$ and $L_{\max} = \max_b \max_u \text{depth}_b[u]$ (typically $N_{\max} \le 64, L_{\max} \le 10$).
   - Pack into dense padded tensors on `device`:
     - `W`: `(B, N_max, N_max)` where `W[b, v, u] = weight` for enabled edges $(v \to u)$,
     - `bias`: `(B, 1, N_max)`,
     - `act_id`: `(B, N_max)` integer activation IDs,
     - `layer_mask`: `(L_max, B, N_max)` boolean mask of nodes active at topological depth $\ell \in \{1, \dots, L_{\max}\}$.
2. **Vectorized Forward Pass (`device`):**
   - Initialize `state` of shape `(B, P, N_max)` where $P = H \cdot W$; write the 4 coordinate inputs into `state[:, :, 0:4]`.
   - For $\ell = 1 \dots L_{\max}$:
     - Compute pre-activations for active layer nodes via single batched matmul: `pre = torch.bmm(state, W) + bias` (since the graph is a DAG and `state` for layer $\ell$ nodes is zero/unused by earlier layers, `pre` depends only on layers $< \ell$).
     - Apply heterogeneous activations **directly into `state`** by looping over the 7 activation IDs `a in range(7)`:
       ```python
       for a in range(7):
           mask = layer_mask[l] & (act_id == a)  # (B, N_max)
           if mask.any():
               state = torch.where(mask.unsqueeze(1), ACT_FNS[a](pre), state)
       ```
       Updating `state` directly feeds layer $\ell$ outputs into layer $\ell + 1$ while avoiding a third full tensor buffer, keeping peak memory at $O(B \cdot P \cdot N_{\max})$ (~268 MB per tensor at `B=64, 128x128, N_max=64`, vs. ~1.9 GB if stacking 7 full tensors) and running in **~71 ms on CPU** (`<5 ms` on CUDA).
   - Extract the 3 output node indices per genome, reshape to `(B, 3, H, W)`, and apply `rgb` or `hsv` color mapping.

### 2.5 Scale-Invariant Boltzmann Parent Selection (`selection.py`)
Because posterior covariance $\Sigma_t$ contracts monotonically over generations, raw BALD scores $I_t(o_i; \theta)$ decay in magnitude. Applying a fixed inverse temperature $\beta$ to raw scores would degenerate into uniform random drift. Therefore, we standardize scores within each generation:
$$\tilde{s}_i = \frac{I_t(o_i; \theta) - \mu_I}{\sigma_I + \epsilon}, \qquad p_t(i) = \frac{\exp(\beta \, \tilde{s}_i)}{\sum_{j=1}^{N} \exp(\beta \, \tilde{s}_j)}$$
- Default $\beta = 2.0$ (configurable $\beta \in [1.5, 4.0]$), with an optional `adaptive_beta: bool` mode that solves via 1D bisection for $\beta_t$ such that effective parent count $N_{\text{eff}} = \exp(H(p_t)) = M$.
- **Sampling Without Replacement:** Select $M$ parent/winner indices $S_t$ (default $M = 8$ for $N = 64$) via **Gumbel-top-$M$** ($\arg\text{top-}M_i(\beta \tilde{s}_i + g_i)$, $g_i \sim \text{Gumbel}(0, 1)$).
- **Reproduction:** Generate the next population of size $N$ from $S_t$ (plus optional 1–2 elites from $S_t$ carried unchanged or lightly mutated, respecting species niches).


## 3. Perceptual Encoder $\phi(o)$ (`src/efe_picbreeder/encoder/`)

### Interface (`base.py`)
```python
@dataclass
class EncodedBatch:
    embeddings: torch.Tensor               # (B, d) L2-normalized on unit sphere S^{d-1}
    jitter_var: torch.Tensor | None = None # (B,) empirical perturbation variance, or None
    view_embeddings: torch.Tensor | None = None  # (B, V, d) L2-normalized jittered views, or None

class BaseEncoder(ABC):
    dim: int
    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor: ...
    @torch.no_grad()
    def encode_with_jitter(
        self, images: torch.Tensor, num_views: int = 2, max_shift_px: float = 1.0
    ) -> EncodedBatch: ...
```

### Implementations
1. **`DINOv2Encoder` (`dinov2.py`, Primary):**
   - Loads frozen `facebook/dinov2-small` via `transformers.AutoModel` (`d = 384`, ~22M params, ~88 MB).
   - Applies standard ImageNet normalization, resizes only if $H$ or $W$ is not divisible by 14 (otherwise passes native `112x112` or `70x70` directly with `interpolate_pos_encoding=True`).
   - Extracts `[CLS]` token (configurable: `[CLS]` or concatenated `[CLS] + mean(patch_tokens)` projected/normalized) and L2-normalizes to $z_i = \phi(o_i) / \|\phi(o_i)\|_2 \in \mathbb{S}^{383}$.
2. **`CLIPEncoder` (`clip_enc.py`, Pluggable):**
   - Loads frozen `openai/clip-vit-base-patch32` (or `patch16`) vision tower via `transformers.CLIPVisionModelWithProjection` (`d = 512`), resizes to `224x224`, L2-normalizes.
3. **`PixelEncoder` (`pixel.py`, Baseline B):**
   - Downsamples `(B, 3, H, W)` to `32x32` flattened float vector (`d = 3072`), L2-normalized, for raw pixel-space novelty search.

### OOD-Safe Spatial-Jitter Aleatoric Variance
When `alpha_jit > 0`, `encode_with_jitter` generates $V = 2$ subtly perturbed views $\mathcal{T}_v(o_i)$ (1-px cyclic/reflect shift or sub-pixel bilinear warp of $\pm 0.5\text{ px}$), encodes them into L2-normalized embeddings $z(\mathcal{T}_v(o_i)) = \phi(\mathcal{T}_v(o_i)) / \|\phi(\mathcal{T}_v(o_i))\|_2 \in \mathbb{S}^{d-1}$ (stored in `view_embeddings`), and computes:
$$\hat{\sigma}^2_{\text{alea}}(o_i) = \sigma^2_0 + \alpha_{\text{jit}} \cdot \frac{1}{V} \sum_{v=1}^{V} \left\| z(\mathcal{T}_v(o_i)) - \bar{z}(o_i) \right\|_2^2, \qquad \bar{z}(o_i) = \frac{1}{V} \sum_{v=1}^{V} z(\mathcal{T}_v(o_i))$$
with defaults $\sigma^2_0 = 0.05$, $\alpha_{\text{jit}} \in [0, 5.0]$ (setting $\alpha_{\text{jit}} = 0$ disables extra forward passes for the fast single-pass homoscedastic regime). Operating on unit-norm $z \in \mathbb{S}^{d-1}$ keeps the squared dispersion term bounded in $[0, 1]$ and commensurate with $\sigma^2_0 = 0.05$; high-frequency aliasing/chaotic CPPNs suffer large embedding shift under 1-px jitter, suppressing their BALD score even on first sight.


## 4. Online Bayesian Observer $q_t(\theta)$ (`src/efe_picbreeder/observer/`)

### Unified Interface (`base.py`)
```python
@dataclass
class ObserverScores:
    bald: torch.Tensor       # (B,) final selection score I_t(o_i; theta)
    epistemic: torch.Tensor  # (B,) epistemic variance / uncertainty term
    aleatoric: torch.Tensor  # (B,) aleatoric variance term

class BaseObserver(ABC):
    def score(self, batch: EncodedBatch) -> ObserverScores: ...
    def update(self, selected: EncodedBatch, generation: int) -> dict[str, float]: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...
```

### 4.1 Primary Observer: Multi-Scale RFF-BLR (`rff_blr.py`)
Implements exact Bayesian linear regression in the $p$-dimensional RFF space from `RESEARCH_NOTES.md`:
- **Multi-Scale Random Fourier Feature Map $\psi: \mathbb{S}^{d-1} \to \mathbb{R}^p$:**
  - $p = 1024$ features split across $|\mathcal{L}| = 3$ spherical RBF lengthscales $\mathcal{L} = \{0.4, 0.8, 1.4\}$ ($p_\ell \in \{341, 341, 342\}$):
    $$\psi_\ell(z) = \sqrt{\frac{2}{p_\ell}} \cos(\Omega_\ell z + b_\ell), \qquad (\Omega_\ell)_{r,\cdot} \sim \mathcal{N}(0, \ell^{-2} I_d), \quad b_{\ell,r} \sim \mathcal{U}(0, 2\pi)$$
    $$\psi(z) = \frac{1}{\sqrt{|\mathcal{L}|}} \bigoplus_{\ell \in \mathcal{L}} \psi_\ell(z)$$
    so that $\mathbb{E}[\psi(z)^\top \psi(z')] = \frac{1}{|\mathcal{L}|}\sum_{\ell \in \mathcal{L}} \exp(-\|z - z'\|_2^2 / 2\ell^2)$ and $\psi(z)^\top \psi(z) \approx 1$.
  - Fixed frozen $(\Omega_\ell, b_\ell)$ initialized from deterministic seed.
- **Exact Posterior & Closed-Form BALD Score:**
  - Prior precision $\Lambda_0 = \lambda I_p$ ($\lambda = 1.0$), covariance $\Sigma_0 = \lambda^{-1} I_p$ (kept in `float64` on CPU/CUDA; $1024 \times 1024 \times 8\text{ B} = 8\text{ MB}$).
  - For each candidate $z_i = \phi(o_i)/\|\phi(o_i)\|_2$:
    $$\sigma^2_{\text{epi}}(z_i) = \psi(z_i)^\top \Sigma_t \psi(z_i), \qquad I_t(o_i; \theta) = \frac{1}{2} \log\!\left(1 + \frac{\sigma^2_{\text{epi}}(z_i)}{\hat{\sigma}^2_{\text{alea}}(o_i)}\right)$$
- **Exact Rank-$M$ Woodbury Online Update (`<0.3 ms/gen`):**
  - Given selected winners $O_{S_t}$ with feature matrix $\Psi_{S_t} \in \mathbb{R}^{M \times p}$ and noise matrix $R_{S_t} = \mathrm{diag}(\hat{\sigma}^2_{\text{alea}}(o_i))_{i \in S_t}$:
    $$\Lambda_{t+1} = \Lambda_t + \Psi_{S_t}^\top R_{S_t}^{-1} \Psi_{S_t}, \qquad \Sigma_{t+1} = \Sigma_t - \Sigma_t \Psi_{S_t}^\top \!\left(R_{S_t} + \Psi_{S_t} \Sigma_t \Psi_{S_t}^\top\right)^{-1}\! \Psi_{S_t} \Sigma_t$$
  - **Numerical Stability:** Every `cholesky_refresh_interval = 50` generations, recompute $\Sigma_t = \text{cholesky\_inverse}(\Lambda_t)$ to eliminate floating-point drift.
  - **Optional Prior Seeding (`preseed_trivial: bool = True`):** Pre-update $\Lambda_0$ with ~16 trivial stimuli (solid black/white/gray/RGB, linear gradients, IID Gaussian white noise) so the observer starts already knowing blank/noise clusters.
  - **Monotonicity Guarantee & Finite-Rank Regime:** $\Lambda_{t+1} \succeq \Lambda_t \implies \Sigma_{t+1} \preceq \Sigma_t$ universally; acts as an exact sufficient statistic of all historical winners in the $p$-dimensional RFF space (exact Bayesian linear regression without replay drift, subject to finite-rank variance saturation when total observations $N \gtrsim p$).

### 4.2 Neural Ablation Observer: Anchored Heteroscedastic RND Ensemble (`rnd_ensemble.py`)
- **Architecture:**
  - Fixed frozen random target network $f^*(z): \mathbb{R}^d \to \mathbb{R}^m$ (`384 -> 256 -> 64`, GELU, orthogonal init).
  - $K = 5$ independent ensemble members, each predicting mean $\mu_k(z) = f_{\theta_k}(z) + \alpha_{\text{prior}} p_k(z)$ (with frozen randomized prior $p_k$) and clamped log-variance $\log \sigma^2_k(z) \in [\log 0.01, \log 10.0]$.
- **Moment-Matched BALD Upper Bound (avoids $\log K$ MC saturation):**
  $$I_t^{\text{UB}}(o_i; \theta) = \frac{1}{2} \sum_{j=1}^{m} \left[ \log\!\left(\sigma^2_{\text{epi},j}(z_i) + \sigma^2_{\text{alea},j}(z_i)\right) - \frac{1}{K}\sum_{k=1}^{K} \log \sigma^2_{k,j}(z_i) \right]$$
  where $\sigma^2_{\text{epi},j} = \frac{1}{K}\sum_{k=1}^K (\mu_{k,j}(z_i) - \bar{\mu}_j(z_i))^2$ (population variance, `unbiased=False`, required for the Law of Total Variance) and $\sigma^2_{\text{alea},j} = \frac{1}{K}\sum_k \sigma^2_{k,j}(z_i)$ (optionally augmented with $\hat{\sigma}^2_{\text{alea}}(o_i)$ from spatial jitter).
- **Online Training with Stratified Archive Replay (`replay.py`):**
  - Loss: $\beta$-NLL ($\beta_{\text{nll}} = 0.5$) + anchored L2 weight regularization $\lambda_{\text{anc}} \|\theta_k - \theta_{k,0}\|_2^2$, with predicted variance clamped to $\sigma^2_{k,j} \in [\sigma^2_{\min}, \sigma^2_{\max}] = [10^{-2}, 10.0]$.
  - **Stratified Replay Buffer:** Stores historical selected winners $(z_\tau, \text{view\_embeddings}_\tau, \text{gen}_\tau)$ using **reservoir sampling** once capacity `max_archive_size = 10,000` is reached (maintaining uniform historical coverage across all generations). Each generation runs `update_steps = 15` Adam steps using mini-batches composed of **50% newly selected winners $O_{S_t}$ + 50% uniformly sampled archive winners**.
  - Config toggle `use_replay: false` directly enables the catastrophic-forgetting / limit-cycle ablation.

### 4.3 Baseline Observers (`baselines.py`)
All Phase 4 baselines share the exact same `BaseObserver` interface and `EvolutionRunner`:
- **Baseline A (`RandomObserver`):** Returns uniform scores $I_t(o_i) = 0$; Boltzmann selection reduces to uniform random parent sampling.
- **Baseline B (`KnnNoveltyObserver` + `PixelEncoder`):** Computes mean L2 / cosine distance to the $k = 15$ nearest neighbors in the archive + current population in `32x32` pixel space.
- **Baseline C (`KnnNoveltyObserver` + `DINOv2Encoder`, ASAL-style):** Computes mean cosine distance to the $k = 15$ nearest neighbors in frozen L2-normalized DINOv2 space $\mathbb{S}^{383}$.

The lettering above is the original design. The regimes in `scripts/run_ablations.py` are named differently: `baseline_a_pixel_surprisal` uses `PixelSurprisalObserver`, `baseline_b_asal_knn` is the DINOv2 $k$-NN baseline (design Baseline C), `baseline_c_no_replay` is the RND ensemble without replay (design Ablation: No Replay), and `baseline_b_asal_knn_jitter` uses `JitterMatchedKnnObserver`. Uniform random selection remains available as `configs/baseline_random.yaml` and `configs/uniform_random_dinov2.yaml`.


## 5. Diagnostics, Lineage Tracking & Logging (`src/efe_picbreeder/diagnostics/`)

Every run writes to `runs/<exp_name>_seed<S>/`:
1. **`metrics.jsonl` (Per-Generation Scalar Telemetry):**
   - `gen`, `wall_time_s`, `render_ms`, `encode_ms`, `observer_ms`
   - **BALD / Uncertainty:** mean/max/std of $I_t(o_i;\theta)$, $\sigma^2_{\text{epi}}$, $\hat{\sigma}^2_{\text{alea}}$, and effective parent count $N_{\text{eff}} = \exp(H(p_t))$.
   - **CPPN Complexity:** mean/max node count, enabled connection count, topological depth, active species count, activation-type histogram.
   - **Embedding-Space Coverage & Diversity:**
     - Cumulative archive dispersion (mean pairwise cosine distance & KoLeo entropy $-\frac{1}{|\mathcal{A}|}\sum_i \log \min_{j \ne i}\|z_i - z_j\|_2$).
     - Effective rank / spectral entropy of archive covariance $\mathrm{Cov}(Z_{\mathcal{A}})$ in $\mathbb{R}^{384}$.
   - **Limit-Cycle / Revisit Rate:** Fraction of generation-$t$ selected winners whose maximum cosine similarity to archive winners from $>20$ generations earlier exceeds `0.95` (detects catastrophic forgetting loops).
2. **`lineage.json` (Phylogenetic / Branching Tree):**
   - Stores `{genome_id, parent_ids, gen, species_id, bald_score, num_nodes, num_conns, image_path}` for every selected winner, enabling `networkx` branching-tree plots (analogous to Picbreeder phylogenies).
3. **Visual Artifacts (`grids/`, `plots/`):**
   - `grids/gen_{t:04d}.png`: Top-$M$ selected winners (annotated with $I_t$, $\sigma^2_{\text{epi}}$, nodes/edges) + random population sample.
   - `plots/summary.png`: 4-panel dashboard (complexity growth, epistemic vs. aleatoric trajectories, embedding coverage/effective rank, revisit rate).
   - `checkpoints/gen_{t:04d}.pt`: Serialized population, innovation tracker, archive embeddings, and observer state.


## 6. Verification Plan

### 6.1 Phase 3 Mandatory Sanity Checks (`scripts/run_sanity_checks.py`)
Must pass **before** launching full evolutionary runs or ablations:

1. **Sanity Check 1: White Noise & Blank Trap Test:**
   - **Setup:** Construct a diagnostic probe batch of 64 images: 16 IID Gaussian white-noise images, 16 uniform/solid-color blank images, 16 high-frequency aliasing checkerboards/sinusoids, and 16 diverse structured CPPN images (evolved or multi-layer random CPPNs with radial/symmetric motifs). Pre-expose the observer to 8 noise + 8 blank images (simulating Gen 0–2 or `preseed_trivial=True`).
   - **Pass Criteria:**
     - $\text{median}\big(I_t(\text{structured CPPNs})\big) > 2.0 \times \text{median}\big(I_t(\text{white noise})\big)$
     - $\text{median}\big(I_t(\text{structured CPPNs})\big) > 2.0 \times \text{median}\big(I_t(\text{blank})\big)$
     - With spatial jitter enabled ($\alpha_{\text{jit}} > 0$): $\text{median}\big(\hat{\sigma}^2_{\text{alea}}(\text{high-freq aliasing})\big) > 1.5 \times \text{median}\big(\hat{\sigma}^2_{\text{alea}}(\text{structured CPPNs})\big)$.
     - Zero white-noise or blank images appear in the top-8 selected winners.

2. **Sanity Check 2: Decay & Repulsion (Boredom) Test:**
   - **Setup:** Fix a static test batch of 16 distinct structured CPPNs ($A_1 \dots A_{16}$) and a held-out novel batch of 16 distinct structured CPPNs ($B_1 \dots B_{16}$). Repeatedly update the observer $q_t \to q_{t+1}$ on batch $A$ for $T = 10$ steps.
   - **Pass Criteria:**
     - **Monotonic / Strong Decay:** Mean score on repeated batch $A$ drops by $\ge 70\%$ from $t=0$ to $t=10$ (and strictly monotonically for RFF-BLR: $I_{t+1}(A) \le I_t(A)$ at every step).
     - **Repulsion / Relative Novelty Preservation:** At $t=10$, $\text{mean}(I_{10}(B)) > 2.0 \times \text{mean}(I_{10}(A))$, proving the observer becomes "bored" with revisited patterns while remaining sensitive to unseen structured patterns.
     - **No Catastrophic Forgetting (Replay Check):** After subsequently updating for 10 steps on batch $B$, $\text{mean}(I_{20}(A))$ remains $< 0.5 \times \text{mean}(I_0(A))$ (verifying that archive memory prevents limit cycles back to $A$).

### 6.2 Phase 4 Controlled Ablation Matrix (`scripts/run_ablations.py`)
All regimes run under **strictly matched compute & evolutionary budgets**:
- **Fixed Budget (original design):** `pop_size = 64`, `M = 8` parents/gen, `generations = 300` (19,200 CPPN evaluations/run), `render_size = 112x112`, identical NEAT mutation/speciation hyperparameters, **3 independent random seeds** (`seed in {0, 1, 2}`) per regime. The registered Table 1 run instead uses the script defaults `pop_size = 48`, `M = 12`, `generations = 200` and seeds `42, 137, 256, 512, 1024` (step `p1_ablations` of `scripts/run_all_reruns.py`), with the five regimes `baseline_a_pixel_surprisal`, `baseline_b_asal_knn`, `baseline_c_no_replay`, `full_ensemble_replay` and `full_rff_blr`; `--regimes` adds `full_exact_gp` and `baseline_b_asal_knn_jitter` (see section 4.3 for the mapping to the table below).

| Regime | Encoder $\phi(o)$ | Observer $q_t(\theta)$ | Replay / Memory | Selection | Purpose |
|---|---|---|---|---|---|
| **Baseline A** | None (logged w/ DINOv2 post-hoc) | `RandomObserver` | None | Uniform | Neutral CPPN-NEAT drift floor |
| **Baseline B** | `PixelEncoder` (`32x32`) | `KnnNoveltyObserver` ($k=15$) | Archive | Boltzmann ($\beta=2$) | Tests pixel-space novelty (expected to chase noise/high-freq textures) |
| **Baseline C** | Frozen `DINOv2-S/14` | `KnnNoveltyObserver` ($k=15$) | Archive | Boltzmann ($\beta=2$) | ASAL-style static FM novelty search |
| **Full Model (Exact RFF-BLR)** | Frozen `DINOv2-S/14` (+ jitter) | `RffBlrObserver` ($p=1024$) | Exact $\Lambda_t$ (infinite) | Scale-inv Boltzmann | Primary EFE/BALD model; exact epistemic/aleatoric separation |
| **Full Model (Ensemble+Replay)** | Frozen `DINOv2-S/14` (+ jitter) | `RndEnsembleObserver` ($K=5$) | Stratified 50/50 Replay | Scale-inv Boltzmann | Neural Bayesian observer comparison |
| **Ablation: No Replay** | Frozen `DINOv2-S/14` | `RndEnsembleObserver` ($K=5$) | **Disabled** | Scale-inv Boltzmann | Isolates catastrophic forgetting & limit-cycle revisit rate |

**Primary Comparison Metrics (evaluated uniformly in frozen DINOv2 space across all regimes):**
1. Embedding-space coverage (KoLeo entropy & effective rank of archive covariance).
2. CPPN structural complexification (mean/max nodes & edges over generations).
3. Limit-cycle revisit rate (fraction of late-generation winners revisiting $>20$-gen-old clusters).
4. Qualitative visual inspection of final generation grids and phylogenetic lineage trees.
