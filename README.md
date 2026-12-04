# EFE-Picbreeder

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cdenn016/PicBreeder_EFE/blob/main/notebooks/EFE_Picbreeder_Colab_GPU.ipynb)

**Expected Free Energy (BALD)-Driven Automated Picbreeder** — an open-ended visual evolution system combining a vectorized PyTorch **CPPN-NEAT** engine, frozen pretrained foundation-model perceptual encoders (**DINOv2** / **CLIP**), and an online **Bayesian observer** $q_t(\theta)$ that selects evolutionary parents by maximizing **Bayesian Active Learning by Disagreement (BALD)** epistemic value.

---

## 1. Overview & Core Hypothesis

Human-in-the-loop Picbreeder (Secretan et al., 2008) produces remarkable open-ended visual morphologies because human selectors continuously gravitate toward patterns that are *structured yet surprising* while growing bored with both trivial uniformity and unstructured noise. Existing automated approaches either lack semantic visual priors (pixel novelty / scratch autoencoders), lock onto fixed taxonomies (ImageNet classifiers), or use static distance metrics (ASAL-style $k$-NN) without separating **reducible epistemic uncertainty** from **irreducible aleatoric noise**.

**Core Hypothesis:** Replacing the human selector with an online Bayesian observer $q_t(\theta)$ operating in frozen foundation-model embedding space $z_i = \phi(o_i)/\|\phi(o_i)\|_2 \in \mathbb{S}^{d-1}$ and selecting parents by maximizing BALD mutual information $I_t(o_i; \theta)$ drives sustained **CPPN structural complexification**, **uniform semantic coverage**, **zero evolutionary limit cycles**, and **immunity to both white-noise/blank traps and high-frequency aliasing**.

### Key Engineering & Scientific Features
- **Custom Vectorized PyTorch CPPN-NEAT:** ~300 LOC topological-layer batched renderer (`torch.bmm` + 7-primitive masked dispatch: `gaussian`, `sin`, `cos`, `tanh`, `sigmoid`, `abs`, `identity`) with strict DAG invariants, global innovation tracking, and dynamic $\delta$-speciation (~71 ms/gen on CPU for $B=64, 128\times 128$).
- **Exact Online Bayesian Observer (Multi-Scale RFF-BLR / Online GP):** Sub-millisecond rank-$M$ `float64` Woodbury updates with periodic Cholesky refresh, exact infinite sufficient-statistic memory ($\Sigma_{t+1} \preceq \Sigma_t$), and closed-form BALD.
- **OOD-Safe Spatial-Jitter Aleatoric Variance:** Measures perceptual shift sensitivity under subtle sub-pixel spatial perturbations directly on $\mathbb{S}^{d-1}$, suppressing high-frequency moiré/aliasing CPPNs on first sight without fragile learned variance heads.
- **Neural Observer Baseline:** Anchored Heteroscedastic RND Ensemble ($K=5$) with moment-matched BALD upper bound (eliminating $\log K$ MC saturation), $\beta$-NLL, and 50/50 stratified reservoir-sampled archive replay.

---

## 2. Mathematical Formulation

### 2.1 Conditional Predictive BALD (Expected Free Energy)
To avoid the unconditional density trap (where $H[p(Z \mid \theta)]$ integrates out the candidate $o_i$), selecting candidate $o_i$ induces a conditional predictive distribution $p(Y \mid z_i, \theta)$ over a probe variable $Y \in \mathbb{R}^m$ given $z_i = \phi(o_i)/\|\phi(o_i)\|_2 \in \mathbb{S}^{d-1}$:

$$I_t(o_i; \theta) \triangleq I_t(Y; \Theta \mid z_i) = H\!\left[\mathbb{E}_{q_t(\theta)}[p(Y \mid z_i, \theta)]\right] - \mathbb{E}_{q_t(\theta)}\!\left[H[p(Y \mid z_i, \theta)]\right] \ge 0.$$

The first term captures **total predictive uncertainty** (epistemic + aleatoric); subtracting **expected aleatoric uncertainty** isolates pure **epistemic information gain**.

### 2.2 Exact Closed-Form Multi-Scale RFF-BLR & Spatial-Jitter Aleatoric Variance
We map $z_i \in \mathbb{S}^{d-1}$ via a frozen multi-scale Random Fourier Feature map $\psi: \mathbb{S}^{d-1} \to \mathbb{R}^p$ ($p = 1024$ across lengthscales $\mathcal{L} = \{0.4, 0.8, 1.4\}$):

$$\psi(z) = \frac{1}{\sqrt{|\mathcal{L}|}} \bigoplus_{\ell \in \mathcal{L}} \sqrt{\frac{2}{p_\ell}} \cos(\Omega_\ell z + b_\ell), \qquad (\Omega_\ell)_{r,\cdot} \sim \mathcal{N}(0, \ell^{-2} I_d), \quad b_{\ell,r} \sim \mathcal{U}(0, 2\pi).$$

Under a factorized Gaussian linear model with prior precision $\Lambda_0 = \lambda I_p$ and empirical observation noise $\hat{\sigma}^2_{\text{alea}}(o_i)$, the posterior covariance $\Sigma_t = \Lambda_t^{-1}$ yields the **exact closed-form BALD score** (in nats per output dimension):

$$I_t(o_i; \theta) = \frac{1}{2} \log\!\left(1 + \frac{\psi(z_i)^\top \Sigma_t \psi(z_i)}{\hat{\sigma}^2_{\text{alea}}(o_i)}\right),$$

where **OOD-safe spatial-jitter aleatoric variance** is measured over $V=2$ subtle sub-pixel spatial shifts $\mathcal{T}_v$:

$$\hat{\sigma}^2_{\text{alea}}(o_i) = \sigma^2_0 + \alpha_{\text{jit}} \cdot \frac{1}{V} \sum_{v=1}^V \left\| z(\mathcal{T}_v(o_i)) - \bar{z}(o_i) \right\|_2^2, \qquad \sigma^2_0 = 0.05.$$

After selecting $M$ winners $S_t$ with features $\Psi_{S_t} \in \mathbb{R}^{M \times p}$ and noise matrix $R_{S_t} = \operatorname{diag}(\hat{\sigma}^2_{\text{alea}}(o_i))_{i \in S_t}$, the posterior updates exactly via rank-$M$ Woodbury (<0.3 ms/gen):

$$\Lambda_{t+1} = \Lambda_t + \Psi_{S_t}^\top R_{S_t}^{-1} \Psi_{S_t}, \qquad \Sigma_{t+1} = \Sigma_t - \Sigma_t \Psi_{S_t}^\top \!\left(R_{S_t} + \Psi_{S_t} \Sigma_t \Psi_{S_t}^\top\right)^{-1}\! \Psi_{S_t} \Sigma_t.$$

Because $\Lambda_{t+1} \succeq \Lambda_t \implies \Sigma_{t+1} \preceq \Sigma_t$ in the Loewner order, RFF-BLR maintains **exact infinite memory** of all historical winners and is mathematically immune to catastrophic forgetting and limit cycles.

### 2.3 Neural Variant: Anchored Heteroscedastic RND Ensemble + Stratified Replay
For the neural ablation observer ($K=5$ ensemble members predicting $\mu_k(z) = f_{\theta_k}(z) + \alpha_{\text{prior}} p_k(z)$ and clamped $\log \sigma^2_k(z)$ against a frozen random target $f^*(z)$), we use the **moment-matched Gaussian BALD upper bound** (eliminating $\log K$ discrete-mixture saturation):

$$I_t^{\text{UB}}(o_i; \theta) = \frac{1}{2} \sum_{j=1}^m \left[\log\!\left(\sigma^2_{\text{epi},j}(z_i) + \sigma^2_{\text{alea},j}(z_i)\right) - \frac{1}{K}\sum_{k=1}^K \log \sigma^2_{k,j}(z_i)\right],$$

trained online via $\beta$-NLL ($\beta_{\text{nll}} = 0.5$) + anchored L2 regularization $\lambda_{\text{anc}}\|\theta_k - \theta_{k,0}\|_2^2$ on mini-batches mixing **50% newly selected winners** with **50% uniform samples from a reservoir-sampled archive buffer**.

### 2.4 Scale-Invariant Boltzmann Parent Selection
To maintain constant selection pressure as $\Sigma_t$ contracts across generations, BALD scores are standardized per generation and $M$ distinct parents are sampled without replacement via **Gumbel-top-$M$**:

$$\tilde{s}_i = \frac{I_t(o_i; \theta) - \mu_I}{\sigma_I + \epsilon}, \qquad p_t(i) \propto \exp(\beta \, \tilde{s}_i), \qquad S_t = \arg\operatorname{top-}M_i\!\left[\beta \tilde{s}_i + G_i\right].$$

---

## 3. Quickstart & CLI Reference

### Installation
```bash
pip install -e ".[dev]"
```

### Run Unit & Integration Tests
```bash
pytest  # 136/136 unit & integration tests
```

### Phase 3: Mandatory Observer Sanity Checks
Validates both `RffBlrObserver` and `RndEnsembleObserver` on real `facebook/dinov2-small` embeddings against the White Noise & Blank Trap and Decay & Repulsion invariants:
```bash
python scripts/run_sanity_checks.py --device auto --render-size 112 --seed 0
```

### Run a Single Evolutionary Experiment
```bash
# Recommended compute-matched default: Multi-Scale RFF-BLR + DINOv2-S/14 + HSV color space
python scripts/run_evolution.py --config configs/rff_dinov2_hsv.yaml --seed 42 --generations 100

# Opt-in Kumar et al. (2025) App. A.1-A.2 Picbreeder-Exact preset (zero-centered acts, d=1.4r, picbreeder_hsv)
python scripts/run_evolution.py --config configs/picbreeder_exact_rff.yaml --seed 42 --generations 100

# Dual-backbone perceptual lens: DINOv2 + CLIP fused on S^{895}
python scripts/run_evolution.py --config configs/rff_dinov2_clip.yaml --seed 42 --generations 100

# RGB baseline & neural RND ensemble variant
python scripts/run_evolution.py --config configs/default_rff_dinov2.yaml --seed 42 --generations 100
python scripts/run_evolution.py --config configs/ensemble_rnd_dinov2.yaml --seed 42 --generations 100
```

### Phase 8: Kumar et al. (2025) Exact Protocol Alignment
```bash
# Lossless NEAT -> Dense MLP layerization, high-PSNR SGD & ReLU twins, PCA symmetry, column sweeps & dense forgetting
python scripts/run_kumar_alignment.py --workers 6
```

### Phase 9 & 10: Semantic Emergence Audit & EoT-Hardened Multi-Niche Branching EFE
```bash
# Phase 9: 2,736-image pure-epistemic CLIP audit + 3-regime (Pure EFE vs. Broad Semantic EFE vs. Fixed-Goal Skull) benchmark
python scripts/run_semantic_emergence.py --seed 42 --pop-size 48 --num-parents 12 --generations 100 --render-size 112 --jitter-views 1

# Phase 10A/B: EoT-Hardened Semantic EFE (ViT-B/32, 64 concrete concepts vs. 10 abstract/symmetry controls) + Multi-Niche Branching Archive
python scripts/run_branching_efe.py --generations 120 --render-size 112 --pop-size 48 --num-parents 12 --seed 42 --output-dir outputs/phase10_branching
python scripts/run_branching_efe.py --generations 500 --render-size 112 --pop-size 48 --num-parents 12 --seed 42 --output-dir outputs/phase10_branching_500

# Phase 10C/D: ViT-B/16 (196 patches, lambda_prag=1.5) 1,000–2,000-gen CPU BF16 Scale-Up
python scripts/run_branching_efe.py --config configs/semantic_branching_vitb16.yaml --generations 1000 --output-dir outputs/phase10_branching_vitb16_1000
python scripts/run_branching_efe.py --config configs/semantic_branching_vitb16.yaml --generations 2000 --output-dir outputs/phase10_branching_vitb16_2000 --resume

# Phase 10E: 3-Seed Controlled Phase 10 Ablation (No-BALD vs. No-EoT vs. Full EoT-EFE, 200 gens × 3 seeds)
python scripts/run_phase10_ablation.py --resume
```

### Phases 11 & 12A–C: Exaptation Bursts, Object UFR Showdown, Picbreeder Basis & Cascading Exaptation
```bash
# Phase 11: Two-Timescale Opportunistic Exaptation Bursts (120-gen detail-aware bursts vs. Gen-0 controls)
python scripts/run_exaptation_bursts.py

# Phase 12A: Kumar-Exact UFR vs. FER Showdown on Autonomously Evolved Recognizable Objects (eye, apple, mushroom)
python scripts/run_object_ufr_showdown.py

# Phase 12B: Picbreeder-Exact [-1, 1] Basis (picbreeder_hsv, r=1.4, no abs) + 300-Gen Branching + 80-Gen Bursts
python scripts/run_picbreeder_basis_branching.py

# Phase 12C: Closed-Loop Cascading Exaptation vs. Matched-Budget (17,760 evals) Flat Branching Control
python scripts/run_cascading_exaptation.py
```

### Phase 4: Controlled Multi-Seed Ablation Suite
```bash
python scripts/run_ablations.py --seeds 42 137 --pop-size 48 --num-parents 12 --generations 100 --resume
```

### Phase 5: Multi-Backbone Fusion & Spatial-Jitter Sweep
```bash
python scripts/run_phase5_experiments.py --seed 42 --pop-size 48 --num-parents 12 --generations 100 --resume
```

### High-Resolution Hero Gallery Rendering
```bash
# Run the 200-generation HSV full_rff_blr Hero Run and render all 512x512 gallery artifacts
python scripts/render_gallery.py --run-hero --run-dir outputs/hero_run

# Or re-render high-res gallery visuals from an existing run directory
python scripts/render_gallery.py --run-dir outputs/hero_run --render-size 512
```

---

## 4. Phase 3 Sanity Check Results

Both online Bayesian observers pass **all** mandatory Phase 3 invariants on `facebook/dinov2-small` (`112×112`, report saved to `runs/sanity_checks/sanity_report.json`):

| Observer | Check 1: Struct / Noise BALD (Req $>2\times$) | Check 1: Struct / Blank BALD (Req $>2\times$) | Check 1: Alias / Struct $\hat{\sigma}^2_{\text{alea}}$ (Req $>1.5\times$) | Check 1: Top-8 Noise/Blank (Req $=0$) | Check 2: $A$ Decay $t_0 \to t_{10}$ (Req $\ge 70\%$) | Check 2: Repulsion $B_{10}/A_{10}$ (Req $>2\times$) | Check 2: Memory $A_{20}/A_0$ (Req $<50\%$) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`RffBlrObserver`** | **5.22×** | **2.15×** | **7.09×** | **0 / 8** | **96.8%** *(strictly monotone)* | **23.81×** | **3.2%** | **PASS** |
| **`RndEnsembleObserver`** | **114.38×** | **4.42×** | **23.09×** | **0 / 8** | **95.4%** | **22.06×** | **11.7%** | **PASS** |

---

## 5. Phase 4 Controlled Ablation Results

Evaluated across **5 regimes × 2 seeds** (`seeds = [42, 137]`, strictly matched budget: `pop_size = 48`, `M = 12`, `generations = 100`, `112×112`, evaluated uniformly post-hoc in both frozen DINOv2 and frozen CLIP spaces; full analysis in [ABLATION_REPORT.md](ABLATION_REPORT.md)):

| Regime | Final DINOv2 Erank | Final DINOv2 KoLeo | Final CLIP Erank | Archive DINOv2 KoLeo | Final Mean Nodes | Final Mean Conns | Active Species | Mean Revisit ($\Delta t \ge 10$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_a_pixel_surprisal` | 17.71 ± 0.24 | −0.791 ± 0.033 | 18.04 ± 0.64 | −3.704 ± 0.136 | 12.32 ± 0.09 | 22.74 ± 0.11 | 9.0 ± 0.0 | 0.5380 ± 0.0472 |
| `baseline_b_asal_knn` | 23.97 ± 0.66 | −0.427 ± 0.053 | **21.80 ± 1.18** | −2.790 ± 0.104 | 16.05 ± 0.80 | 32.50 ± 3.75 | 6.0 ± 2.0 | 0.0005 ± 0.0005 |
| `baseline_c_no_replay` | 22.53 ± 1.36 | −0.500 ± 0.072 | 19.15 ± 0.86 | −1.941 ± 0.144 | 15.49 ± 0.86 | 27.82 ± 0.78 | 4.0 ± 1.0 | 0.0111 ± 0.0009 |
| `full_ensemble_replay` | 23.27 ± 0.49 | −0.475 ± 0.029 | 16.98 ± 1.45 | −2.538 ± 0.008 | **20.80 ± 2.07** | **42.20 ± 6.72** | 4.5 ± 0.5 | 0.0051 ± 0.0023 |
| **`full_rff_blr`** | **25.77 ± 0.22** | **−0.417 ± 0.025** | 17.39 ± 0.37 | **−0.525 ± 0.014** | 20.47 ± 1.74 | 39.84 ± 0.28 | 8.0 ± 1.0 | **0.0000 ± 0.0000** |

**Key Findings:**
1. **Exact Multi-Scale RFF-BLR (`full_rff_blr`)** achieves **0.000 revisit rate**, highest final-population DINOv2 effective rank (**25.77**), vastly superior archive KoLeo uniformity (**−0.525** vs. −1.94 to −3.70), and clean noise-free stepping-stone lineages across 8.0 active species.
2. **Stratified Replay** cuts neural revisit rate by **2.18×** (`0.0111 → 0.0051`) and boosts structural complexification by **+34.3% nodes** and **+51.7% connections**.
3. **Aleatoric Jitter Suppression** prevents the high-frequency moiré/aliasing trap seen in ASAL $k$-NN (`baseline_b_asal_knn` Gen 66–88), revealing a classic texture-vs-structure trade-off on CLIP effective rank investigated further in Phase 5.

![Phase 4 Ablation Curves](outputs/ablations/figures/ablation_curves.png)

---

## 6. Phase 5: Multi-Backbone Fusion, HSV Color & Spatial-Jitter Sweep

To causally isolate the role of spatial-jitter aleatoric suppression and test richer visual representations (`HSV` output space and dual-backbone `DINOv2 + CLIP` fusion on $\mathbb{S}^{895}$), we compared 4 controlled Exact RFF-BLR regimes under a strictly matched budget (`seed = 42`, `pop_size = 48`, `M = 12`, `generations = 100`, `112×112`; full analysis in [PHASE5_REPORT.md](PHASE5_REPORT.md) and [`outputs/phase5/summary.json`](outputs/phase5/summary.json)):

| Regime | Final DINOv2 Erank | Final CLIP Erank | Final CLIP Cos Dist | Archive KoLeo (Native / DINOv2) | Archive Erank (Native / DINOv2) | Final DINOv2 Jitter | Mean Nodes / Conns | Revisit ($\Delta t \ge 10$) | Wall Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rff_dinov2_jit0` ($\alpha_{\text{jit}}=0.0$) | 25.55 | **22.56** | 0.114 | −0.536 / −0.536 | 78.47 / 78.47 | 0.0108 *(2.85×)* | 17.3 / 40.9 | **0.0000** | **55.4** |
| `rff_dinov2_jit2` ($\alpha_{\text{jit}}=2.0$) | 25.08 | 19.44 | 0.120 | −0.518 / −0.518 | 83.24 / 83.24 | 0.0038 | **22.3 / 44.9** | **0.0000** | 145.9 |
| **`rff_dinov2_hsv`** (HSV, $\alpha_{\text{jit}}=2.0$) | 27.90 | 21.65 | 0.117 | **−0.454 / −0.454** | 90.19 / **90.19** | **0.0036** | 19.5 / 39.3 | **0.0000** | 128.9 |
| **`rff_dinov2_clip`** ($\mathbb{S}^{895}$, $\alpha_{\text{jit}}=2.0$) | **28.98** | 20.02 | **0.135** | −0.728 / −0.536 | **102.84** / 82.43 | 0.0046 | 18.3 / 36.1 | **0.0000** | 197.9 |

**Key Findings:**
1. **Causal Confirmation of the Jitter Penalty:** Disabling spatial jitter (`α_jit = 0.0`) causes final-population DINOv2 jitter to jump **2.85×** (`0.0038 → 0.0108`), triggers high-frequency moiré/static aliasing by Gen 66–88, inflates CLIP erank (`22.56`), and suppresses node growth by **−22.3%** (`22.3 → 17.3`).
2. **Best Compute-Matched Default (`rff_dinov2_hsv`):** Switching CPPN outputs to HSV yields the **best archive KoLeo spacing (`−0.454`)**, highest uniform DINOv2 archive effective rank (**`90.19`**), strong dual-backbone final erank (`27.90` DINOv2 / `21.65` CLIP), lowest aliasing jitter (`0.0036` DINOv2 / `0.0009` CLIP), and painterly Picbreeder stepping stones (`configs/rff_dinov2_hsv.yaml`).
3. **Peak Joint Final-Population Coverage (`rff_dinov2_clip`):** Fusing `facebook/dinov2-small` and `openai/clip-vit-base-patch32` on $\mathbb{S}^{895}$ (`MultiBackboneEncoder`, `configs/rff_dinov2_clip.yaml`) achieves peak final DINOv2 erank (**`28.98`**), final DINOv2 KoLeo (**`−0.333`**), CLIP cosine spread (**`0.135`**), CLIP KoLeo (**`−1.112`**), and native archive erank (**`102.84`**) with crisp graphic figure-ground motifs.
4. **Universal Zero-Revisit Stability:** All four exact RFF-BLR regimes maintain an exact **`0.0000`** lag-10 revisit rate across 100 generations.

![Phase 5 Multi-Backbone & Jitter Sweep Comparison](outputs/phase5/figures/phase5_comparison.png)

---

## 7. 200-Generation High-Resolution Hero Gallery

To showcase open-ended CPPN-NEAT complexification over an extended horizon, we ran a **200-generation HSV `full_rff_blr` Hero Run** (`facebook/dinov2-small`, `pop_size = 48`, `M = 12`, `112×112` evolution resolution, `seed = 42`, **305.3 s** total wall time on CPU; full metrics in [`outputs/hero_run/hero_summary.json`](outputs/hero_run/hero_summary.json)) and re-rendered the winning phylogenetic lineage at **512×512**:

| Metric | Initial (Gen 0) | Final (Gen 199) | Notes |
| :--- | ---: | ---: | :--- |
| **CPPN Complexity (Mean / Max Nodes)** | 9.0 / 9 | **31.9 / 34** | Sustained topological growth (depth `10.0`) |
| **CPPN Connections (Mean / Max Edges)** | 14.0 / 14 | **69.2 / 74** | `4.9×` edge complexification |
| **Archive Effective Rank (DINOv2)** | 7.11 | **96.58** | Across 2,400 archived winners |
| **Pairwise Cosine Distance / KoLeo** | — | **0.588 / −0.468** | Broad, uniform semantic dispersion |
| **Limit-Cycle Revisit Rate** | — | **0.000** | Mean `0.0004` across all 200 generations |
| **Traced Hero Lineage** | Gen 0 (`N=9, E=14`) | Gen 199 (`N=33, E=72`) | Unbroken 200-gen chain (`BALD 1.402 → 0.282`) |

### Stepping-Stone Poster (512×512)
![200-Gen High-Res Stepping Stones](outputs/hero_run/hero_stepping_stones_512.png)

### 2,400-Node Branching Phylogeny & Evolution Timelapse
- **Branching Phylogeny Tree** (`2,400` archived winners with 16 embedded CPPN thumbnails): [`outputs/hero_run/phylogeny_tree.png`](outputs/hero_run/phylogeny_tree.png)
- **200-Frame Animated Timelapse** (`256×256` top winner per generation): [`outputs/hero_run/evolution_timelapse.gif`](outputs/hero_run/evolution_timelapse.gif)

![200-Gen Phylogeny Tree](outputs/hero_run/phylogeny_tree.png)

---

## 8. Phase 6: Weight-Space Disentanglement (UFR vs. FER)

Testing Kenneth Stanley's **Unified Factored Representation (UFR)** vs. **Fractured Entangled Representation (FER)** hypothesis under fully automated EFE/BALD evolution ([WEIGHT_SPACE_REPORT.md](WEIGHT_SPACE_REPORT.md)): sweeping a *single* connection weight $w_e \mapsto w_e + \delta$ ($\delta \in [-2, +2]$) of the 200-gen EFE Hero (`N=33, E=72, D=13`) vs. an exact-topology SGD Twin fitted to the exact same target image (`PSNR = 33.96 dB`):

- **1.82× higher Path Straightness** in frozen DINOv2-S/14 space (`0.432` vs. `0.237`; **2.17×** vs. matched-topology random CPPN at `0.199`).
- **4.35× lower Mid-Sweep Spatial Jitter** (`0.0017` vs. `0.0074` for the SGD Twin), preserving clean ribbon articulation while the SGD Twin fractures into chromatic blotches and halo artifacts.
- **Visual Artifacts:** [Weight-Sweep Comparison](outputs/weight_space/efe_vs_sgd_weight_sweep.png) · [Animated Hero Weight Articulation](outputs/weight_space/hero_weight_articulation.gif) · [Raw Summary](outputs/weight_space/summary.json)

![EFE vs. SGD Weight-Space Sweep](outputs/weight_space/efe_vs_sgd_weight_sweep.png)

---

## 9. Phase 7A: 3-Seed Basis-Agnostic UFR & Catastrophic Forgetting

Extending Phase 6 across **3 matched evolutionary seeds (`42, 137, 256`)** with basis-agnostic random-direction sweeps, hidden-layer bilateral symmetry energy, and masked cyclic fine-tuning ([UFR_FORGETTING_REPORT.md](UFR_FORGETTING_REPORT.md), [`outputs/ufr_forgetting/summary.json`](outputs/ufr_forgetting/summary.json)):

| Probe / Metric (3-Seed `mean ± std`) | EFE Hero (HSV) | SGD Twin (Exact DAG) | Takeaway |
| :--- | :---: | :---: | :--- |
| **Coord. Sweep Straightness ($\uparrow$)** | **0.314 ± 0.093** | 0.252 ± 0.053 | **1.25×** higher |
| **Coord. Sweep Mid-Jitter ($\downarrow$)** | **0.00244 ± 0.00106** | 0.00621 ± 0.00360 | **2.55×** lower |
| **P1 Random-Dir Straightness ($\uparrow$)** | **0.242 ± 0.086** | 0.166 ± 0.024 | **1.46×** higher (**2.35×** on Seed 42) |
| **P1 Random-Dir Mid-Jitter ($\downarrow$)** | **0.00277 ± 0.00135** | 0.00568 ± 0.00319 | **2.05×** lower (**3.26×** on Seed 42) |
| **P1 Min Identity Retention ($\uparrow$)** | **0.729 ± 0.110** | 0.658 ± 0.018 | **+0.071** (**+0.220** on Seed 42) |
| **P2 Hidden Sym. Energy $L_{\text{sym}}$ ($\downarrow$)** | 0.841 ± 0.279 | 0.792 ± 0.160 | Comparable (~2× below output `1.64 / 1.83`) |
| **P3 In-Mask Final MSE on $M$ ($\downarrow$)** | **0.00262 ± 0.00084** | 0.00416 ± 0.00145 | **1.59×** better adaptation (3/3 seeds) |
| **P3 Held-Out MSE on $\bar{M}$ ($\downarrow$)** | 0.01019 ± 0.00326 | 0.01016 ± 0.00206 | Matched overall; **1.70×** lower on deep Seed 42 |
| **P3 Full-Image DINOv2 Drift ($\downarrow$)** | **0.3059 ± 0.0446** | 0.3078 ± 0.0947 | Matched overall; **1.61×** lower on deep Seed 42 |

![Phase 7A 3-Seed UFR and Catastrophic Forgetting Results](outputs/ufr_forgetting/ufr_forgetting_results.png)

---

## 10. Phase 7B: Interactive Weight-Space & Hybrid Human+EFE Explorer

A zero-dependency local web application (Python stdlib `ThreadingHTTPServer` + dark-mode SPA) offering:
1. **Live Weight-Space Articulator:** Select any saved checkpoint (default `outputs/hero_run/checkpoints/gen_0199.pt`), drag the top-8 most sensitive enabled weights ($\delta \in [-2, +2]$) for live `256×256` CPPN rendering, or toggle Ping-Pong Animate.
2. **Hybrid Human + EFE Picbreeder:** Interactive 3×4 grid combining exact RFF-BLR BALD $\tilde{I}_t(o_i;\theta)$ with human-clicked pragmatic preferences $\tilde{u}_C(o_i)$ via $\text{Score}(o_i) = \tilde{I}_t(o_i;\theta) + \lambda_{\text{prag}} \cdot \tilde{u}_C(o_i)$ ($\lambda_{\text{prag}} \in [0, 3]$).
3. **Gallery & Ablations Viewer:** Curated PNG/GIF showcase with category filters and click-to-zoom lightbox.

```bash
python scripts/launch_explorer.py --host 127.0.0.1 --port 8765
# Headless / no auto-open:
python scripts/launch_explorer.py --host 127.0.0.1 --port 8765 --no-browser
```

---

## 11. Phase 8: Kumar et al. (2025) Exact Protocol Alignment

To eliminate the under-trained sparse-SGD confound and align strictly with Kumar, Clune, Lehman & Stanley (2025, Appendices A–F) and Lehman & Stanley (2026), we implemented lossless NEAT-to-dense-MLP layerization (`LayerizedCPPN`, `max_abs_diff <= 3.5e-6` across all 3 deep HSV Hero seeds `42, 137, 256`), trained identical-capacity **Layerized SGD Twins** (App. C, mean **`39.59 dB`** PSNR; `42.2 dB` on Seed 42) and **ReLU-Only MLPs** (App. E, mean **`40.69 dB`** PSNR; `42.0 dB` on Seeds 42 & 256), and added an opt-in Appendix A.1–A.2 **Picbreeder-Exact preset** ([`configs/picbreeder_exact_rff.yaml`](configs/picbreeder_exact_rff.yaml): zero-centered activations excluding `abs`, radial scaling $d = 1.4\sqrt{x^2+y^2}$, and `picbreeder_hsv` mapping $\text{hsv2rgb}(h \bmod 1, \text{clip}(s,0,1), \text{clip}(|v|,0,1))$). Full analysis in [KUMAR_ALIGNMENT_REPORT.md](KUMAR_ALIGNMENT_REPORT.md) and [`outputs/kumar_alignment/summary.json`](outputs/kumar_alignment/summary.json):

| Diagnostic Metric (3-Seed `mean ± std`) | Layerized EFE Hero | Layerized SGD Twin (App. C) | ReLU-Only MLP (App. E) |
| :--- | :---: | :---: | :---: |
| **Target PSNR (dB $\uparrow$)** | **Exact ($\infty$)** | `39.59 ± 3.55` | `40.69 ± 1.87` |
| **Novel Latent Maps (`\|ρ\| ≤ 0.98`, $\downarrow$)** | **`11.7 ± 1.9` (11.2%)** | `95.3 ± 26.0` (80.6%, **8.2×**) | `71.0 ± 29.3` (60.7%, **6.1×**) |
| **PCA-Basis Hidden Symmetry $L_{\text{sym}}$ ($\downarrow$)** | **`1.247 ± 0.166`** | `1.617 ± 0.039` | `1.654 ± 0.218` |
| **Col-Sweep Path Straightness ($R=16$, $\uparrow$)** | `0.234 ± 0.096` *(S42: **0.369**)* | `0.244 ± 0.081` *(S42: 0.347)* | `0.157 ± 0.028` *(act: 0.213)* |
| **Col-Sweep Mid-Sweep Jitter ($\downarrow$)** | **`0.0027 ± 0.0011`** | `0.0034 ± 0.0017` | `0.0059 ± 0.0017` |
| **Col-Sweep Min Identity Retention ($\uparrow$)** | `0.757 ± 0.104` *(S42: **0.896**)* | `0.751 ± 0.012` *(S42: 0.767)* | `0.844 ± 0.019`* *(act: 0.775)* |
| **Col-Sweep Symmetry Energy $E_{\text{sym}}$ ($\downarrow$)** | **`1.556 ± 0.210`** | `1.686 ± 0.154` | `1.761 ± 0.101` |
| **Dense Masked Forgetting MSE on $\bar{M}$ ($\downarrow$)** | `0.0139 ± 0.0013` | **`0.0114 ± 0.0030`** | `0.0125 ± 0.0034` |
| **Dense Masked DINOv2 Cosine Drift ($\downarrow$)** | `0.369 ± 0.249` | **`0.192 ± 0.053`** | `0.249 ± 0.141` |

*\*25% of sampled ReLU columns are dead neurons (`12.0/16` active vs. `16/16` for EFE & SGD), inflating all-16 ReLU Identity Retention (`0.844` all vs. `0.775` active).*

**Key Findings:**
1. **8.2× Fewer Novel Latent Maps & True Basis-Independent Symmetry:** Even at 42 dB pixel-identical PSNR, dense SGD fills **80.6%** of hidden slots with fractured blotches vs. **11.2%** for Layerized EFE (**8.2×** fewer novel maps), and orthonormal layer-wise **PCA** fails to recover symmetry (`PCA L_sym = 1.617` SGD / `1.654` ReLU vs. **`1.247`** EFE, lower on all 3 seeds).
2. **Cleaner Basis-Agnostic Layer-Column Articulation:** Across paired random `(layer_idx, col_idx, u)` perturbations, Layerized EFE achieves lower spatial jitter (`0.0027` vs. `0.0034` / `0.0059`), lower sweep symmetry energy (`1.556` vs. `1.686` / `1.761`), and leads on deep Seed 42 in Straightness (`0.369` vs. `0.347` / `0.118`) and Min Identity Retention (`0.896` vs. `0.767`).
3. **The `UFR+X` Free-Capacity Forgetting Discovery:** Whereas sparse-topology fine-tuning in Phase 7A yielded **1.70× lower forgetting** on deep Seed 42, fine-tuning the full dense `LayerizedCPPN` with Adam reverses held-out MSE (`0.0139` vs. `0.0114` SGD) because Adam immediately activates `>90%` exact-zero off-support dense weights on step 1 and the discontinuous half-canvas mask rewards spatially fractured circuits—directly corroborating Lehman & Stanley (2026)'s `UFR+X` free-capacity effect.
4. **CLI & Artifacts:** Run `python scripts/run_kumar_alignment.py` · [Report](KUMAR_ALIGNMENT_REPORT.md) · [Internal Feature Maps & PCA (Seed 42)](outputs/kumar_alignment/internal_feature_maps_seed42.png) · [Column Sweeps (Seed 42)](outputs/kumar_alignment/column_sweeps_seed42.png) · [3-Seed Metrics](outputs/kumar_alignment/kumar_metrics_3seed.png) · [Raw Summary](outputs/kumar_alignment/summary.json)

![Phase 8 Internal Feature Maps & Layer-PCA (Seed 42)](outputs/kumar_alignment/internal_feature_maps_seed42.png)

![Phase 8 Basis-Agnostic Layer-Column Sweeps (Seed 42)](outputs/kumar_alignment/column_sweeps_seed42.png)

![Phase 8 3-Seed Kumar Alignment Metrics](outputs/kumar_alignment/kumar_metrics_3seed.png)

---

## 12. Phase 9: Goal-Free Semantic Emergence vs. Fixed-Goal `"Seek a Skull"`

Do recognizable objects emerge under pure epistemic BALD ($\lambda_{\text{prag}}=0$), and how does adding a **broad, target-free Active Inference pragmatic prior** compare to **fixed-goal objective search** (`"a drawing of a skull"`) on both recognizability and Kumar-exact UFR vs. FER structure? Full analysis in [SEMANTIC_EMERGENCE_REPORT.md](SEMANTIC_EMERGENCE_REPORT.md) and [`outputs/semantic_emergence/summary.json`](outputs/semantic_emergence/summary.json):

- **Pure-Epistemic Archive Audit (`N = 2,736`):** Across all archived pure-epistemic genomes, frozen CLIP assigns a negative mean Objectness Margin (`-0.0297`, only `4.2%` positive). Pure epistemic BALD excels at shift-stable abstract geometry and proto-eyes/spirals, NOT recognizable skulls or butterflies (the #1 `"skull"` match across all 2,736 images is a solid black canvas, correctly rejected by `margin = -0.0051`).
- **3-Regime Controlled Benchmark (100 gens, seed 42, `pop=48`, `M=12`, HSV, `112×112`):**

| Metric (100 Gens, 1,200 Winners) | Regime 1: Pure Epistemic EFE ($\lambda_{\text{prag}}=0$) | Regime 2: Broad Goal-Free Semantic EFE ($\lambda_{\text{prag}}=1.0$) | Regime 3: Fixed-Goal `"Seek a Skull"` ($\lambda_{\text{epi}}=0$) |
| :--- | ---: | ---: | ---: |
| **Mean / Max Objectness Margin** | `-0.0293` / `+0.0197` | **`-0.0149`** / **`+0.0340`** | `-0.0217` / `+0.0279` |
| **Positive Objectness (`margin > 0`, all / final)** | `4.1%` / `0.0%` | **`17.4%` (`4.3×`) / `25.0%`** | `8.5%` / `16.7%` |
| **Distinct Concepts (`m > 0`)** | `8` | **`11`** | `10` *(final: `1`)* |
| **DINOv2 / CLIP Archive eRank ($\uparrow$)** | `86.44` / `42.38` | **`87.25`** / **`47.83`** | `49.54` (`-43%`) / `44.95` |
| **Late Revisit Rate (Gens 20–99, $\downarrow$)** | **`0.000`** | **`0.000`** | **`0.821`** *(stuck)* |
| **Final Pop NEAT Complexity (`N / E / D`)** | `12.9 N / 30.2 E / D=6.1` | **`18.2 N / 40.6 E / D=7.3`** | `9.1 N / 15.6 E / D=3.6` *(frozen)* |
| **Layerized Novel Maps (Top-5, $\downarrow$)** | `17.5%` | **`16.6%`** | `29.0%` |
| **Top-1 Layer-Column Mid-Sweep Jitter ($\downarrow$)** | **`0.0006`** | **`0.0010`** | **`0.0078` (`13.0×` worse)** |

Fixed-Goal `"Seek a Skull"` collapses into a **deceptive maroon U-cavity with a neon HSV rim** (`82.1%` late revisit rate, `13.0×` higher Top-1 sweep jitter, frozen at 9 nodes), whereas **Broad Goal-Free Semantic EFE** quadruples positive objectness yield (`4.3×`), maximizes DINOv2 & CLIP diversity with `0.0%` revisit, and preserves UFR internal compactness (`16.6%` novel hidden maps).

![Phase 9 Three Regimes Gallery](outputs/semantic_emergence/three_regimes_gallery.png)

---

## 13. Phase 10: EoT-Hardened Semantic EFE + Multi-Niche Picbreeder Branching Archive

Closing the un-jittered pragmatic loophole and symmetry prompt-hijacking identified in Phase 9, Phase 10 introduces:
1. **`EoTSemanticEfeObserver` (`src/efe_picbreeder/observer/semantic_efe.py`):** Fuses exact `RffBlrObserver` epistemic BALD $I_t^{\text{DINOv2}}(o_i; \theta)$ with an **Expectation-Over-Transformations (EoT) + Ambiguity-Penalized** CLIP pragmatic prior across **64 concrete object concepts** contrasted against **10 abstract/symmetry controls** (explicitly including `"a symmetric geometric mandala"` and `"a colorful kaleidoscope pattern"`):
   $$u_{\text{EoT}}(o_i) = \frac{1}{V+1}\sum_{v=0}^{V} u_{\text{broad}}\!\left(z_{\text{clip}}(\mathcal{T}_v(o_i))\right) - \gamma_{\text{amb}} \cdot \operatorname{Var}_{v}\!\left[u_{\text{broad}}\!\left(z_{\text{clip}}(\mathcal{T}_v(o_i))\right)\right], \qquad \text{Score}(o_i) = \tilde{I}_t^{\text{DINOv2}}(o_i; \theta) + \lambda_{\text{prag}} \cdot \tilde{u}_{\text{EoT}}(o_i).$$
2. **`MultiNicheBranchingArchive` & `BranchingEvolutionRunner` (`src/efe_picbreeder/engine/branching_archive.py`):** Maintains per-concept elite niches (`eot_margin > 0`, top-3 elites/concept) plus an open-ended epistemic frontier pool, periodically injecting stepping-stone parents from **under-explored niches** into the breeding pool so multiple recognizable lineages co-evolve without one motif crowding out the population.

**120-Generation Live Verification Run** (`seed=42`, `pop=48`, `M=12`, `112×112`, HSV, `cpu_bf16=True`, `jitter_views=1`, `gamma_amb=50.0`, **`153.3 s`** on CPU; config [`configs/semantic_branching_efe.yaml`](configs/semantic_branching_efe.yaml), summary [`outputs/phase10_branching/summary.json`](outputs/phase10_branching/summary.json)):

| Metric | Phase 10 EoT Semantic EFE + Multi-Niche Branching (120 Gens) |
| :--- | ---: |
| **Discovered Positive-Margin Concept Niches** | **`30`** *(79 elites, 69 branch injections — 2.7× Phase 9)* |
| **Winner EoT Margin (Mean / Max / Positive %)** | **`-0.0125`** / **`+0.0333`** *(archive max `+0.0366`)* / **`18.9%`** *(final gen `25.0%`)* |
| **EoT Across-View Variance ($\text{mean } \operatorname{Var}_v[u_{\text{broad}}]$)** | **`2.38 × 10⁻⁷`** *(clean, zero neon-rim aliasing)* |
| **Archive Effective Rank (DINOv2 / CLIP)** | **`98.15`** *(KoLeo `-0.519`)* / **`56.87`** *(KoLeo `-1.503`)* |
| **Late Revisit Rate (lag $\ge 10$)** | **`0.0015`** *(0.15%, near-zero)* |
| **Top Discovered Concepts** | `moon (+0.037)`, `sword (+0.033)`, `frog (+0.032)`, `eye (+0.028)`, `shield (+0.028)`, `human face (+0.025)`, `robot face (+0.025)`, `cactus`, `rabbit`, `bee`, `seashell`, `guitar`, `alien face`, `whale`, `sun`, `bat` |

![Phase 10A 120-Gen 512x512 Multi-Niche Discovered-Concept Showcase](outputs/phase10_branching/branching_showcase_512.png)

### Phase 10B–D Scale-Up: `500g ViT-B/32` → `1,000g ViT-B/16` → `2,000g ViT-B/16`

Scaling Phase 10's CPU BF16 branching evolution from `120` → `500` generations (`ViT-B/32`, 49 patches, $\lambda_{\text{prag}}=1.0$) and then upgrading the CLIP pragmatic backbone to **`openai/clip-vit-base-patch16`** (196 spatial patches, 4× finer grid, $\lambda_{\text{prag}}=1.5$; config [`configs/semantic_branching_vitb16.yaml`](configs/semantic_branching_vitb16.yaml)) across **`1,000`** and **`2,000`** generations (`96,000` total evaluations, `5,931.7 s` / ~98.9 min cumulative on Ryzen 9 9900X CPU BF16) drives sustained open-ended scaling with zero diversity collapse:

| Metric | Phase 10A: 120g `ViT-B/32` ($\lambda=1.0$) | Phase 10B: 500g `ViT-B/32` ($\lambda=1.0$) | Phase 10C: 1,000g `ViT-B/16` ($\lambda=1.5$) | Phase 10D: 2,000g `ViT-B/16` ($\lambda=1.5$) |
| :--- | ---: | ---: | ---: | ---: |
| **Generations / Evaluations** | `120 / 5,760` | `500 / 24,000` | `1,000 / 48,000` | **`2,000 / 96,000`** |
| **Wall Time (CPU BF16, 12T)** | `153.3 s` (2.6 m) | `484.9 s` (8.1 m) | `2,669.1 s` (44.5 m) | **`5,931.7 s` cum.** (+54.4 m) |
| **Distinct Positive Niches (of 64)** | `30` (46.9%) | `53` (82.8%) | `57` (89.1%) | **`61` (95.3%)** |
| **Archived Elites / Branch Injections** | `79 / 69` | `157 / 297` | `171 / 597` | **`183 / 1,197`** |
| **Archive Max / Mean Top-Niche Margin** | `+0.0366 / +0.0146` | `+0.0451 / +0.0224` | **`+0.0662`** `/ +0.0285` | **`+0.0662 / +0.0336`** |
| **Winner Max Margin / Positive %** | `+0.0333 / 18.9%` | `+0.0440 / 23.5%` | `+0.0582 / 29.7%` | **`+0.0594 / 32.0%`** |
| **Final DINOv2 / CLIP Archive eRank** | `98.15 / 56.87` | `113.19 / 63.52` | `114.17 / 58.18` | **`115.83 / 61.29`** |
| **Mean Late Revisit Rate ($\Delta t \ge 10$)** | `0.0015` | `0.0020` | `0.0069` | **`0.0134`** (~1.3%) |
| **Final Mean Topology (`N / E / D`)** | `12.3 / 18.9 / 3.8` | `19.6 / 49.1 / 9.8` | **`34.8 / 103.0 / 14.2`** | `32.0 / 88.9 / 10.9` |
| **Top-12 Blurry Color-Bokeh Exploits** | — | `3 / 12` | **`0 / 12`** | **`0 / 12`** |

**Key Phase 10B–D Findings:**
1. **`ViT-B/16` Eliminated Blurry Color-Bokeh Shortcuts & Scaled to 61/64 Niches (95.3%):** Upgrading to 196-patch `ViT-B/16` reduced Top-12 blurry texture exploits from `3/12` (500g `B/32`) to **`0/12`** at both 1,000g and 2,000g, discovering 61 of 64 concrete concepts (only `beetle`, `house`, `turtle` remaining) while lifting DINOv2 archive eRank to **`115.83`** and rebounding CLIP eRank to **`61.29`**.
2. **Breakout from Monochrome Silhouettes into Rich Multi-Part Forms:** Extending from 1,000 to 2,000 generations broke out of Phase 10C's late-gen B&W silhouette lineage into studio-vignette shaded figures (`bottle`, `shark`) and warm coral/rose multi-part forms (`rabbit`, `mushroom`, `leaf`, `bee`, `fish`), alongside standout elites including the solar-eclipse/waxing-crescent **`moon`** (`+0.0662`, gen 801; caveat: very dim on black), **`heart`** (`+0.0582`, gen 966), reptilian **`eye`** (`+0.0578`, gen 352), multi-part **`dragonfly`** (`+0.0407`, gen 695), **`rabbit`** (`+0.0452`, gen 1796), and **`mushroom`** (`+0.0432`, gen 1896).
3. **Hyper-Compact Kumar-Exact `LayerizedCPPN` UFR Structure on Deep Elites:** Even after 1,551–1,896 generations (`26–34` nodes, `10–13` layers, `117–201` dense hidden neurons), lossless layerization holds (`max_abs_diff <= 2.20e-5` after last-write-wins edge canonicalization) and only **`9.8% ± 2.5%`** of layerized hidden neurons compute novel latent maps (`14.8% ± 5.6%` on overall Top-3 `moon`/`heart`/`eye`, down from `21.4% ± 3.6%` at 500g `B/32`), with smooth column sweeps (`mid_jitter = 0.0082 ± 0.0015`, `active_straightness = 0.213 ± 0.041`) and strong identity retention (`0.751 ± 0.118`, peaking at **`0.8882`** on `rabbit`).

**Reports, Showcases (`512×512`) & Animated Weight-Articulation GIFs (`256×256` 2×2):**
- **Reports & Config:** [Phase 10B 500g `B/32` Report](PHASE10_SCALEUP_REPORT.md) · [Phase 10C 1,000g `B/16` Report](PHASE10_VITB16_1000_REPORT.md) · [Phase 10D 2,000g `B/16` Report](PHASE10_VITB16_2000_REPORT.md) · [`configs/semantic_branching_vitb16.yaml`](configs/semantic_branching_vitb16.yaml)
- **500g `ViT-B/32` Artifacts:** [Top-12 Multi-Part](outputs/phase10_branching_500/top12_multipart_512.png) · [16-Tile Showcase](outputs/phase10_branching_500/branching_showcase_512.png) · [Top-1 `eye` Articulation GIF](outputs/phase10_branching_500/top_elite_articulation.gif) · [Analysis JSON](outputs/phase10_branching_500/analysis_500.json)
- **1,000g `ViT-B/16` Artifacts:** [Top-12 Multi-Part](outputs/phase10_branching_vitb16_1000/top12_multipart_512.png) · [16-Tile Showcase](outputs/phase10_branching_vitb16_1000/branching_showcase_512.png) · [Top-1 `moon` Articulation GIF](outputs/phase10_branching_vitb16_1000/top_elite_articulation.gif) · [Analysis JSON](outputs/phase10_branching_vitb16_1000/analysis_1000.json)
- **2,000g `ViT-B/16` Artifacts:** [Top-12 Multi-Part](outputs/phase10_branching_vitb16_2000/top12_multipart_512.png) · [16-Tile Showcase](outputs/phase10_branching_vitb16_2000/branching_showcase_512.png) · [4-Way Analysis JSON](outputs/phase10_branching_vitb16_2000/analysis_2000.json)
- **Phase 10D Articulation GIFs (4 Elites):** [#1 `moon` (solar-eclipse crescent)](outputs/phase10_branching_vitb16_2000/top1_articulation.gif) · [#2 `heart`](outputs/phase10_branching_vitb16_2000/top2_articulation.gif) · [#3 `eye`](outputs/phase10_branching_vitb16_2000/top3_articulation.gif) · [`dragonfly`](outputs/phase10_branching_vitb16_2000/dragonfly_articulation.gif)

![Phase 10D 2000-Gen ViT-B/16 Top-12 Multi-Part Showcase](outputs/phase10_branching_vitb16_2000/top12_multipart_512.png)

### Phase 10E: 3-Seed Controlled Phase 10 Ablation (No-BALD vs. No-EoT vs. Full EoT-EFE)

To causally isolate **DINOv2 BALD epistemic repulsion** and **Expectation-over-Transformations (EoT) pragmatic hardening** from the 64-concept `MultiNicheBranchingArchive` itself, we ran a matched **3-regime × 3-seed (`[42, 137, 256]`) × 200-generation** controlled ablation (`9` runs, `86,400` total evaluations, CPU BF16, `ViT-B/32`, `112×112`, `pop_size=48`, `M=12`, HSV, `jitter_views=1`) holding the branching archive and CPPN-NEAT configuration strictly identical, evaluated uniformly under the same 2-view EoT evaluator, a 5-view spatial-jitter stress test, archive eRank/KoLeo, late revisit rate, and a Kumar-exact `LayerizedCPPN` UFR audit (`9` diverse elites/regime, `27` total; full report in [PHASE10_ABLATION_REPORT.md](PHASE10_ABLATION_REPORT.md), raw summary in [`outputs/phase10_ablation/summary.json`](outputs/phase10_ablation/summary.json), CLI [`scripts/run_phase10_ablation.py`](scripts/run_phase10_ablation.py)):

| Metric (3-Seed `mean ± std`, 200 Gens) | Control A: No-BALD ($\lambda_{\text{epi}}=0$, EoT) | Control B: No-EoT (BALD, 1-View) | **Full EoT-EFE** ($\lambda_{\text{epi}}=1$, EoT) | Full vs. A (Wins) | Full vs. B (Wins) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Uniform 2-View EoT Positive Niches (of 64)** | `35.3 ± 9.0` | **`37.3 ± 0.5`** | `36.7 ± 5.9` | 2/3 | 1/3 |
| **Uniform 2-View EoT Elite Survival ($\uparrow$)** | **`100.0% ± 0.0%`** | `95.5% ± 1.5%` | **`100.0% ± 0.0%`** | 3 ties | **3/3** |
| **5-View EoT Stress Elite Survival ($\uparrow$)** | `99.1% ± 1.2%` | `94.2% ± 2.4%` | **`99.3% ± 0.5%`** | 1/3 (1 tie) | **3/3** |
| **Archive Mean Top-Niche 2-View EoT Margin ($\uparrow$)** | **`+0.0181 ± 0.0023`** | `+0.0152 ± 0.0012` | `+0.0172 ± 0.0005` | 1/3 | **3/3** |
| **Top-8 Diverse Mean 2-View EoT Margin ($\uparrow$)** | **`+0.0335 ± 0.0035`** | `+0.0302 ± 0.0015` | `+0.0321 ± 0.0010` | 1/3 | **3/3** |
| **5-View Stress Mean Archive EoT Margin ($\uparrow$)** | **`+0.0158 ± 0.0023`** | `+0.0121 ± 0.0007` | `+0.0147 ± 0.0002` | 1/3 | **3/3** |
| **Sub-Pixel Margin Drop (1v→2v / 1v→5v, $\downarrow$)** | **`0.00013` / `0.00045`** | `0.00088` / `0.00132` | `0.00037` / `0.00069` | 0/3 | **3/3** (`2.36×` / `1.90×`) |
| **Final DINOv2 Archive eRank ($\uparrow$)** | `50.53 ± 22.78` | `104.91 ± 0.55` | **`105.19 ± 1.14`** | **3/3** (`2.08×`) | 2/3 |
| **Final CLIP Archive eRank ($\uparrow$)** | `24.35 ± 8.85` | **`61.71 ± 1.36`** | `57.44 ± 2.70` | **3/3** (`2.36×`) | 1/3 |
| **Mean Late Revisit Rate ($\Delta t \ge 10$, $\downarrow$)** | `0.2791 ± 0.2908` | **`0.0003 ± 0.0002`** | **`0.0003 ± 0.0002`** | **3/3** (`~955×`) | 1/3 (1 tie) |
| **UFR Novel Latent Map Fraction (9 Elites, $\uparrow$)** | `27.8% ± 11.6%` | `22.3% ± 8.6%` | **`29.0% ± 8.7%`** | 2/3 | **3/3** |
| **UFR Active Mid-Sweep Jitter (9 Elites, $\downarrow$)** | `0.0083 ± 0.0048` | `0.0043 ± 0.0031` | **`0.0037 ± 0.0016`** | 2/3 (`2.24×`) | 2/3 |
| **Final Mean Topology (`N / E / D`)** | `15.9 / 33.6 / 6.2` | `17.3 / 30.7 / 6.4` | **`12.1 / 23.0 / 4.6`** | — | — |

**Orthogonal Causal Takeaway:** Neither component is redundant—they act along **orthogonal axes**:
1. **BALD drives anti-collapse exploration (`Full` vs. `Control A: No-BALD`):** Without BALD, the 64-concept branching archive alone collapses into homogeneous stylistic clones (`6/8` Top-8 Seed 42 elites share one pale-pink contour lineage; Seed 137 collapses to `69.0%` revisit rate and DINOv2 eRank `20.4`). Adding BALD boosts DINOv2 eRank **2.08×** (`105.19` vs. `50.53`, 3/3 seeds), boosts CLIP eRank **2.36×** (`57.44` vs. `24.35`, 3/3 seeds), cuts late revisit rate **~955×** (`0.0003` vs. `0.2791`, 3/3 seeds), and cuts UFR mid-sweep spatial jitter **2.24×** (`0.0037` vs. `0.0083`), trading a small amount of raw Top-8 EoT margin (`+0.0321` vs. `+0.0335`) spent on exploration rather than pure pragmatic hill-climbing.
2. **EoT drives shift-invariant semantic fidelity & compact UFR representations (`Full` vs. `Control B: No-EoT`):** Single-view CLIP admits `~4.5%` false-positive elites that fail a single 0.5 px shift (`95.5%` 2-view / `94.2%` 5-view survival). EoT hardening achieves **100.0%** 2-view and **99.3%** 5-view survival (3/3 seeds), **+13.6%** higher mean top-niche 2-view EoT margin and **+21.2%** higher 5-view stress margin (3/3 seeds), **2.36×** smaller 2-view sub-pixel margin drop (`0.00037` vs. `0.00088`, 3/3 seeds), **+6.7 pp** higher UFR novel latent map fraction (3/3 seeds), and leaner topologies (`12.1 N / 23.0 E` vs. `17.3 N / 30.7 E`), while tying on raw niche count (`36.7` vs. `37.3`) and DINOv2 eRank (`105.19` vs. `104.91`).

- **Phase 10E Artifacts:** [Ablation Report](PHASE10_ABLATION_REPORT.md) · [3-Seed Curves](outputs/phase10_ablation/phase10_ablation_curves.png) · [Seed 42 Top-8 Elite Comparison](outputs/phase10_ablation/phase10_ablation_showcases_seed42.png) · [Summary JSON](outputs/phase10_ablation/summary.json) · [Runner CLI](scripts/run_phase10_ablation.py)

![Phase 10E 3-Seed Controlled Ablation Curves](outputs/phase10_ablation/phase10_ablation_curves.png)

![Phase 10E Seed 42 Top-8 Elite Showcase Comparison](outputs/phase10_ablation/phase10_ablation_showcases_seed42.png)

---

## 14. Phase 11: Two-Timescale Opportunistic Exaptation Bursts

While slow goal-free Active Inference (Phase 10D) discovers **61 compact concept niches**, global 64-way novelty pressure leaves many elites as rough silhouettes. **Phase 11** introduces a fast refinement timescale (`src/efe_picbreeder/engine/exaptation.py`, [`scripts/run_exaptation_bursts.py`](scripts/run_exaptation_bursts.py)): forking isolated 120-generation clades (`pop=32`, `M=8`, strict top-2 elitism, $\lambda_{\text{prag}}=3.0$, $\lambda_{\text{epi}}=0.4$) from Phase 10D stepping stones using a `DetailAwareEoTCritic` (anti-silhouette prompts + clade-local DINOv2 BALD). Full analysis in [PHASE11_EXAPTATION_REPORT.md](PHASE11_EXAPTATION_REPORT.md) and [`outputs/phase11_exaptation/summary.json`](outputs/phase11_exaptation/summary.json):

| Cohort (120 Gens, `ViT-B/16` Detail Critic) | Positive Rate | Mean $u_{\text{detail,EoT}}$ | Mean Topology (`N / E / D`) | Mean Novel Maps | Mean Output $L_{\text{sym}}$ ($\downarrow$) | Mean Mid-Sweep Jitter ($\downarrow$) |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: |
| **Before Exaptation (6 stepping stones)** | `5 / 6` | `+0.0171` | `26.0 / 68.7 / 10.3` | `12.0` | `1.334` | `0.0086` |
| **After Exaptation (5 in-basin / 6 total)** | **`5 / 5`** *(in-basin)* | **`+0.0429`** *(`+0.0334` all 6)* | **`26.2 / 71.2 / 10.2`** | **`14.7`** *(+22%)* | **`0.785`** *(**−41%**)* | **`0.0077`** |
| **Gen-0 From-Scratch Controls (`skull`, `butterfly`)** | **`0 / 2`** | `-0.0107` | `10.5 / 15.5 / 4.0` | `2.0` | `1.558` | `0.0011` |

**Key Findings:**
1. **5/5 In-Basin Positive vs. 0/2 From-Scratch Controls:** Every same-concept refinement finished strongly positive (`eye +0.0574`, `apple +0.0455`, `butterfly +0.0378`, `dragonfly +0.0372`, `mushroom +0.0366`), yielding three genuinely human-recognizable objects (`eye`, `apple`, `mushroom`), while **0/2** Gen-0 from-scratch controls crossed zero (flat gradient and bullseye rings). Forced distant cross-concept exaptation (`human face → skull`, $u_0 = -0.0499 \to -0.0145$) failed into negative-avoidance bands, confirming exaptation works opportunistically when already near the target basin.
2. **UFR Preservation Without Bloat:** 120 refinement generations added zero structural bloat (`N: 26.0 → 26.2`, lossless `LayerizedCPPN` diff $\le 8.9\times 10^{-6}$), boosted novel latent maps **+22%**, cut output symmetry energy $L_{\text{sym}}$ by **−41%** (`1.334 → 0.785`), and reduced mid-sweep jitter (`0.0086 → 0.0077`).
3. **Visual Artifacts & Articulation GIFs:** [Phase 11 Report](PHASE11_EXAPTATION_REPORT.md) · [Before/After 512×512 Poster](outputs/phase11_exaptation/exaptation_before_after_512.png) · [Refined `eye` Articulation GIF](outputs/phase11_exaptation/refined_1_articulation.gif) · [Refined `apple` Articulation GIF](outputs/phase11_exaptation/refined_2_articulation.gif) · [Summary JSON](outputs/phase11_exaptation/summary.json)

![Phase 11 Exaptation Before/After 512x512 Poster](outputs/phase11_exaptation/exaptation_before_after_512.png)

---

## 15. Phase 12A–C: Recognizable Object UFR Showdown, Picbreeder Basis & Closed-Loop Cascading Exaptation

### 15.1 Phase 12A: Kumar-Exact UFR vs. FER Showdown on Recognizable Objects (`eye`, `apple`, `mushroom`)
Running the exact Kumar et al. (2025, App. B/C/E/F) & Lehman & Stanley (2026) protocol on our three autonomously evolved recognizable Phase 11 objects ([PHASE12A_OBJECT_UFR_REPORT.md](PHASE12A_OBJECT_UFR_REPORT.md), [`scripts/run_object_ufr_showdown.py`](scripts/run_object_ufr_showdown.py), [`outputs/phase12_object_ufr/summary.json`](outputs/phase12_object_ufr/summary.json)):

| Diagnostic Metric (3-Object `mean ± std`) | Layerized EFE (Oracle) | Dense SGD Twin (App. C) | ReLU-Only MLP (App. E) | Sparse-DAG EFE (`UFR+X`) |
| :--- | :---: | :---: | :---: | :---: |
| **Target PSNR @ 112×112 (dB $\uparrow$)** | **Exact ($\infty$, diff $\le 7.5\text{e-}6$)** | `38.75 ± 5.30` *(**42.50** on `apple`/`mushroom`)* | `39.50 ± 3.79` *(41.85–42.50 on 2/3)* | Exact ($\infty$) |
| **Novel Latent Maps (`\|ρ\| ≤ 0.98`, $\downarrow$)** | **`14.0 ± 5.0` (`13.0%`)** | `107.3 ± 38.2` (**`93.1%`**, **7.7×**) | `73.7 ± 26.6` (`65.3%`, **5.3×**) | — |
| **PCA-Basis Hidden Symmetry $L_{\text{sym}}$ ($\downarrow$)** | **`1.033 ± 0.338`** | `1.554 ± 0.109` *(+50% worse)* | `1.541 ± 0.009` | — |
| **Col-Sweep Mean $E_{\text{sym}}$ / Jitter ($\downarrow$)** | **`0.706`** / **`0.0053`** | `0.803` / `0.0054` | `0.688`\* / `0.0084` | — |
| **Masked Forgetting Held-Out MSE / Drift ($\downarrow$)** | `0.04792` / `0.3880` | `0.01058` / `0.2024` | `0.01142` / `0.2172` | **`0.00603` / `0.1897`** |
| **`apple` Masked Forgetting Held-Out MSE / Drift ($\downarrow$)** | `0.10729` / `0.6893` | `0.01425` / `0.3497` | `0.01265` / `0.3821` | **`0.00007` / `0.0016` (`218×` lower)** |

*\*29.2% of sampled ReLU columns are dead neurons (`11.3/16` active vs. `16/16` for EFE & SGD).*

- **7.7× Fewer Novel Maps at 42.5 dB:** Even at pixel-identical `42.50 dB` reconstruction on `apple` and `mushroom` (`31.26 dB` barrier on 620-param `eye`), Dense SGD fills **`93.1%`** of hidden slots with fractured blotches vs. **`13.0%`** for Layerized EFE (**7.7×** fewer; **11.3×** on `mushroom`), and layer-wise PCA remains `1.80×–2.33×` cleaner in EFE on `apple`/`mushroom`.
- **218× Lower `apple` Forgetting Drift in Sparse-DAG EFE (`UFR+X`):** Preserving the sparse evolved DAG eliminates dense off-support Adam wake-up, delivering the lowest 3-object forgetting MSE (`0.00603`, `27.53 dB`) and DINOv2 drift (`0.1897`), peaking at **`218×` lower forgetting drift** on `apple` (`0.0016` vs. `0.3497` for `42.50 dB` Dense SGD).
- **Artifacts:** [Phase 12A Report](PHASE12A_OBJECT_UFR_REPORT.md) · [Internal Feature Maps & PCA Showdown](outputs/phase12_object_ufr/object_internal_maps_showdown.png) · [Paired 256×256 Weight-Sweep Showdown](outputs/phase12_object_ufr/object_weight_sweeps_showdown.png)

![Phase 12A Object Internal Feature Maps Showdown](outputs/phase12_object_ufr/object_internal_maps_showdown.png)

![Phase 12A Object Weight Sweeps Showdown](outputs/phase12_object_ufr/object_weight_sweeps_showdown.png)

### 15.2 Phase 12B: Picbreeder-Exact `[-1, 1]` Basis (`picbreeder_hsv`, $d = 1.4r$, No `abs`)
Testing Kumar et al. (2025, App. A.1–A.2)'s zero-centered `[-1, 1]` basis against Default `[0, 1]` HSV at strictly matched Gen 300 (`ViT-B/16`, `seed=42`, `pop=48`, plus two 80-gen bursts; [PHASE12B_PICBREEDER_BASIS_REPORT.md](PHASE12B_PICBREEDER_BASIS_REPORT.md), [`scripts/run_picbreeder_basis_branching.py`](scripts/run_picbreeder_basis_branching.py), [`outputs/phase12_picbreeder_basis/summary.json`](outputs/phase12_picbreeder_basis/summary.json)):

- **0.0% Corona Hue-Wrap Confirmed & +22.9% Niche Discovery:** Picbreeder-Exact discovered **`43` vs. `35` niches** (`11/12` vs. `8/12` primary iconic targets, `2.78×` positive winner rate `41.4%` vs. `14.9%`) and achieved **`0.0%` rainbow corona hue-wrap** across all 129 archive elites and all 72 top-4 weight-sweep frames (`mean_temporal_h_shift = 0.000`, with clean single-hue red fill gating on `apple` sweep `W1`).
- **Honest Bilateral-Symmetry Refutation (`1.441` vs. `1.217`):** Contrary to naive expectation, Picbreeder-Exact produced *worse* archive top-1 bilateral symmetry energy (**`1.441` vs. `1.217`**; DINOv2 eRank `85.70` vs. `102.62`) because `clip(s, 0, 1)` + `clip(|v|, 0, 1)` drove **`92.5%` of the archive into B&W ink-art on white paper** (`achromatic_frac = 92.5%` vs. `7.1%`) while excluding `abs(x)` made off-center ink strokes score high flip error.
- **Artifacts:** [Phase 12B Report](PHASE12B_PICBREEDER_BASIS_REPORT.md) · [Top-12 512×512 Showcase](outputs/phase12_picbreeder_basis/picbreeder_basis_showcase_512.png) · [80-Gen Exapted + Weight-Sweep Poster](outputs/phase12_picbreeder_basis/picbreeder_basis_exapted_512.png)

![Phase 12B Picbreeder Basis Showcase](outputs/phase12_picbreeder_basis/picbreeder_basis_showcase_512.png)

![Phase 12B Picbreeder Basis Exapted Poster](outputs/phase12_picbreeder_basis/picbreeder_basis_exapted_512.png)

### 15.3 Phase 12C: Closed-Loop Cascading Exaptation (`17,760` Matched Evals)
Closing the Two-Timescale Active Inference loop automatically (`src/efe_picbreeder/engine/cascading_exaptation.py`, CLI [`scripts/run_cascading_exaptation.py`](scripts/run_cascading_exaptation.py)), comparing **250 outer gens + 6 automatic 40-gen bursts** (`cascading_efe`) against a **370-gen flat branching control** (`flat_branching`) at an exact matched budget of **`17,760` CPPN evaluations** ([PHASE12C_CASCADING_REPORT.md](PHASE12C_CASCADING_REPORT.md), [`outputs/phase12_cascading/summary.json`](outputs/phase12_cascading/summary.json)):

| Metric (Exact Matched `17,760` Evals, `ViT-B/32`, Seed 42) | `flat_branching` (370g, 0 Bursts) | **`cascading_efe`** (250g + 6 Bursts) | Delta |
| :--- | ---: | ---: | ---: |
| **Archive Max `u_detail_eot` ($\uparrow$)** | `+0.0525` | **`+0.0709`** | **`+35.0%`** |
| **Top-8 Mean `u_detail_eot` ($\uparrow$)** | `+0.0353` | **`+0.0406`** | **`+14.8%`** |
| **Human-Recognizable Top-8 Forms ($\uparrow$)** | `3 / 8` | **`6 / 8`** | **`2.0×`** |
| **Top-3 UFR Col-Sweep Straightness ($\uparrow$)** | `0.145 ± 0.021` | **`0.199 ± 0.078`** | **`+37.0%`** |
| **Top-3 UFR Min ID Retention / Mid-Jitter** | `0.653` / `0.0043` | **`0.717`** / **`0.0041`** | **`+9.8%`** / tighter |
| **Cross-Concept Cascade Niches (Final `#1` / Multi-Hop Chains)** | `0` / `0` | **`40 / 45`** / **`6` chains** | **`+40`** / **`+6`** |
| **Raw Positive Niches / Matched DINOv2 eRank** | **`50`** / **`110.26`** | `45` / `107.80` | `-5` / `-2.45` *(honest breadth trade-off)* |

- **Cascading Exaptation in Action:** **`40/45`** final `#1` archive elites descended from an earlier burst-refined elite of a *different* concept, including genuine late-stage multi-hop chains (`sword → pumpkin → frog → bat`, `sword → pumpkin → human face → bell`), doubling Top-8 human recognizability (**`6/8` vs. `3/8`**: `frog`, `lighthouse`, `human face`, `bell`, `eye`, `bat`) and boosting UFR straightness **+37%** with zero topology bloat (`14.0N/22.0E/D4.7` vs. `12.7N/21.7E/D4.7`).
- **Artifacts:** [Phase 12C Report](PHASE12C_CASCADING_REPORT.md) · [Cascading vs. Flat 512×512 Comparison](outputs/phase12_cascading/cascading_vs_flat_512.png) · [Cascading Lineage Graph](outputs/phase12_cascading/cascading_lineage_graph.png)

![Phase 12C Cascading vs Flat Comparison](outputs/phase12_cascading/cascading_vs_flat_512.png)

![Phase 12C Cascading Lineage Graph](outputs/phase12_cascading/cascading_lineage_graph.png)

---

## 16. Scale-Up: Google Colab Cloud GPU & Zen 5 CPU Overnight Runner

### Google Colab Cloud GPU (T4 / L4 / A100)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cdenn016/PicBreeder_EFE/blob/main/notebooks/EFE_Picbreeder_Colab_GPU.ipynb)

Launch [`notebooks/EFE_Picbreeder_Colab_GPU.ipynb`](notebooks/EFE_Picbreeder_Colab_GPU.ipynb) directly in Google Colab to run the full deep-horizon GPU suite with optional Google Drive persistence (`USE_GOOGLE_DRIVE = True`, `--resume` safe across disconnects):
- **Phase 3 GPU Sanity Checks** (~5 s on GPU)
- **5-Seed × 1,000-Gen `224×224` Controlled Ablations** (`SEEDS = [42, 137, 256, 512, 1024]`, `POP_SIZE = 64`, `M = 16`)
- **Deep 1,000-Gen HSV Hero Run & `512×512` Gallery** (stepping-stone poster, branching phylogeny tree, timelapse GIF)
- **Deep UFR vs. FER Weight-Space & Catastrophic Forgetting Suite** + one-click `.zip` artifact download
- **Phase 10 EoT-Hardened Semantic EFE + Multi-Niche Branching** (`500–2,000` gens @ `224×224`, `pop=64`, `512×512` Discovered-Concept Showcase, `--resume` safe)

### Local Zen 5 CPU BF16 Optimization & Overnight Scale-Up
On AVX-512 BF16-capable CPUs (measured on **AMD Ryzen 9 9900X**, 12 physical cores, `facebook/dinov2-small`), `cpu_bf16: true` (enabled by default) combined with single-shift spatial jitter (`jitter_views: 1`) delivers up to **2.20×** encoder speedup with $>0.9995$ cosine fidelity to FP32:

| Workload (`facebook/dinov2-small`) | FP32 | CPU BF16 | Speedup | Cosine vs. FP32 |
| :--- | ---: | ---: | ---: | ---: |
| DINOv2 `112×112`, `B=48` (12 threads) | 164.0 ms | **88.8 ms** | **1.85×** | mean 0.9998 / min 0.9995 |
| DINOv2 `112×112`, `B=96` (jitter base+1, 12t) | 359.1 ms | **163.2 ms** | **2.20×** | $> 0.9995$ |
| DINOv2 `224×224`, `B=48` (12t / 24t) | 718.3 / 617.1 ms | **501.9 / 398.5 ms** | **1.43×–1.55×** | $> 0.9995$ |
| End-to-end 5-gen `full_rff_blr_hsv` (`112×112`, `B=48`, `M=12`, `V=1`) | 0.828 s/gen | **0.641 s/gen** | **1.29×** | — |

Run the resumable overnight CPU suite (**5 regimes × 5 seeds × 500 generations** + Phase 7A UFR probes, ~5.3 min per 500-gen run, config `configs/cpu_overnight_rff_hsv.yaml`):
```bash
python scripts/run_overnight_cpu.py --seeds 42 137 256 512 1024 --generations 500 --render-size 112 --pop-size 48 --num-parents 12 --jitter-views 1 --threads 12 --resume
```

### Performance Optimizations
Core rendering, weight/layer-column UFR diagnostics, long-horizon archive telemetry, and the interactive explorer include drop-in CPU/GPU optimizations verified for numerical parity in [`tests/test_wave3_perf.py`](tests/test_wave3_perf.py):

| Component / Optimization | Before | After | Speedup / Impact |
| :--- | ---: | ---: | :--- |
| **`CPPNRenderer.render_batch`** (`B=48, 112×112`, deep `28.1N/17D` pop) | `2,119.5 ms` | **`122.2 ms`** | **`17.3×`** (depth-ordered layout, 0 GPU→CPU syncs, diff $\le 1.01\times 10^{-6}$) |
| **`sweep_single_weight` via `render_weight_batch`** (`S=21, 112×112`) | `428.1 ms` | **`31.0 ms`** | **`13.8×`** (zero-clone batched weights, single topo sort; `sweep_weight_direction` `2.37×`) |
| **Prefix-cached `sweep_layer_column`** (`L=12, mid=6, S=17, 112×112`) | `185.9 / 83.7 ms` | **`32.4 / 23.3 ms`** | **`5.74×`** (`LayerizedCPPN`) / **`3.59×`** (`ReLUCPPN`), batched suffix `bmm` |
| **`IncrementalArchiveStats` Telemetry** (Gen-2000, `N=24,000`, DINOv2+CLIP) | `227.0 ms` | **`44.4 ms`** | **`5.1×`** (doubling buffer, `float64` Chan covariance, zero-copy revisit) |
| **Web Explorer Per-Gen PNG Cache** (`12 × 112px` hybrid grid) | `42.2 ms` | **`0.47 / 0.58 ms`** | **`90.1×`** (`/star`) / **`73.0×`** (`/lambda`), 0 PIL PNG re-encodes |
| **Shared `CLIPTextModelWithProjection` Cache** (`CLIPTextEncoderCache`) | `151.3M` params / load | **`63.4M` params** | **58% fewer params**, 0 redundant vision-tower loads (`max_abs_diff = 0.0`) |
| **Lazy `transformers` Import & Colab T4 CUDA FP16 Fallback** (`encoder/*.py`) | Eager load / BF16-only | **Deferred / Auto AMP** | Zero HF import overhead on pure CPPN workflows; automatic **CUDA FP16** fallback on T4/V100/P100 |

Additional zero-overhead fast paths include `@lru_cache` sub-pixel shift grids, DINOv2-only cached preseeds across cascading bursts, zero-clone rejection checks in `MultiNicheBranchingArchive.insert`, single-view CLIP scoring when `use_eot=False`, winner-only DINOv2 encoding when `lambda_epi=0.0`, and on-device parameter snapshots during dense twin training.

---

## 17. LaTeX Preprint

The complete publication-ready LaTeX manuscript and compiled PDF synthesizing Phases 1–12C (derivations, ablations, weight-space UFR vs. FER, 3-seed forgetting probes, Hybrid EFE, Phase 8 Kumar exact protocol alignment, Phase 9 goal-free semantic emergence, Phase 10B–E 2,000-gen `ViT-B/16` scaling & 3-seed ablation, Phase 11 two-timescale exaptation bursts, and Phase 12A–C recognizable object UFR showdown, Picbreeder-exact basis, and closed-loop cascading exaptation) are maintained separately as a companion preprint and are available on request (with all reproducible code, configs, metrics, and figures included directly in this repository).

---

## 18. Repository Structure & Documentation

```text
EFE_Picbreeder/
├── README.md                         # Project overview, math, quickstart, and benchmark results
├── RESEARCH_NOTES.md                 # Literature audit, observer proofs, hardware profiling
├── ARCHITECTURE.md                   # System design, module interfaces, verification protocol
├── ABLATION_REPORT.md                # Phase 4 controlled 5-regime ablation report
├── PHASE5_REPORT.md                  # Phase 5 multi-backbone fusion & jitter sweep report
├── WEIGHT_SPACE_REPORT.md            # Phase 6 weight-space disentanglement (UFR vs. FER) report
├── UFR_FORGETTING_REPORT.md          # Phase 7A 3-seed basis-agnostic UFR & forgetting report
├── KUMAR_ALIGNMENT_REPORT.md         # Phase 8 Kumar et al. (2025) exact protocol alignment report
├── SEMANTIC_EMERGENCE_REPORT.md      # Phase 9 goal-free semantic emergence vs. fixed-goal report
├── PHASE10_SCALEUP_REPORT.md         # Phase 10B 500-gen ViT-B/32 branching scale-up & UFR audit report
├── PHASE10_VITB16_1000_REPORT.md     # Phase 10C 1,000-gen ViT-B/16 branching scale-up & UFR audit report
├── PHASE10_VITB16_2000_REPORT.md     # Phase 10D 2,000-gen ViT-B/16 4-way scaling & UFR audit report
├── PHASE10_ABLATION_REPORT.md        # Phase 10E 3-seed controlled ablation (No-BALD vs. No-EoT vs. Full EoT-EFE)
├── PHASE11_EXAPTATION_REPORT.md      # Phase 11 two-timescale opportunistic exaptation bursts report
├── PHASE12A_OBJECT_UFR_REPORT.md     # Phase 12A recognizable object UFR vs. FER showdown report
├── PHASE12B_PICBREEDER_BASIS_REPORT.md # Phase 12B Picbreeder-exact [-1, 1] basis evaluation report
├── PHASE12C_CASCADING_REPORT.md      # Phase 12C closed-loop cascading exaptation report
├── pyproject.toml                    # Package metadata & dependencies
├── LICENSE                           # MIT License
├── CITATION.cff                      # Machine-readable citation metadata
├── configs/                          # YAML experiment configs (RFF-BLR, Picbreeder-exact, Semantic Branching, RND, baselines)
├── notebooks/                        # Google Colab Cloud GPU notebook (EFE_Picbreeder_Colab_GPU.ipynb)
├── src/efe_picbreeder/               # Core package (cppn, encoder, observer, engine, diagnostics, app)
├── scripts/                          # CLI runners (evolution, sanity checks, ablations, phases 5-12C, overnight CPU, explorer)
└── tests/                            # Pytest suite (136 tests)
```

---

## 19. Citation

If you use this software or experimental suite in your research, please cite it using [`CITATION.cff`](CITATION.cff):

```bibtex
@software{efe_picbreeder_2026,
  author  = {cdenn016},
  title   = {EFE-Picbreeder: Expected Free Energy (BALD)-Driven Automated Picbreeder},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/cdenn016/PicBreeder_EFE},
  license = {MIT}
}
```

---

## 20. License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for details.
