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
pytest  # 140/140 unit & integration tests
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
# Phase 9: 5-Seed Goal-Free Semantic Emergence vs. Fixed-Goal ("Seek a Skull") benchmark (5 seeds × 100 gens, 72,000 evals)
python scripts/run_semantic_emergence.py --seeds 42 137 256 512 1024 --pop-size 48 --num-parents 12 --generations 100 --render-size 112 --jitter-views 1 --num-threads 3 --output-dir outputs/semantic_emergence_5seed

# Phase 10A/B: EoT-Hardened Semantic EFE (ViT-B/32, 64 concrete concepts vs. 10 abstract/symmetry controls) + Multi-Niche Branching Archive
python scripts/run_branching_efe.py --generations 120 --render-size 112 --pop-size 48 --num-parents 12 --seed 42 --output-dir outputs/phase10_branching
python scripts/run_branching_efe.py --generations 500 --render-size 112 --pop-size 48 --num-parents 12 --seed 42 --output-dir outputs/phase10_branching_500

# Phase 10C/D: ViT-B/16 (196 patches, lambda_prag=1.5) 1,000–2,000-gen CPU BF16 Scale-Up
python scripts/run_branching_efe.py --config configs/semantic_branching_vitb16.yaml --generations 1000 --output-dir outputs/phase10_branching_vitb16_1000
python scripts/run_branching_efe.py --config configs/semantic_branching_vitb16.yaml --generations 2000 --output-dir outputs/phase10_branching_vitb16_2000 --resume

# Phase 10E: 5-Seed Controlled Phase 10 Ablation (No-BALD vs. No-EoT vs. Full EoT-EFE, 5 seeds × 200 gens, 144,000 evals)
python scripts/run_phase10_ablation.py --seeds 42 137 256 512 1024 --generations 200 --num-threads 3 --output-dir outputs/phase10_ablation_5seed --resume
```

### Phases 11 & 12A–C: Exaptation Bursts, Object UFR Showdown, Picbreeder Basis & Cascading Exaptation
```bash
# Phase 11: Two-Timescale Opportunistic Exaptation Bursts (120-gen detail-aware bursts vs. Gen-0 controls)
python scripts/run_exaptation_bursts.py

# Phase 12A: Kumar-Exact UFR vs. FER Showdown on Autonomously Evolved Recognizable Objects (eye, apple, mushroom)
python scripts/run_object_ufr_showdown.py

# Phase 12B: Picbreeder-Exact [-1, 1] Basis (picbreeder_hsv, r=1.4, no abs) + 300-Gen Branching + 80-Gen Bursts
python scripts/run_picbreeder_basis_branching.py

# Phase 12C: 5-Seed Closed-Loop Cascading Exaptation vs. Matched-Budget (17,568 ± 429 evals/arm/seed, 175,680 total) Flat Branching Control
python scripts/run_cascading_exaptation.py --seeds 42 137 256 512 1024 --num-threads 3 --archive-rank-by u_detail_eot --archive-dedup-cos 0.995 --output-dir outputs/phase12_cascading_5seed
```

### Phase 4: Controlled Multi-Seed Ablation Suite
```bash
python scripts/run_ablations.py --seeds 42 137 256 512 1024 --pop-size 48 --num-parents 12 --generations 200 --num-threads 3 --output-dir outputs/ablations_5seed --resume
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

## 5. Phase 4 Controlled Ablation Results (5 Seeds × 200 Generations)

Evaluated across **5 regimes × 5 seeds × 200 generations** (`seeds = [42, 137, 256, 512, 1024]`, **240,000** total CPPN evaluations across 25 runs; strictly matched budget: `pop_size = 48`, `M = 12`, `generations = 200`, `112×112`, `cpu_bf16 = True`, evaluated uniformly post-hoc in both frozen DINOv2 and frozen CLIP spaces; all 5-seed benchmark tables in this README report `mean ± sample SD [ddof=1, n=5]` computed directly from raw per-seed arrays; full analysis in [ABLATION_REPORT.md](ABLATION_REPORT.md), raw metrics in [`outputs/ablations_5seed/summary.json`](outputs/ablations_5seed/summary.json) and [`summary.csv`](outputs/ablations_5seed/summary.csv)):

| Regime (5 Seeds × 200 Gens, `ddof=1`) | Final DINOv2 eRank ↑ | Final CLIP eRank ↑ | Uniform Arch. DINOv2 eRank ↑ | Uniform Arch. DINOv2 KoLeo ↑ | Final Hidden (Total) Nodes ↑ | Final Conns ↑ | Final 2-View Jitter Var ↓ | Mean Revisit ($\Delta t \ge 10$) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_a_pixel_surprisal` | 19.78 ± 0.86 | 17.33 ± 1.63 | 36.07 ± 2.54\* | −3.065 ± 0.083\* | 5.54 ± 2.17 (12.54) | 24.17 ± 5.55 | 0.00114 ± 0.00077† | 0.7641 ± 0.1123\* |
| `baseline_b_asal_knn` | **26.71 ± 1.21** | **19.05 ± 2.90** | **98.86 ± 3.36** | −2.573 ± 0.086 | 14.25 ± 4.77 (21.25) | 61.36 ± 11.10 | 0.00825 ± 0.00287 | 0.0003 ± 0.0004 |
| `baseline_c_no_replay` | 21.25 ± 2.50 | 16.35 ± 1.21 | 70.91 ± 2.02 | −1.339 ± 0.122 | 16.55 ± 4.13 (23.55) | 56.79 ± 6.89 | 0.00224 ± 0.00049 | 0.0182 ± 0.0033 |
| `full_ensemble_replay` | 24.57 ± 0.83 | 17.31 ± 2.80 | 81.27 ± 1.48 | −1.777 ± 0.082 | 16.46 ± 4.56 (23.46) | 59.00 ± 13.12 | **0.00214 ± 0.00061** | 0.0075 ± 0.0036 |
| **`full_rff_blr`** | 25.38 ± 1.03 | 18.41 ± 0.89 | 88.11 ± 2.37 | **−0.594 ± 0.044** | **18.18 ± 2.70 (25.18)** | **69.85 ± 6.42** | 0.00369 ± 0.00150 | **0.0002 ± 0.0002** |

*\*Uniform DINOv2 archive scores for `baseline_a_pixel_surprisal` (native pixel-space archive: `29.94 ± 19.47` eRank, `−3.501 ± 0.172` KoLeo); native pixel revisit is `0.7641` (`0.3466 ± 0.0999` uniformly in DINOv2). †Baseline A's low jitter reflects stagnation on smooth gradient arches (`revisit = 0.764`), whereas among non-stagnating DINOv2 regimes all three spatial-jitter observers cut aliasing jitter `2.24×–3.85×` below `baseline_b_asal_knn`.*

**Key Findings:**
1. **Exact Multi-Scale RFF-BLR (`full_rff_blr`)** dominates archive KoLeo uniformity on **5/5 seeds against every baseline** (`−0.594` vs. `−1.339` to `−3.065`, $p = 0.0625$, `2.11×–11.83×` larger nearest-neighbor spacing), achieves near-zero revisit rate (**`0.0002`**, only `2 / 11,400` post-lag picks; **`103.5×` lower** than `baseline_c` and **`43.0×` lower** than `full_ensemble_replay`, 5/5 seeds), drives the highest sustained CPPN complexification (**`18.18`** hidden / **`25.18`** total nodes, **`69.85`** connections, **`7.6 ± 3.4`** active species), and runs **`38.0%` faster** than neural RND (`124.7 ± 1.4 s` vs. `201.0 ± 6.5 s`, 5/5).
2. **Causal Proof of the ASAL $k$-NN Aliasing Trade-Off:** `baseline_b_asal_knn` ($\alpha_{\text{jit}} = 0$) achieves slightly higher DINOv2 eRank (`+4.96%` final pop, `+10.87%` archive; independent CLIP eRank is statistically indistinguishable at `19.05 ± 2.90` vs. `18.41 ± 0.89`, $p = 0.6875$, with `3.24×` tighter SD for `full_rff_blr`) specifically by exploiting high-frequency pixel-aliasing static (`2.24×` higher jitter variance: `0.00825` vs. `0.00369`, `full_rff_blr` cuts jitter `−55.3%`, 4/5, CI excludes 0) while suffering `7.24×` worse archive crowding (`KoLeo = −2.573`).
3. **Stratified Replay Effect (`full_ensemble_replay` vs. `baseline_c_no_replay`):** Across 5 seeds × 200 gens, 50/50 replay reliably cuts revisit rate **`2.41×`** (`0.0182 → 0.0075`, 5/5) and boosts final/archive DINOv2 eRank (`+15.6%` / `+14.6%`, 5/5), while hidden-node counts converge by Gen 200 (`16.46` vs. `16.55`).

![Phase 4 5-Seed Ablation Curves](outputs/ablations_5seed/figures/ablation_curves.png)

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

## 12. Phase 9: 5-Seed Goal-Free Semantic Emergence vs. Fixed-Goal `"Seek a Skull"`

Do recognizable objects emerge under pure epistemic BALD ($\lambda_{\text{prag}}=0$), and how does adding a **broad, target-free Active Inference pragmatic prior** compare to **fixed-goal objective search** (`"a drawing of a skull"`) on both recognizability and Kumar-exact UFR vs. FER structure? Full analysis in [SEMANTIC_EMERGENCE_REPORT.md](SEMANTIC_EMERGENCE_REPORT.md), raw 5-seed metrics in [`outputs/semantic_emergence_5seed/summary.json`](outputs/semantic_emergence_5seed/summary.json) and [`summary.csv`](outputs/semantic_emergence_5seed/summary.csv):

- **Stage 1 Pure-Epistemic Archive Audit (`N = 2,736`, [`outputs/semantic_emergence/summary.json`](outputs/semantic_emergence/summary.json)):** Across all pre-existing pure-epistemic archives, frozen CLIP assigns a negative mean Objectness Margin (`−0.0297`, only `4.2%` positive). Pure epistemic BALD excels at shift-stable abstract geometry and radial proto-eyes/spirals, NOT recognizable skulls or butterflies (the #1 `"skull"` match across all 2,736 images is a solid black canvas, correctly rejected by `margin = −0.0051`).
- **Stage 2 5-Seed Controlled 3-Regime Benchmark (`seeds = [42, 137, 256, 512, 1024]`, 3 regimes × 5 seeds × 100 gens = 15 runs, `72,000` evaluations, `pop=48`, `M=12`, HSV, `112×112`, `cpu_bf16=True`; `mean ± sample SD [ddof=1, n=5]`, `N = 25` diverse final-gen `LayerizedCPPN` elites audited per regime):**

| Metric (5 Seeds × 100 Gens, `ddof=1`) | `R1`: Pure Epistemic EFE ($\lambda_{\text{prag}}=0$) | `R2`: Broad Goal-Free Semantic EFE ($\lambda_{\text{prag}}=1.0$) | `R3`: Fixed-Goal `"Seek a Skull"` ($\lambda_{\text{epi}}=0$) |
| :--- | ---: | ---: | ---: |
| **Mean / Max Objectness Margin ($\uparrow$)** | `−0.0305 ± 0.0020` / `+0.0237 ± 0.0040` | **`−0.0164 ± 0.0033`** / **`+0.0334 ± 0.0078`** | `−0.0235 ± 0.0067` / `+0.0189 ± 0.0054` |
| **Positive Objectness (`margin > 0`, $\uparrow$)** | `2.65% ± 0.88%` | **`13.22% ± 4.95%`** (`4.99×` R1, 5/5) | `6.08% ± 6.07%` |
| **Distinct Positive Concepts / Seed (5-Seed Union)** | `6.0 ± 1.2` (`12`) | **`10.6 ± 3.4` (`16`)** | `5.2 ± 2.6` (`8`) |
| **Max `"Skull"` CLIP Cosine** | `0.2418 ± 0.0098` | `0.2508 ± 0.0056` | **`0.2721 ± 0.0239`** *(0/5 recognizable skulls)* |
| **DINOv2 / CLIP Archive eRank ($\uparrow$)** | `89.06 ± 3.77` / `44.69 ± 5.73` | **`92.58 ± 2.06`** / **`48.61 ± 3.58`** | `42.31 ± 21.20` (`−54.3%`) / `35.55 ± 17.64` |
| **Late Revisit Rate (Gens 20–99, $\downarrow$)** | **`0.0000 ± 0.0000`** | **`0.0002 ± 0.0005`** | `0.7658 ± 0.1634` *(stuck on 5/5 seeds)* |
| **Final Pop NEAT Complexity (`N / E / D`)** | `18.0 ± 1.5 / 36.0 ± 5.8 / D=6.4` | **`20.4 ± 1.4 / 44.7 ± 4.1 / D=8.0`** | `14.3 ± 4.5 / 28.4 ± 15.5 / D=5.8` |
| **Top-1 5-View Raw Jitter (DINOv2 / CLIP, $\downarrow$)** | `0.00403 ± 0.00251` / `0.00034 ± 0.00020` | **`0.00319 ± 0.00245`** / **`0.00019 ± 0.00007`** | `0.01728 ± 0.01144` / `0.00828 ± 0.00678` |
| **Layerized Novel Maps (Top-5 / Top-1, $\downarrow$)** | `16.14% ± 4.34%` / `16.51% ± 5.20%` | **`15.85% ± 2.99%`** / **`13.50% ± 4.14%`** | `25.64% ± 14.40%` / `31.13% ± 21.36%` |
| **PCA Hidden Sym. $L_{\text{sym}}$ (Top-5 / Top-1, $\downarrow$)** | `1.340 ± 0.106` / `1.188 ± 0.066` | **`1.262 ± 0.269`** / **`1.145 ± 0.259`** | `1.461 ± 0.333` / `1.437 ± 0.438` |
| **Layer-Col Sweep Straightness (Top-5, $\uparrow$)** | **`0.260 ± 0.036`** *(5/5 vs. R3)* | `0.218 ± 0.039` *(4/5 vs. R3)* | `0.193 ± 0.034` |
| **Layer-Col Mid-Sweep Jitter (Top-5 / Top-1, $\downarrow$)** | **`0.00286 ± 0.00059`** / `0.00226 ± 0.00130` | `0.00357 ± 0.00127` / **`0.00153 ± 0.00100`** | `0.01004 ± 0.00775` / `0.01204 ± 0.01039` |

Fixed-Goal `"Seek a Skull"` produces **0/5 human-recognizable skulls** across all five seeds—failing either into high-frequency chromatic moiré/neon texture exploits (Seeds 42, 137, 256, 512) or a completely solid black canvas (Seed 1024, `DINOv2 eRank = 5.6`), with **`76.6%`** late revisit (5/5), **`−54.3%`** DINOv2 eRank collapse (5/5), and **`43.6×` higher Top-1 raw CLIP jitter** / **`7.86×` higher Top-1 mid-sweep jitter** vs. `R2`. By contrast, **Broad Goal-Free Semantic EFE (`R2`)** multiplies positive objectness yield **`4.99×`** over `R1` (5/5, `p = 0.0625`), maximizes DINOv2 & CLIP archive diversity (`92.58 / 48.61`) with near-zero revisit (`0.0002`), and preserves compact UFR internals (`15.85%` Top-5 / `13.50%` Top-1 novel hidden maps, lowest PCA symmetry energy `1.262 / 1.145`).

- **Phase 9 5-Seed Artifacts:** [Report](SEMANTIC_EMERGENCE_REPORT.md) · [3×5 Peak Gallery](outputs/semantic_emergence_5seed/three_regimes_gallery.png) · [5-Seed UFR & Diversity Comparison](outputs/semantic_emergence_5seed/ufr_vs_goal_comparison.png) · [Summary JSON](outputs/semantic_emergence_5seed/summary.json) · [Summary CSV](outputs/semantic_emergence_5seed/summary.csv)

![Phase 9 5-Seed Three Regimes Gallery](outputs/semantic_emergence_5seed/three_regimes_gallery.png)

![Phase 9 5-Seed UFR vs. Goal Comparison](outputs/semantic_emergence_5seed/ufr_vs_goal_comparison.png)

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

### Phase 10E: 5-Seed Controlled Phase 10 Ablation (No-BALD vs. No-EoT vs. Full EoT-EFE)

To causally isolate **DINOv2 BALD epistemic repulsion** and **Expectation-over-Transformations (EoT) pragmatic hardening** from the 64-concept `MultiNicheBranchingArchive` itself on the clean post-Wave 2/3 codebase, we ran a matched **3-regime × 5-seed (`[42, 137, 256, 512, 1024]`) × 200-generation** controlled ablation (`15` runs, **`144,000`** total evaluations, CPU BF16, `ViT-B/32`, `112×112`, `pop_size=48`, `M=12`, HSV, `jitter_views=1`) holding the branching archive and CPPN-NEAT configuration strictly identical, evaluated uniformly under 2-view EoT, 5-view spatial-jitter stress, multi-scale (`64/112/224`) invariance, `u_detail_eot`, clone clustering, archive eRank/KoLeo, late revisit rate, and a Kumar-exact `LayerizedCPPN` UFR audit (`15` diverse elites/regime, `45` total, all lossless $\le 7.33\times 10^{-6}$; table reports 5-seed `mean ± sample SD [ddof=1, n=5]` computed directly from raw per-seed arrays; full report in [PHASE10_ABLATION_REPORT.md](PHASE10_ABLATION_REPORT.md), raw summary in [`outputs/phase10_ablation_5seed/summary.json`](outputs/phase10_ablation_5seed/summary.json) and [`summary.csv`](outputs/phase10_ablation_5seed/summary.csv), CLI [`scripts/run_phase10_ablation.py`](scripts/run_phase10_ablation.py)):

| Metric (5-Seed `mean ± SD [ddof=1]`, 200 Gens) | Control A: No-BALD ($\lambda_{\text{epi}}=0$, EoT) | Control B: No-EoT (BALD, 1-View) | **Full EoT-EFE** ($\lambda_{\text{epi}}=1$, EoT) | Full vs. A (Wins) | Full vs. B (Wins) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **Uniform 2v EoT Positive Niches (of 64) ↑** | `28.8 ± 6.4` | **`39.6 ± 3.9`** | `39.0 ± 5.6` | **5/5** (`1.35×`, `p=0.0625`) | 1/5 (1t) |
| **Uniform 2v EoT Elite Survival % (FP Rate) ↑** | `99.53% ± 1.05%` (`0.47%`) | `98.73% ± 0.97%` (`1.27%`) | **`99.82% ± 0.40%`** (**`0.18%`**) | 1/5 (3t) | **4/5 (1t)** (`7.06×` ↓ FP) |
| **5v Stress Elite Survival % ↑** | `98.14% ± 2.39%` | `98.11% ± 1.27%` | **`98.44% ± 0.67%`** | 3/5 | 2/5 |
| **Sub-Pixel Drop (Archive 1v→2v / Top-8 1v→2v) ↓** | **`0.00011`** / **`−0.00015`** | `0.00063` / `0.00119` | `0.00035` / `0.00037` | 2/5 / 2/5 | **4/5** (`1.81×`) / **4/5** (`3.24×`) |
| **Sub-Pixel Drop (Archive 1v→5v) / Top-8 MS Worst ↓** | **`0.00030`** / **`0.00155`** | `0.00098` / `0.00446` | `0.00061` / `0.00297` | 2/5 / 1/5 | **4/5** (`1.62×`) / **4/5** (`1.50×`) |
| **Mean / Max Top-8 `u_detail_eot` ↑** | `+0.0143` / `+0.0351` | **`+0.0209`** / `+0.0413` | `+0.0146` / **`+0.0426`** | 3/5 / **4/5** (`+21.4%`) | 1/5 / 2/5 |
| **Final DINOv2 Archive eRank ↑** | `52.56 ± 20.11` | **`104.85 ± 2.50`** | `102.87 ± 1.59` | **5/5** (`1.96×`, `p=0.0625`) | 1/5 |
| **Final CLIP Archive eRank ↑** | `28.07 ± 11.41` | `57.41 ± 2.30` | **`59.34 ± 2.25`** | **5/5** (`2.11×`, `p=0.0625`) | **4/5** (`+3.4%`) |
| **Mean Late Revisit Rate ($\Delta t \ge 10$) ↓** | `0.1810 ± 0.1502` | **`0.0000 ± 0.0000`** | `0.00026 ± 0.00039` | **5/5** (`687.7×` ↓, `p=0.0625`) | 0/5 (3t) |
| **Top-8 Unique CLIP (`@0.90`) / Strict DINO (`@0.80`) ↑** | `4.0 ± 2.3` / `7.2 ± 1.3` | **`6.4 ± 2.1`** / **`8.0 ± 0.0`** | **`6.4 ± 1.5`** / **`8.0 ± 0.0`** | **4/5** (`1.60×`) / 2/5 (3t) | 2/5 / 5 ties |
| **Final Pop Topology (`N / E / D`)** | `11.1 ± 1.3 / 16.7 ± 2.4 / 4.1` | `20.2 ± 6.5 / 41.9 ± 18.6 / 7.0` | **`18.7 ± 2.4 / 35.0 ± 7.1 / 6.8`** | **5/5** (`1.69× N, 2.10× E`) | `2.6×` tighter `E` SD |
| **UFR Absolute Novel Maps (15 Elites, 5-Seed SD) ↑** | `3.40 ± 1.14` (`28.9%`\*) | **`7.47 ± 2.64`** (`19.3%`) | `7.13 ± 1.37` (`20.4%`) | **5/5** (`2.10×`, `p=0.0625`) | 2/5 |
| **UFR PCA Hidden Sym. $L_{\text{sym}}$ (5-Seed SD) ↓** | `1.163 ± 0.111` | `1.317 ± 0.146` | **`1.164 ± 0.167`** | 2/5 | **5/5** (`−11.6%`, `p=0.0625`) |
| **UFR Active Straightness / Mid-Jitter (5-Seed SD)** | `0.219 ± 0.034` / `0.0033 ± 0.0010` | `0.223 ± 0.044` / `0.0044 ± 0.0013` | `0.201 ± 0.053` / `0.0050 ± 0.0012` | 2/5 / 1/5 | 2/5 / 2/5 |

*\*`Control A`'s `28.9%` novel-map fraction reflects frozen shallow `3.6`-hidden-node graphs (`3.40` novel maps), whereas both BALD regimes build deep hierarchical circuits (`9.7–9.8` hidden nodes, `2.10×` more novel maps) while keeping high Kumar UFR compactness (`19%–20%`).*

**Orthogonal Causal Takeaway:** Neither component is redundant—they act along **orthogonal axes**:
1. **BALD drives anti-collapse exploration & complexification (`Full` vs. `Control A: No-BALD`):** Without BALD, the 64-concept branching archive stagnates on shallow `11.1`-node smooth contours (`7.7%–44.6%` revisit across all 5 seeds; Seed 512 collapses to DINOv2 eRank `17.2`; Seeds 256/1024 collapse to `2–3/8` Top-8 DINOv2 visual clusters). Adding BALD unanimously (**5/5 seeds**, $p = 0.0625$) lifts EoT-verified niches **`1.35×`** (`39.0` vs. `28.8`), DINOv2 eRank **`1.96×`** (`102.87` vs. `52.56`), CLIP eRank **`2.11×`** (`59.34` vs. `28.07`), cuts late revisit **`687.7×`** (`0.00026` vs. `0.1810`), doubles active connections (`35.0` vs. `16.7`) and UFR novel maps (`7.13` vs. `3.40`), and cuts Top-8 pairwise CLIP cosine on 5/5 seeds.
2. **CLIP EoT acts as a precision shift/multi-scale stabilizer & hidden-symmetry regularizer (`Full` vs. `Control B: No-EoT`):** Even with DINOv2 `alpha_jit=2.0` already protecting `Control B` on clean post-Wave-2 DAGs, adding CLIP EoT cuts 2-view archive false positives **`7.06×`** (`0.18%` vs. `1.27%`, 4/5 + 1t, CI excludes 0), cuts Top-8 2-view sub-pixel margin drop **`3.24×`** (`0.00037` vs. `0.00119`, 4/5, CI excludes 0), cuts archive 2v/5v and Top-8 multi-scale drops **`1.50×–1.81×`** (4/5), boosts CLIP archive eRank (`+3.4%`, 4/5, CI excludes 0), lowers UFR PCA hidden symmetry energy $L_{\text{sym}}$ on **5/5 seeds** (`−11.6%`, `p = 0.0625`, CI excludes 0), and tightens edge-count SD **`2.6×`**, with an honest trade-off on coarse `ViT-B/32` `top8_mean_u_detail_eot` (`+0.0146` vs. `+0.0209`) where `gamma_amb=50` mildly damps high-contrast edges.

- **Phase 10E 5-Seed Artifacts:** [Ablation Report](PHASE10_ABLATION_REPORT.md) · [5-Seed Curves](outputs/phase10_ablation_5seed/phase10_ablation_curves.png) · [Seed 42 Top-8 Elite Comparison](outputs/phase10_ablation_5seed/phase10_ablation_showcases_seed42.png) · [Summary JSON](outputs/phase10_ablation_5seed/summary.json) · [Summary CSV](outputs/phase10_ablation_5seed/summary.csv) · [Runner CLI](scripts/run_phase10_ablation.py)

![Phase 10E 5-Seed Controlled Ablation Curves](outputs/phase10_ablation_5seed/phase10_ablation_curves.png)

![Phase 10E Seed 42 Top-8 Elite Showcase Comparison](outputs/phase10_ablation_5seed/phase10_ablation_showcases_seed42.png)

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

### 15.3 Phase 12C: 5-Seed Closed-Loop Cascading Exaptation (`17,568 ± 429` Matched Evals / Arm / Seed)
Closing the Two-Timescale Active Inference loop automatically (`src/efe_picbreeder/engine/cascading_exaptation.py`, CLI [`scripts/run_cascading_exaptation.py`](scripts/run_cascading_exaptation.py)) across **5 matched seeds (`[42, 137, 256, 512, 1024]`, 10 runs, `175,680` total evaluations)** under a **100% symmetric detail-aware archive** (`MultiConceptDetailScorer` ranking both arms identically by `u_detail_eot` in `<0.1 ms`/gen with zero extra vision passes + phenotype cosine deduplication at `0.995`, removing any asymmetric burst re-injection privilege), comparing **250 outer gens + 5–6 automatic 40-gen bursts** (`cascading_efe`: 6 bursts = `17,760` evals on Seeds `42, 137, 256, 1024`; 5 bursts by gen 250 = `16,800` evals on Seed `512`) against a **350–370-gen flat branching control** (`flat_branching`: `370` gens on 4 seeds, `350` gens on Seed `512`) at an **exact matched budget on 5/5 seeds** (`[17760, 17760, 17760, 16800, 17760]` → **`17,568 ± 429`** evals/arm/seed; `mean ± sample SD [ddof=1, n=5]` computed directly from raw per-seed floats; full analysis in [PHASE12C_CASCADING_REPORT.md](PHASE12C_CASCADING_REPORT.md), raw summary in [`outputs/phase12_cascading_5seed/summary.json`](outputs/phase12_cascading_5seed/summary.json) and [`summary.csv`](outputs/phase12_cascading_5seed/summary.csv)):

| Metric (5-Seed `mean ± SD [ddof=1]`, Exact `17,568 ± 429` Evals/Arm/Seed) | `flat_branching` (350–370g, 0 Bursts) | **`cascading_efe`** (250g + 5–6 Bursts) | Delta & Paired Wins |
| :--- | ---: | ---: | :--- |
| **Archive Max `u_detail_eot` ($\uparrow$)** | `+0.0520 ± 0.0099` | **`+0.0660 ± 0.0104`** | **`+27.00%`** (`1.270×`, **`5/5`**, `p_two=0.0625`, CI > 0) |
| **Top-8 / Top-16 Mean `u_detail_eot` ($\uparrow$)** | `+0.0355 ± 0.0037` / `+0.0295 ± 0.0027` | **`+0.0425 ± 0.0049`** / **`+0.0325 ± 0.0031`** | **`+19.75%`** (**`5/5`**) / **`+10.10%`** (**`5/5`**), `p_two=0.0625` |
| **Archive Max Broad 2v EoT Margin ($\uparrow$)** | `+0.0442 ± 0.0087` | **`+0.0570 ± 0.0055`** | **`+29.14%`** (`1.291×`, **`5/5`**, `p_two=0.0625`, CI > 0) |
| **Burst `#1` Retention & Paired Burst-Concept Wins** | — | **`29/29` (`100.0%`)** `#1` retained *(was `16/28 = 57.1%`)* | Beats Flat **`28/28` (`100.0%`)**, `Δ = +0.0192 ± 0.0140` |
| **Post-Fix Outer Cross-Concept Cascades (All-Time / `#1`)** | `0` / `0` | **`37.4 ± 9.2`** / **`30.2 ± 12.7`** (`73.7%`) | **`5/5`** (`0.0` `#1` in-burst contamination) |
| **Non-B1 `#1` Outer Cascades (B2–B6 / B4–B6) & Chains** | `0` / `0` | **`21.4 ± 12.3`** (`11.4 ± 11.2`) / **`3.4 ± 2.7`** (`17`) | **`5/5`** / **`5/5`** |
| **In-Burst Concept Shifts (Separated Post-Wave-1)** | `0` | **`0.60 ± 0.55`** (`3/29` bursts; `0.0 ± 0.0` `#1`) | Cleanly isolated |
| **Wall Time / Seed & Mean Late Revisit ($\Delta t \ge 10$, $\downarrow$)** | `410.1 ± 53.4 s` / `0.00042 ± 0.00068` | **`401.7 ± 51.4 s`** / **`0.00021 ± 0.00031`** | **`−2.04%`** (**`5/5`**, `p_two=0.0625`) / **`−50.00%`** (`0.0` on 3/5) |
| **Matched-3k CLIP & DINO eRank / 2v-Pos Niches** | `59.31 ± 2.34` & **`107.73 ± 0.78`** / **`44.6 ± 2.6`** | **`59.73 ± 3.16`** & `105.53 ± 2.27` / `40.6 ± 5.4` | **`+0.71%`** *(CLIP gap gone)* / `−2.04%` / `−8.97%` *(breadth cost)* |
| **2v EoT Survival (All) & `#1` Sub-Pixel Drop ($\downarrow$)** | **`100.00% ± 0.00%`** / `0.00036 ± 0.00035` | `99.63% ± 0.51%` / **`0.00023 ± 0.00032`** | `−0.37%` / **`−36.63%`** (`4/5`) |
| **Top-3 UFR Novel Latent Map Fraction (15 Elites/Arm, $\uparrow$)** | `16.68% ± 2.70%` | **`20.95% ± 4.83%`** | **`+25.62%`** (`1.256×`, **`4/5`**) |
| **Top-3 UFR Straightness ($\uparrow$) / Mid-Jitter ($\downarrow$) / Min ID ($\uparrow$)** | `0.2066 ± 0.0307` / `0.00600 ± 0.00233` / `0.7651 ± 0.0460` | **`0.2342 ± 0.0623`** / **`0.00458 ± 0.00169`** / **`0.8011 ± 0.0404`** | **`+13.33%`** (`3/5`) / **`−23.59%`** (`3/5`) / **`+4.70%`** (`4/5`, CI > 0) |
| **Top-3 UFR Compactness (`Hidden N / Active E / Depth / Params`, $\downarrow$)** | `9.40 ± 3.19 / 31.87 ± 10.87 / 6.13 ± 1.54 / 436.5 ± 177.6` | **`7.07 ± 1.88 / 25.47 ± 4.02 / 5.13 ± 0.99 / 240.7 ± 112.0`** | **`−24.82%`** (`4/5`) / `−20.08%` / `−16.30%` / **`−44.84%`** (CI < 0) |

- **Symmetric Archive Fix, 5/5 Quality Sweep & UFR Compactness:** Applying identical zero-vision-overhead `MultiConceptDetailScorer` ranking (`u_detail_eot`, `<0.1 ms`/gen) and phenotype cosine deduplication (`0.995`) to **both** arms improved `flat_branching` symmetrically (Top-8 `+0.0340 → +0.0355`, Top-16 `+0.0269 → +0.0295`), raised `cascading_efe` burst `#1` retention from `16/28 (57.1%)` to **`29/29 (100.0%)`**, lifted paired burst-concept wins to **`28/28 (100.0%)`**, and produced a **unanimous `5/5` sweep (`p_two = 0.0625`, all 95% CIs > 0)** across Archive Max `u_detail_eot` (**`+27.00%`**, `1.270×`), Top-8 Mean (**`+19.75%`**), Top-16 Mean (**`+10.10%`**), and Archive Max Broad EoT (**`+29.14%`**), while eliminating the Matched-3,000 CLIP eRank gap (`59.73` vs. `59.31`, **`+0.71%`**) and running **`−2.04%` faster** on `5/5` seeds. Outer cross-concept exaptation remains cleanly verified (`37.4 ± 9.2` all-time / `30.2 ± 12.7` final `#1` outer cascades/seed across `17` burst-to-burst chains on `5/5` seeds, with `0` `#1` in-burst contamination), and across all `30/30` lossless Kumar `LayerizedCPPN` audits (worst max diff $5.66\times 10^{-6}$), `cascading_efe` stays markedly leaner (**`−44.84%`** dense params, **`−24.82%`** hidden nodes, **`+25.62%`** novel UFR efficiency) while candidly trading `−4.0` 2v-positive niches (`40.6` vs. `44.6`, `−8.97%`) for the `~31.7%` burst budget.
- **Phase 12C 5-Seed Artifacts:** [Phase 12C Report](PHASE12C_CASCADING_REPORT.md) · [Seed 42 Cascading vs. Flat 512×512 Comparison](outputs/phase12_cascading_5seed/cascading_vs_flat_512.png) · [5-Seed Lineage Graph & Paired Slopegraphs](outputs/phase12_cascading_5seed/cascading_lineage_graph.png) · [Summary JSON](outputs/phase12_cascading_5seed/summary.json) · [Summary CSV](outputs/phase12_cascading_5seed/summary.csv)

![Phase 12C 5-Seed Cascading vs Flat Comparison](outputs/phase12_cascading_5seed/cascading_vs_flat_512.png)

![Phase 12C 5-Seed Cascading Lineage Graph](outputs/phase12_cascading_5seed/cascading_lineage_graph.png)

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

Additional zero-overhead fast paths include `@lru_cache` sub-pixel shift grids, zero-vision-overhead `MultiConceptDetailScorer` (`<0.1 ms`/gen), DINOv2-only cached preseeds across cascading bursts, zero-clone rejection checks in `MultiNicheBranchingArchive.insert`, single-view CLIP scoring when `use_eot=False`, winner-only DINOv2 encoding when `lambda_epi=0.0`, and on-device parameter snapshots during dense twin training.

---

## 17. LaTeX Preprint

The complete publication-ready LaTeX manuscript and compiled PDF synthesizing Phases 1–12C (derivations, 5-seed core ablations, weight-space UFR vs. FER, 3-seed forgetting probes, Hybrid EFE, Phase 8 Kumar exact protocol alignment, 5-seed Phase 9 goal-free semantic emergence, Phase 10B–E 2,000-gen `ViT-B/16` scaling & 5-seed orthogonal ablation, Phase 11 two-timescale exaptation bursts, and Phase 12A–C recognizable object UFR showdown, Picbreeder-exact basis, and 5-seed closed-loop cascading exaptation — **631,680** evaluations across the four core 5-seed benchmark suites: `240,000 + 72,000 + 144,000 + 175,680`) are maintained separately as a companion preprint and are available on request (with all reproducible code, configs, metrics, and figures included directly in this repository).

---

## 18. Repository Structure & Documentation

```text
EFE_Picbreeder/
├── README.md                         # Project overview, math, quickstart, and benchmark results
├── RESEARCH_NOTES.md                 # Literature audit, observer proofs, hardware profiling
├── ARCHITECTURE.md                   # System design, module interfaces, verification protocol
├── ABLATION_REPORT.md                # Phase 4 5-seed × 200-gen controlled 5-regime ablation report
├── PHASE5_REPORT.md                  # Phase 5 multi-backbone fusion & jitter sweep report
├── WEIGHT_SPACE_REPORT.md            # Phase 6 weight-space disentanglement (UFR vs. FER) report
├── UFR_FORGETTING_REPORT.md          # Phase 7A 3-seed basis-agnostic UFR & forgetting report
├── KUMAR_ALIGNMENT_REPORT.md         # Phase 8 Kumar et al. (2025) exact protocol alignment report
├── SEMANTIC_EMERGENCE_REPORT.md      # Phase 9 5-seed goal-free semantic emergence vs. fixed-goal report
├── PHASE10_SCALEUP_REPORT.md         # Phase 10B 500-gen ViT-B/32 branching scale-up & UFR audit report
├── PHASE10_VITB16_1000_REPORT.md     # Phase 10C 1,000-gen ViT-B/16 branching scale-up & UFR audit report
├── PHASE10_VITB16_2000_REPORT.md     # Phase 10D 2,000-gen ViT-B/16 4-way scaling & UFR audit report
├── PHASE10_ABLATION_REPORT.md        # Phase 10E 5-seed controlled ablation (No-BALD vs. No-EoT vs. Full EoT-EFE)
├── PHASE11_EXAPTATION_REPORT.md      # Phase 11 two-timescale opportunistic exaptation bursts report
├── PHASE12A_OBJECT_UFR_REPORT.md     # Phase 12A recognizable object UFR vs. FER showdown report
├── PHASE12B_PICBREEDER_BASIS_REPORT.md # Phase 12B Picbreeder-exact [-1, 1] basis evaluation report
├── PHASE12C_CASCADING_REPORT.md      # Phase 12C 5-seed closed-loop cascading exaptation report
├── pyproject.toml                    # Package metadata & dependencies
├── LICENSE                           # MIT License
├── CITATION.cff                      # Machine-readable citation metadata
├── configs/                          # YAML experiment configs (RFF-BLR, Picbreeder-exact, Semantic Branching, RND, baselines)
├── notebooks/                        # Google Colab Cloud GPU notebook (EFE_Picbreeder_Colab_GPU.ipynb)
├── src/efe_picbreeder/               # Core package (cppn, encoder, observer, engine, diagnostics, app)
├── scripts/                          # CLI runners (evolution, sanity checks, ablations, phases 5-12C, overnight CPU, explorer)
└── tests/                            # Pytest suite (140 tests)
```

---

## 19. Citation

If you use this software or experimental suite in your research, please cite it using [`CITATION.cff`](CITATION.cff):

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

---

## 20. License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for details.
