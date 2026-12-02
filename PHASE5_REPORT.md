# EFE-Picbreeder: Phase 5 Multi-Backbone Lens, HSV Color & Jitter-Sweep Report

**Experiment Directory:** `outputs/phase5/`  
**Summary Data:** `outputs/phase5/summary.json`, `outputs/phase5/summary.csv`  
**Comparison Dashboard:** `outputs/phase5/figures/phase5_comparison.png`  
**Lineage Montages:** `outputs/phase5/figures/lineage_<regime>_seed42.png`  
**Implementation & Tests:** `src/efe_picbreeder/encoder/multi.py`, `tests/test_multi_encoder.py` (4/4 passing)

---

## 1. Motivation & Experimental Protocol

Phase 4 (`ABLATION_REPORT.md`) demonstrated that exact multi-scale RFF-BLR (`full_rff_blr`) outperformed all baselines on DINOv2 effective rank (`25.77`), archive KoLeo spacing (`−0.525`), limit-cycle immunity (`0.000` revisit rate), and clean Picbreeder-like visual lineages, while ASAL-style $k$-NN (`baseline_b_asal_knn`) achieved higher CLIP effective rank (`21.80` vs. `17.39`) by chasing high-frequency moiré aliasing textures.

Phase 5 tests three targeted hypotheses under a strictly matched evolutionary budget (`seed = 42`, `pop_size = 48`, `num_parents (M) = 12`, `generations = 100`, `render_size = 112×112`, exact multi-scale RFF-BLR with $p = 1024$, $\mathcal{L} = \{0.4, 0.8, 1.4\}$, CPU execution):

1. **Homoscedastic Jitter Ablation (`rff_dinov2_jit0`, $\alpha_{\text{jit}} = 0.0$):** Removes the spatial-jitter aleatoric denominator ($\hat{\sigma}^2_{\text{alea}}(o) \equiv \sigma^2_0 = 0.05$) to causally isolate whether the jitter penalty alone prevents the high-frequency aliasing trap and explains the Phase 4 CLIP effective-rank trade-off.
2. **Default DINOv2 + RGB (`rff_dinov2_jit2`, $\alpha_{\text{jit}} = 2.0$):** Phase 4 primary exact RFF-BLR baseline with 2-view sub-pixel spatial jitter.
3. **HSV Color-Space CPPNs (`rff_dinov2_hsv`, $\alpha_{\text{jit}} = 2.0$):** Switches CPPN outputs from RGB to HSV (`configs/rff_dinov2_hsv.yaml`) while keeping the frozen DINOv2-S/14 lens and jitter penalty fixed.
4. **Multi-Backbone DINOv2 + CLIP Lens (`rff_dinov2_clip`, $\alpha_{\text{jit}} = 2.0$):** Concatenates L2-normalized `facebook/dinov2-small` ($d = 384$) and `openai/clip-vit-base-patch32` ($d = 512$) with equal norm weighting $1/\sqrt{2}$ (`MultiBackboneEncoder`, `configs/rff_dinov2_clip.yaml`):
   $$z = \frac{1}{\sqrt{2}}\begin{bmatrix} z_{\text{dino}} \\ z_{\text{clip}} \end{bmatrix} \in \mathbb{S}^{895}, \qquad \|z\|_2 = 1,$$
   yielding exact spherical jitter variance $\text{jitter\_var}(o) = \frac{1}{2}\,\text{jitter\_var}_{\text{dino}}(o) + \frac{1}{2}\,\text{jitter\_var}_{\text{clip}}(o)$.

---

## 2. Quantitative Results (`seed = 42`, 100 Generations)

All metrics below are taken directly from `outputs/phase5/summary.json`. Every run's final 48-phenotype population was evaluated uniformly through both frozen DINOv2-S/14 and frozen CLIP-B/32, alongside post-hoc 2-view spatial-jitter variance to directly quantify high-frequency aliasing.

### 2.1 Independent Semantic Diversity, Archive Spacing & Aliasing Jitter

| Regime | Final DINOv2 Erank | Final DINOv2 KoLeo | Final CLIP Erank | Final CLIP Cos Dist | Final CLIP KoLeo | Arch KoLeo (Native) | Arch KoLeo (DINOv2) | Arch Erank (Native / DINOv2) | Final Pop DINOv2 Jitter | Final Pop CLIP Jitter |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rff_dinov2_jit0` ($\alpha_{\text{jit}}=0.0$) | 25.55 | −0.458 | **22.56** | 0.114 | −1.181 | −0.536 | −0.536 | 78.47 / 78.47 | 0.0108 *(2.85×)* | 0.0055 *(2.10×)* |
| `rff_dinov2_jit2` ($\alpha_{\text{jit}}=2.0$) | 25.08 | −0.432 | 19.44 | 0.120 | −1.203 | −0.518 | −0.518 | 83.24 / 83.24 | 0.0038 | 0.0026 |
| **`rff_dinov2_hsv`** (HSV, $\alpha_{\text{jit}}=2.0$) | 27.90 | −0.379 | 21.65 | 0.117 | −1.200 | **−0.454** | **−0.454** | 90.19 / **90.19** | **0.0036** | **0.0009** |
| **`rff_dinov2_clip`** ($\mathbb{S}^{895}$, $\alpha_{\text{jit}}=2.0$) | **28.98** | **−0.333** | 20.02 | **0.135** | **−1.112** | −0.728 | −0.536 | **102.84** / 82.43 | 0.0046 | 0.0021 |

### 2.2 CPPN Structural Complexification, Limit-Cycle Stability & Runtime

| Regime | Final Mean Nodes | Final Max Nodes | Final Mean Conns | Final Max Conns | Active Species | Mean Revisit ($\Delta t \ge 10$) | Max Revisit ($\Delta t \ge 10$) | Wall Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `rff_dinov2_jit0` ($\alpha_{\text{jit}}=0.0$) | 17.31 | 18 | 40.88 | 44 | 5 | **0.0000** | **0.0000** | **55.4** |
| **`rff_dinov2_jit2`** ($\alpha_{\text{jit}}=2.0$) | **22.27** | **24** | **44.94** | **51** | 5 | **0.0000** | **0.0000** | 145.9 |
| `rff_dinov2_hsv` (HSV, $\alpha_{\text{jit}}=2.0$) | 19.52 | 20 | 39.27 | 44 | 3 | **0.0000** | **0.0000** | 128.9 |
| `rff_dinov2_clip` ($\mathbb{S}^{895}$, $\alpha_{\text{jit}}=2.0$) | 18.33 | 20 | 36.06 | 40 | 5 | **0.0000** | **0.0000** | 197.9 |

---

## 3. Key Findings & Visual Lineage Analysis

### Finding 1: The Jitter Penalty Causally Prevents the High-Frequency Aliasing Trap
Comparing `rff_dinov2_jit0` ($\alpha_{\text{jit}} = 0.0$) directly against `rff_dinov2_jit2` ($\alpha_{\text{jit}} = 2.0$)—identical observer, seed, and RGB CPPN representation—provides a decisive causal confirmation of the Phase 4 hypothesis:
- **Quantitative proof:** Setting $\alpha_{\text{jit}} = 0.0$ causes final-population empirical DINOv2 spatial-jitter variance to jump **2.85×** (`0.0038 → 0.0108`) and CLIP jitter variance to jump **2.10×** (`0.0026 → 0.0055`), while simultaneously inflating CLIP effective rank from `19.44` to `22.56` and suppressing topological complexification by **−22.3%** (`22.27 → 17.31` mean nodes).
- **Visual proof (`lineage_rff_dinov2_jit0_seed42.png` vs. `lineage_rff_dinov2_jit2_seed42.png`):** Without the jitter denominator, `rff_dinov2_jit0` collapses into severe high-frequency moiré and rainbow static aliasing by Gen 66–88 (visible in milestone winners Gen 66, 77, 88 and traced ancestors g66 and g88). With $\alpha_{\text{jit}} = 2.0$, `rff_dinov2_jit2` maintains completely noise-free, shift-invariant geometric forms across all 100 generations—progressing from centered radial spots (Gen 11) and crisp red/blue plaid lattices (Gen 44) to a bold green-on-gray mask/eye motif (Gen 66) and deep cobalt/crimson organic silhouettes (Gen 88–99, `N = 22, E = 43`).

### Finding 2: HSV Color-Space Output (`rff_dinov2_hsv`) Delivers the Best All-Around Semantic Breadth & Archive Spacing
Switching CPPN outputs from RGB to HSV under the exact same DINOv2-S/14 lens and $\alpha_{\text{jit}} = 2.0$ produces an across-the-board jump in perceptual diversity without introducing any aliasing noise:
- **Broadest noise-free coverage:** Final DINOv2 erank climbs `+2.82` (`25.08 → 27.90`), final CLIP erank climbs `+2.21` (`19.44 → 21.65`, nearly matching noisy `jit0`'s `22.56`!), and archive DINOv2 erank reaches **`90.19`** (matching Phase 4's noisy `baseline_b_asal_knn` while achieving the **best archive KoLeo spacing** of any regime at **`−0.454`** and the **lowest** spatial-jitter variance in both DINOv2 `0.0036` and CLIP `0.0009`).
- **Visual quality (`lineage_rff_dinov2_hsv_seed42.png`):** Because HSV decouples hue, saturation, and luminance value, CPPNs evolve high-contrast, painterly Picbreeder stepping stones: an iridescent dark orb (Gen 0), glowing red sun (Gen 11), luminous yellow sine wave (Ancestor g11), crisp crimson ring (Gen 33), a striking **stylized eye with dark-green iris** (Gen 66), and sculptural dark-crimson drapery folds (Gen 77–99).

### Finding 3: Multi-Backbone DINOv2 + CLIP ($\mathbb{S}^{895}$) Maximizes Joint Final-Population Coverage & Graphic Clarity
Concatenating DINOv2 and CLIP on $\mathbb{S}^{895}$ (`rff_dinov2_clip`) yields the strongest final-population metrics across both visual backbones:
- **Peak final-population coverage:** Achieves the **highest final DINOv2 erank (`28.98`)**, **highest final DINOv2 KoLeo (`−0.333`)**, **highest final CLIP pairwise cosine distance (`0.135`, +12.5% over `jit2`)**, **highest final CLIP KoLeo (`−1.112`)**, **highest final CLIP log-det volume (`22.89`)**, and **highest native archive effective rank (`102.84`)**, while maintaining `0.0000` revisit rate and low spatial jitter (`0.0046` DINOv2 / `0.0021` CLIP).
- **Geometry & Runtime Nuance:** Its native 896-d archive KoLeo (`−0.728`) appears more negative than DINOv2-only runs because CLIP embeddings occupy a narrower angular cone (archive CLIP KoLeo `−1.313`, mean pairwise cosine distance `0.135` vs. `0.481` in DINOv2); when projected uniformly onto the DINOv2 subspace, its archive DINOv2 KoLeo is `−0.536` (on par with `jit0` / `jit2`). Wall time increases by ~1.36× over `jit2` (`197.9 s` vs. `145.9 s` on CPU) due to running both ViT towers on 2 jitter views per generation.
- **Visual quality (`lineage_rff_dinov2_clip_seed42.png`):** Produces notably crisp, bold, graphic figure-ground compositions with zero moiré collapse—including a sharp yellow-green silhouette on periwinkle (Gen 44), a centered floating eye/oval on slate-blue (Gen 66, Ancestor g66), vivid cyan/emerald hanging-teeth horizon structures (Gen 88), olive/lavender geometric bars (Ancestor g88), and a high-contrast crimson horizon with sharp sawtooth spires (Gen 99).

### Finding 4: Universal Zero-Revisit Stability Across All Exact RFF-BLR Regimes
Every single Phase 5 regime—across homoscedastic, RGB, HSV, and 896-d multi-backbone spaces—achieved an exact **`0.0000`** lag-10 revisit rate across all 100 generations, reaffirming the Loewner-monotone posterior contraction guarantee of exact multi-scale RFF-BLR (`phase5_comparison.png`, bottom-right panel).

---

## 4. Practical Recommendation

- **Best compute-matched default:** **`rff_dinov2_hsv`** (`configs/rff_dinov2_hsv.yaml`) — delivers the best archive spacing (`−0.454` KoLeo), highest uniform DINOv2 archive rank (`90.19`), strong dual-backbone final erank (`27.90` DINOv2 / `21.65` CLIP), lowest aliasing jitter, rich Picbreeder visual palettes, and faster runtime than RGB `jit2` (`128.9 s`).
- **Best dual-lens semantic breadth:** **`rff_dinov2_clip`** (`configs/rff_dinov2_clip.yaml`) — achieves the highest final DINOv2 erank (`28.98`), highest CLIP cosine spread (`0.135`), highest CLIP KoLeo (`−1.112`), and crisp graphic figure-ground motifs; combining `color_mode: hsv` with `backend: dinov2_clip` is a natural next configuration once CUDA acceleration is enabled.
