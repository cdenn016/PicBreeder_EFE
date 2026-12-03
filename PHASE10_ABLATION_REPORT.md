# Phase 10E Controlled 3-Seed Ablation Report: Isolating BALD Epistemic Value & EoT Pragmatic Hardening

## Executive Summary

To close the primary Reviewer-2 confound on Phase 10 — whether the gains of **EoT-Hardened Semantic EFE + Multi-Niche Picbreeder Branching** come merely from the 64-concept MAP-Elites branching archive (Innovation-Engines baseline) rather than from **DINOv2 BALD epistemic repulsion** and **Expectation-over-Transformations (EoT) pragmatic hardening** — we ran a matched **3-regime × 3-seed (`[42, 137, 256]`) × 200-generation** controlled ablation (`9` runs, `9,600` evaluations/run, `86,400` total evaluations) on CPU BF16 (`ViT-B/32`, `112×112`, `pop_size=48`, `M=12`, HSV, `jitter_views=1`, 12 physical CPU threads) holding the 64-concept `MultiNicheBranchingArchive` and CPPN-NEAT configuration **strictly identical**:

- **`Control A (No BALD)`**: `lambda_epi=0.0, lambda_prag=1.0, use_eot=True, gamma_amb=50.0` (64-concept MAP-Elites / Innovation-Engines branching baseline with EoT pragmatic prior, **no BALD**).
- **`Control B (No EoT)`**: `lambda_epi=1.0, lambda_prag=1.0, use_eot=False, gamma_amb=0.0` (DINOv2 BALD + 64-concept branching with **single-view unperturbed CLIP** pragmatic prior, **no EoT**).
- **`Full EoT-EFE`**: `lambda_epi=1.0, lambda_prag=1.0, use_eot=True, gamma_amb=50.0` (Full Phase 10 system).

All 9 runs were evaluated uniformly at completion using the **exact same 2-view EoT evaluator** (`jitter_views=1`, `gamma_amb=50.0`), an out-of-sample **5-view EoT spatial-jitter stress test** (`jitter_views=5`), uniform view-0 DINOv2/CLIP effective rank & KoLeo entropy, late revisit rate, CPPN complexity, and a **Kumar-exact Phase 8 `LayerizedCPPN` UFR audit** on the Top-3 diverse elites of every run (`9` elites per regime, `27` total).

### Core Findings (Orthogonal Causal Decomposition)

1. **BALD Epistemic Value (`Full` vs `Control A: No BALD`) is decisively responsible for preventing mode collapse and driving open-ended visual exploration (3/3 seeds):**
   - **DINOv2 archive eRank**: **105.19 ± 1.14** vs **50.53 ± 22.78** (**2.08×**, `+54.66`, **3/3 seeds**).
   - **CLIP archive eRank**: **57.44 ± 2.70** vs **24.35 ± 8.85** (**2.36×**, `+33.09`, **3/3 seeds**).
   - **Mean late revisit rate (gen ≥ 10)**: **0.0003 ± 0.0002** vs **0.2791 ± 0.2908** (**~955× lower**, **3/3 seeds**). Without BALD, Seed 137 suffered catastrophic mode collapse (`69.0%` revisit rate, DINOv2 eRank `20.4`, only `23` niches), and even non-collapsed seeds (42 & 256) revisited `7.2%–7.5%` vs `0.04%` with BALD.
   - **Spatial-jitter suppression**: 5-view stress `u_var` is **1.94× lower** (`6.92e-7` vs `1.34e-6`, **3/3 seeds**) and `LayerizedCPPN` UFR mid-sweep spatial jitter is **2.24× lower** (`0.0037 ± 0.0016` vs `0.0083 ± 0.0048`, 2/3 seeds).
   - **Honest trade-off**: Because `Control A` spends 100% of selection pressure hill-climbing `u_EoT`, it attains slightly higher raw Top-8 EoT margin (`+0.0335` vs `+0.0321`, Full wins 1/3 seeds) and final-population positive-margin fraction (`25.0%` vs `12.5%`, 0/3 seeds), as well as higher UFR `Min ID Retention` (`0.821` vs `0.740`, 0/3 seeds — largely a homogeneity artifact of low-contrast pink-white contour clones seen clearly on Seed 42).

2. **EoT Pragmatic Hardening (`Full` vs `Control B: No EoT`) is decisively responsible for shift-invariant semantic fidelity, eliminating false-positive single-view niches, and compact internal UFR representations (3/3 seeds):**
   - **Uniform 2-view EoT elite survival**: **100.0% ± 0.0%** vs **95.5% ± 1.5%** (**3/3 seeds**; `Control B` archives `~4.5%` single-view false-positive elites and loses `2` niches per seed on 3/3 seeds under a single 0.5 px shift).
   - **5-view EoT stress-test survival**: **99.3% ± 0.5%** vs **94.2% ± 2.4%** (**+5.0 pp**, **3/3 seeds**).
   - **Uniform archive quality**: Mean top-niche 2-view EoT margin **+0.0172 ± 0.0005** vs **+0.0152 ± 0.0012** (**+13.6%**, **3/3 seeds**); Top-8 mean 2-view EoT margin **+0.0321 ± 0.0010** vs **+0.0302 ± 0.0015** (**+6.4%**, **3/3 seeds**); 5-view stress mean margin **+0.0147 ± 0.0002** vs **+0.0121 ± 0.0007** (**+21.2%**, **3/3 seeds**).
   - **Sub-pixel margin drop (single-view → EoT)**: **2.36× smaller** under 2-view EoT (`0.00037` vs `0.00088`, **3/3 seeds**) and **1.90× smaller** under 5-view stress (`0.00069` vs `0.00132`, **3/3 seeds**).
   - **UFR internal novelty & compactness**: `Full EoT-EFE` achieves higher `LayerizedCPPN` novel latent map fraction (**29.0% ± 8.7%** vs **22.3% ± 8.6%**, **3/3 seeds**) and lower mid-sweep jitter (`0.0037 ± 0.0016` vs `0.0043 ± 0.0031`, 2/3 seeds) with noticeably leaner, non-bloated topologies (`12.1 ± 0.7` nodes / `23.0 ± 2.2` edges vs `17.3 ± 2.8` nodes / `30.7 ± 8.9` edges).
   - **Honest trade-off / tie**: EoT does **not** increase raw positive niche *count* at 200 gens (`36.7 ± 5.9` vs `37.3 ± 0.5` EoT-verified niches; Full wins Seed 42 `45 vs 37` and trails Seeds 137/256 `32 vs 38`, `33 vs 37`), and `Control B` has slightly higher CLIP archive eRank (`61.71` vs `57.44`, Full wins 1/3 seeds) while DINOv2 eRank (`105.19` vs `104.91`) and late revisit rate (`0.0003` vs `0.0003`) are virtually identical.

3. **Conclusion**: Neither component is redundant. **BALD** supplies the anti-collapse exploration engine (+108% DINOv2 eRank, +136% CLIP eRank, ~955× lower revisit rate, preventing stylistic clone collapse), while **EoT pragmatic hardening** supplies shift-invariant semantic quality (3/3-seed wins on uniform 2-view & 5-view EoT margins, 2.36× smaller sub-pixel margin drop, 100% EoT elite survival, and +6.7 pp UFR novel latent map fraction).

---

## 1. Complete 3-Seed (`[42, 137, 256]`) Quantitative Comparison

All values are **3-seed `mean ± std`** (`ddof=0`) over 200 generations (`9,600` evals/run), uniformly evaluated under the exact same 2-view EoT (`jitter_views=1, gamma_amb=50.0`) and 5-view EoT (`jitter_views=5, gamma_amb=50.0`) evaluators. Paired win counts indicate how many of the 3 matched seeds (`42, 137, 256`) `Full EoT-EFE` beat each control (direction-aware).

| Metric | Control A: No BALD (`λ_epi=0`, EoT) | Control B: No EoT (BALD, single-view) | **Full EoT-EFE** (`λ_epi=1`, EoT) | Full vs A (Wins) | Full vs B (Wins) |
|---|---:|---:|---:|:---:|:---:|
| **Uniform 2-View EoT Positive Niches (of 64)** | 35.3 ± 9.0 | **37.3 ± 0.5** | 36.7 ± 5.9 | 2/3 | 1/3 |
| Raw Internal Niches (before uniform EoT filter) | 35.3 ± 9.0 | 39.3 ± 0.5 | 36.7 ± 5.9 | 2/3 | 1/3 |
| **Uniform 2-View EoT Elite Survival Rate** | **100.0% ± 0.0%** | 95.5% ± 1.5% | **100.0% ± 0.0%** | 0/3 (3 ties) | **3/3** |
| **5-View EoT Stress Elite Survival Rate** | 99.1% ± 1.2% | 94.2% ± 2.4% | **99.3% ± 0.5%** | 1/3 (1 tie) | **3/3** |
| Archive Max 2-View EoT Margin | **+0.0443 ± 0.0008** | +0.0438 ± 0.0104 | +0.0441 ± 0.0043 | 1/3 | 2/3 |
| **Archive Mean Top-Niche 2-View EoT Margin** | **+0.0181 ± 0.0023** | +0.0152 ± 0.0012 | +0.0172 ± 0.0005 | 1/3 | **3/3** |
| **Top-8 Diverse Mean 2-View EoT Margin** | **+0.0335 ± 0.0035** | +0.0302 ± 0.0015 | +0.0321 ± 0.0010 | 1/3 | **3/3** |
| **5-View Stress Mean Archive EoT Margin** | **+0.0158 ± 0.0023** | +0.0121 ± 0.0007 | +0.0147 ± 0.0002 | 1/3 | **3/3** |
| **5-View Stress Top-8 Mean EoT Margin** | **+0.0330 ± 0.0037** | +0.0296 ± 0.0012 | +0.0317 ± 0.0011 | 1/3 | **3/3** |
| **Sub-Pixel Margin Drop (1-View → 2-View EoT) ↓** | **0.00013 ± 0.00007** | 0.00088 ± 0.00007 | 0.00037 ± 0.00007 | 0/3 | **3/3** |
| **Sub-Pixel Margin Drop (1-View → 5-View EoT) ↓** | **0.00045 ± 0.00019** | 0.00132 ± 0.00021 | 0.00069 ± 0.00014 | 0/3 | **3/3** |
| Archive Mean 2-View Phase Variance `u_var` ↓ | 1.61e-6 ± 1.41e-6 | 6.40e-7 ± 2.34e-7 | **5.83e-7 ± 1.71e-7** | 2/3 | 2/3 |
| Archive Mean 5-View Stress `u_var` ↓ | 1.34e-6 ± 7.51e-7 | 7.08e-7 ± 1.90e-7 | **6.92e-7 ± 2.52e-7** | **3/3** | 2/3 |
| **Final DINOv2 Archive eRank (2,400 winners)** | 50.53 ± 22.78 | 104.91 ± 0.55 | **105.19 ± 1.14** | **3/3** | 2/3 |
| **Final DINOv2 Archive KoLeo Entropy** | -3.624 ± 1.229 | **-0.566 ± 0.015** | -0.579 ± 0.050 | **3/3** | 1/3 |
| **Final CLIP Archive eRank (2,400 winners)** | 24.35 ± 8.85 | **61.71 ± 1.36** | 57.44 ± 2.70 | **3/3** | 1/3 |
| **Final CLIP Archive KoLeo Entropy** | -4.780 ± 1.595 | **-1.534 ± 0.024** | -1.575 ± 0.041 | **3/3** | 1/3 |
| Niche-Elites DINOv2 eRank (top-1/niche) | 21.78 ± 5.17 | 25.77 ± 0.59 | **25.81 ± 2.79** | 2/3 | 1/3 |
| Niche-Elites CLIP eRank (top-1/niche) | 19.25 ± 3.51 | **22.07 ± 0.42** | 21.29 ± 2.65 | 2/3 | 1/3 |
| **Mean Late Revisit Rate (gen ≥ 10) ↓** | 0.2791 ± 0.2908 | **0.0003 ± 0.0002** | **0.0003 ± 0.0002** | **3/3** | 1/3 (1 tie) |
| Final Population Mean Nodes / Edges / Depth | 15.9 / 33.6 / 6.2 | 17.3 / 30.7 / 6.4 | 12.1 / 23.0 / 4.6 | — | — |
| Wall Time per 200-Gen Run (s, CPU BF16) | 200.6 ± 35.7 | 194.8 ± 7.6 | **189.3 ± 16.7** | — | — |

### Per-Seed Breakdown (Showing Seed-137 Collapse of `Control A`)

| Regime | Seed | Raw → EoT Niches | Top-8 2v EoT Margin | 2v Margin Drop ↓ | DINOv2 eRank | CLIP eRank | Late Revisit ↓ | Mean Nodes / Conns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `control_a_no_bald` | 42 | 44 → 44 | +0.0352 | 0.00004 | 55.67 | 25.36 | 0.0750 | 12.2 / 22.7 |
| `control_a_no_bald` | 137 | 23 → 23 | +0.0286 | 0.00022 | **20.43** | **13.04** | **0.6904** | 23.4 / 57.4 |
| `control_a_no_bald` | 256 | 39 → 39 | +0.0366 | 0.00014 | 75.50 | 34.64 | 0.0719 | 12.2 / 20.8 |
| `control_b_no_eot` | 42 | 39 → 37 | +0.0314 | 0.00080 | 105.10 | 60.17 | 0.0000 | 19.5 / 38.9 |
| `control_b_no_eot` | 137 | 40 → 38 | +0.0281 | 0.00087 | 104.17 | 63.49 | 0.0004 | 13.3 / 18.4 |
| `control_b_no_eot` | 256 | 39 → 37 | +0.0310 | 0.00097 | 105.47 | 61.49 | 0.0004 | 19.1 / 34.9 |
| `full_eot_efe` | 42 | 45 → 45 | +0.0332 | 0.00035 | 106.80 | 60.84 | 0.0004 | 12.8 / 22.8 |
| `full_eot_efe` | 137 | 32 → 32 | +0.0308 | 0.00047 | 104.32 | 57.22 | 0.0000 | 11.1 / 20.5 |
| `full_eot_efe` | 256 | 33 → 33 | +0.0324 | 0.00030 | 104.46 | 54.24 | 0.0004 | 12.5 / 25.8 |

---

## 2. Kumar-Exact `LayerizedCPPN` UFR Audit (Top-3 Diverse Elites × 3 Seeds = 9 Elites / Regime)

Every audited genome (`27` total) ported losslessly to `LayerizedCPPN` (`max_abs_diff <= 2.66e-5` across all 27 elites; `<= 3.52e-6` across all 9 `Full EoT-EFE` elites) and was evaluated with 16 basis-agnostic layer-column sweeps (`[-1.5, +1.5]`, 17 steps, DINOv2 ViT-S/14 CPU BF16):

| UFR Metric (Mean ± Std across 9 Elites / Regime) | Control A: No BALD | Control B: No EoT | **Full EoT-EFE** | Full vs A (Per-Run Wins) | Full vs B (Per-Run Wins) |
|---|---:|---:|---:|:---:|:---:|
| Layerize Max Abs Diff (worst of 9) ↓ | `2.66e-5` | `9.24e-6` | **`3.52e-6`** | — | — |
| Audited Elite Topology (`Nodes / Conns / Depth`) | `15.8 / 33.0 / 6.1` | `14.0 / 24.9 / 5.8` | **`12.7 / 21.9 / 5.0`** | — | — |
| **Novel Latent Map Fraction (`|ρ| ≤ 0.98`) ↑** | 27.8% ± 11.6% | 22.3% ± 8.6% | **29.0% ± 8.7%** | 2/3 | **3/3** |
| Raw / PCA Hidden Symmetry Energy `L_sym` | 1.307 / 1.282 | 1.219 / 1.154 | 1.278 / 1.374 | — | — |
| Active Col-Sweep Straightness ↑ | **0.218 ± 0.081** | 0.179 ± 0.029 | 0.191 ± 0.051 | 2/3 | 1/3 |
| **Active Mid-Sweep Spatial Jitter ↓** | 0.0083 ± 0.0048 | 0.0043 ± 0.0031 | **0.0037 ± 0.0016** | 2/3 | 2/3 |
| Min Identity Retention (DINOv2 cos) ↑ | **0.821 ± 0.052** | 0.735 ± 0.054 | 0.740 ± 0.069 | 0/3 | 2/3 |

**UFR interpretation**:
- `Full EoT-EFE` achieves the **lowest mid-sweep spatial jitter** (`0.0037 ± 0.0016`, `2.24×` cleaner than `Control A` and `2×` tighter variance than `Control B`), the **highest novel latent map fraction** (`29.0%`, beating `Control B` on `3/3` seeds), and the **cleanest lossless layerization** (`<= 3.52e-6`) with compact, non-bloated CPPN topologies (`12.7` nodes / `21.9` edges).
- `Control A`'s higher `Min ID Retention` (`0.821` vs `0.740`) reflects its tendency to evolve low-contrast homogeneous white/pink contour lineages (where single-column perturbations move the global DINOv2 embedding less), at the cost of `2.24×` higher spatial jitter (`0.0083`) and severe mode collapse.

---

## 3. Honest Visual Inspection of Figures

Both publication figures were visually inspected directly:
- **Ablation Curves**: [phase10_ablation_curves.png](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_ablation/phase10_ablation_curves.png)
  - Panel A shows overlapping niche-count growth across regimes (`~35–37` EoT-verified niches), with `Control A` showing wide cross-seed variance from Seed 137's collapse and `Control B` dropping below its raw curve when evaluated under uniform EoT markers.
  - Panel B delivers the starkest quantitative separation in the study: both BALD regimes (`Control B` and `Full`) climb smoothly to `~105` DINOv2 eRank and `~57–62` CLIP eRank with tight cross-seed bands, while `Control A (No BALD)` plateaus near `50.5` DINOv2 eRank and `24.3` CLIP eRank.
  - Panel C shows `Control A`'s revisit rate jumping immediately to `~0.25–0.37` (mean `0.279`), while both BALD regimes sit flat on the zero axis (`0.0003`).
  - Panel D clearly visualizes `Full EoT-EFE`'s superior mid-sweep jitter (`0.37 × 10^-2` vs `0.43` and `0.83`) and novel latent map fraction (`0.29` vs `0.22` and `0.28`), alongside `Control A`'s higher `Min ID Retention` (`0.82` vs `0.74`).

- **Seed 42 Top-8 `256×256` Elite Comparison**: [phase10_ablation_showcases_seed42.png](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_ablation/phase10_ablation_showcases_seed42.png)
  - **Row 1 — `Control A (No BALD)`** (`44` EoT niches, DINOv2 eRank `55.7`, Rev `0.075`): **Severe visual/stylistic mode collapse.** Six of the Top-8 elites (`#1 heart`, `#3 human face`, `#4 apple`, `#5 robot face`, `#7 strawberry`, `#8 fox face`) belong to the **exact same washed-out white-background / pale-pink thin-contour visual lineage**, with rainbow moiré banding on `#1 heart` and `#5 robot face`. Without BALD, the 64-concept archive is forced to label slight mutations of one narrow stylistic basin across multiple concept slots.
  - **Row 2 — `Control B (No EoT)`** (`37` EoT niches, DINOv2 eRank `105.1`, Rev `0.000`): **High visual palette diversity** (thanks to BALD), spanning orange/grey, crimson, olive-green, peach, and maroon/black, **but weaker figure-ground recognizability and softer/noisier pareidolia** (`#2 guitar` is a blurry diagonal smear; `#4 robot face` is a plain red blob; `#5 alien face` and `#6 human face` are near-identical horizontal stripe bands; `#3 heart` exhibits brittle thin red contour crackle). Roughly `2–3/8` (`#1 eye`, `#8 sword`, `#7 moon`) are cleanly suggestive forms.
  - **Row 3 — `Full EoT-EFE`** (`45` EoT niches, DINOv2 eRank `106.8`, Rev `0.000`): **Clearly the best balance of cross-niche visual diversity and crisp stylized recognizability.** Every single tile occupies a distinct color/geometry family, with **~5/8 genuinely recognizable stylized forms** (`#1 frog` cartoon face with two domed eyes + mouth ridge, `#5 eye` crisp blue-green almond eye with pupil, `#6 mask` bold golden-yellow twin-eye tribal mask, `#7 pumpkin` glowing orange-on-black jack-o'-lantern silhouette, `#8 robot face` minimalist face with oval eye & smile), **2/8** evocative silhouettes (`#3 bat`, `#4 sword`), and **1/8** abstract CLIP contour (`#2 moon`).

---

## 4. Reproducibility & Artifacts

- **Observer changes**: [semantic_efe.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/src/efe_picbreeder/observer/semantic_efe.py) (`lambda_epi: float = 1.0`, `use_eot: bool = True`, defaults unchanged & backwards-compatible `state_dict`/`load_state_dict`).
- **Unit tests**: [test_branching_efe.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/tests/test_branching_efe.py) (3 new ablation-mode tests; full `pytest -v` passes **94/94** in 61.98s).
- **Ablation runner**: [run_phase10_ablation.py](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/scripts/run_phase10_ablation.py) (`--resume` supported).
- **Data & figures**:
  - [summary.json](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_ablation/summary.json)
  - [summary.csv](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_ablation/summary.csv)
  - [phase10_ablation_curves.png](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_ablation/phase10_ablation_curves.png)
  - [phase10_ablation_showcases_seed42.png](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_ablation/phase10_ablation_showcases_seed42.png)
