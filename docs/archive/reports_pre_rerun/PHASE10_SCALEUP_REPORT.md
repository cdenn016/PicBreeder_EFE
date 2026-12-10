# Phase 10B CPU Scale-Up Report: 120-Gen vs. 500-Gen EoT-Hardened Semantic EFE + Multi-Niche Branching

## Executive Summary

Scaling Phase 10's **EoT-Hardened Semantic EFE + Multi-Niche Picbreeder Branching Archive** from **120 generations** (`5,760` evaluations) to **500 generations** (`24,000` evaluations) on CPU (**Zen 5 AVX-512 BF16**, `outputs/phase10_branching_500/`) completed in **484.9 s (~8.1 min)** — under **1.0 s/generation** on average.

Deeper evolution drove substantial gains across every quantitative axis:
- **Concept niche discovery** jumped from **30/64 → 53/64** (+76.7%, discovering 23 new concrete niches after generation 120) with **79 → 157** archive elites and **69 → 297** Picbreeder-style branch injections.
- **Peak & mean archive objectness margins** improved substantially: archive max EoT margin rose from **+0.0366 → +0.0451** (+23.3%), archive mean top-niche margin rose from **+0.0146 → +0.0224** (+53.2%), and positive-margin winner rate increased from **18.9% → 23.5%**.
- **Open-ended diversity held without collapse**: DINOv2 archive eRank grew from **98.15 → 113.19**, CLIP archive eRank grew from **56.87 → 63.52**, and mean late revisit rate stayed near zero (**0.0020**).
- **CPPN-NEAT complexification accelerated** in late generations: population mean topology grew from **12.3 nodes / 18.9 edges / depth 3.77** at gen 120 to **19.6 nodes / 49.1 edges / depth 9.75** at gen 499.
- **Phase 8 `LayerizedCPPN` UFR audits** of the top-3 diverse multi-part elites (`eye`, `pumpkin`, `frog`) confirm exact lossless porting (`max_abs_diff <= 1.31e-6`), compact novel latent maps (`21.4% ± 3.6%`), ultra-low mid-sweep spatial jitter (`0.0035 ± 0.0014`), and high identity retention (`0.686 ± 0.068`) across `±1.5` layer-column sweeps.
- **Honest visual verdict**: Roughly **6–7 of the Top-12 elites** are genuinely recognizable stylized or multi-part forms (`eye`, `guitar`, `apple`, `bell`, `robot face`, `mask`, and soft cartoon `frog`), **2–3** are evocative pareidolia (`pumpkin`, `human face`, and `leaf` in the 16-tile showcase), and **3** remain abstract/color-texture CLIP matches (`moon`, `bat`, `sword`; plus `bee`, `heart`, `strawberry` in tiles 13–16).

---

## 1. Quantitative Comparison: 120-Gen vs. 500-Gen

| Metric | 120-Gen (`phase10_branching`) | 500-Gen (`phase10_branching_500`) | Delta |
|---|---:|---:|---:|
| Generations / Evaluations | 120 / 5,760 | 500 / 24,000 | 4.17× |
| Total Wall Time (CPU BF16) | 153.3 s | 484.9 s (8.1 min) | 3.16× (0.97 s/gen) |
| Distinct Positive Niches (of 64) | 30 | **53** | **+23 (+76.7%)** |
| Total Niche Elites Archived | 79 | **157** | **+78 (+98.7%)** |
| Branch Injections Performed | 69 | **297** | +228 |
| Archive Max EoT Margin | +0.0366 | **+0.0451** | **+0.0085 (+23.3%)** |
| Archive Mean Top-Niche Margin | +0.0146 | **+0.0224** | **+0.0078 (+53.2%)** |
| Winner Max EoT Margin | +0.0333 | **+0.0440** | +0.0107 |
| Winner Mean EoT Margin | -0.0125 | **-0.0104** | +0.0021 |
| Winner Positive-Margin Fraction | 18.9% | **23.5%** | +4.6 pp |
| Final DINOv2 Archive eRank | 98.15 | **113.19** | **+15.04** |
| Final DINOv2 Archive KoLeo | -0.519 | -0.706 | -0.187 (denser 6,000-pt archive) |
| Final CLIP Archive eRank | 56.87 | **63.52** | **+6.65** |
| Final CLIP Archive KoLeo | -1.503 | -1.640 | -0.136 |
| Mean Late Revisit Rate (gap ≥ 10) | 0.0015 | **0.0020** | +0.0005 (near-zero) |
| Final Mean / Max Nodes | 12.27 / 14 | **19.63 / 21** | +7.35 / +7 |
| Final Mean / Max Enabled Edges | 18.85 / 22 | **49.06 / 53** | +30.21 / +31 |
| Final Mean Depth | 3.77 | **9.75** | +5.98 |

---

## 2. 500-Generation Scaling Trajectory

| Gen | Niches | Archive Elites | DINOv2 eRank | CLIP eRank | Revisit Rate | Mean Nodes | Mean Conns | Mean Depth |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 7.87 | 8.57 | 0.00 | 9.0 | 14.0 | 2.00 |
| 50 | 21 | 51 | 84.68 | 49.16 | 0.00 | 12.9 | 21.6 | 4.35 |
| 119 | 40 | 101 | 99.98 | 56.34 | 0.00 | 12.7 | 18.2 | 4.13 |
| 200 | 45 | 124 | 106.95 | 60.91 | 0.00 | 13.0 | 22.2 | 4.19 |
| 300 | 48 | 138 | 109.12 | 61.75 | 0.00 | 14.5 | 26.5 | 4.63 |
| 400 | 51 | 150 | 111.56 | 63.14 | 0.00 | 14.4 | 28.7 | 5.50 |
| 499 | 53 | 157 | 113.19 | 63.52 | 0.00 | 19.6 | 49.1 | 9.75 |

**23 new concept niches discovered beyond the 120-gen run**: `airplane`, `car`, `crab`, `dragon`, `dragonfly`, `elephant`, `fish`, `flower`, `fox face`, `jellyfish`, `key`, `ladybug`, `mask`, `mushroom`, `owl`, `rocket`, `sailboat`, `shark`, `skull`, `spaceship`, `spider`, `starfish`, `violin`.

Notably, many of the highest-margin elites were discovered deep in the run — e.g., `#1 eye` at **gen 443**, `#2 pumpkin` at **gen 286**, `#8 bell` at **gen 426**, `#9 robot face` at **gen 491**, and `#11 human face` at **gen 446** — demonstrating that continued branching and complexification kept improving peak semantic quality well past generation 400.

---

## 3. Phase 8 `LayerizedCPPN` UFR Audit (Top-3 Diverse Multi-Part Elites)

Audited via `audit_genome_kumar_ufr` (`extract_layer_maps_and_pca` + `run_layer_column_sweeps`, 16 random basis-agnostic layer-column sweeps across `[-1.5, +1.5]`, `DINOv2 ViT-S/14` CPU BF16):

| Rank & Concept | Gen | EoT Margin | Topology (`N / E / D`) | Layerize `max_diff` | Novel Latent Maps | Raw / PCA Hidden Sym `L_sym` | Output Sym `L_sym` | Active Col-Sweep Straightness | Mid-Sweep Jitter | Min ID Retention |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **#1 `eye`** | 443 | +0.0451 | `15 / 30 / 5` (5 layers, 35 hidden) | `7.15e-07` | 7/35 (20.0%) | 0.5564 / 0.6989 | 0.9736 | 0.1744 (16/16) | **0.0047** | 0.6804 |
| **#2 `pumpkin`** | 286 | +0.0440 | `13 / 28 / 5` (5 layers, 28 hidden) | `1.31e-06` | 5/28 (17.9%) | 0.8338 / 1.0125 | 0.6901 | 0.1829 (16/16) | **0.0042** | 0.7727 |
| **#3 `frog`** | 68 | +0.0429 | `12 / 22 / 4` (4 layers, 19 hidden) | `5.36e-07` | 5/19 (26.3%) | 0.6777 / 0.8635 | **0.0533** | 0.0992 (16/16) | **0.0015** | 0.6061 |
| **Top-3 Mean ± Std** | — | +0.0440 | `13.3 / 26.7 / 4.7` | `< 1.4e-06` | **21.4% ± 3.6%** | 0.689 / 0.858 | 0.572 ± 0.385 | **0.152 ± 0.038** | **0.0035 ± 0.0014** | **0.686 ± 0.068** |

### Key UFR Findings
1. **Exact lossless layerization**: All three complexified genomes port to `LayerizedCPPN` with `max_abs_diff <= 1.31e-6`.
2. **Compact, non-bloated internal representations**: Only `5–7` unique latent feature maps (`17.9%–26.3%` of dense layerized neurons) drive each multi-part image, reflecting NEAT's sparse skip-connected DAG structure rather than dense entangled spaghetti.
3. **Smooth, identity-preserving weight articulation**: Mid-sweep spatial jitter is extremely low (`0.0015–0.0047`) and minimum DINOv2 identity retention stays high (`60.6%–77.3%`) across full `±1.5` sweeps, confirming coherent weight-space articulation.
4. **Top-4 most sensitive articulation weights for `#1 eye`** (visualized in `outputs/phase10_branching_500/top_elite_articulation.gif`):
   - `W1`: `n8 -> n6 (sin)`, `w0 = +1.055`, sensitivity RMSE `0.303`
   - `W2`: `n7 -> n6 (sin)`, `w0 = -1.998`, sensitivity RMSE `0.301`
   - `W3`: `n33 -> n1508 (abs)`, `w0 = -0.696`, sensitivity RMSE `0.258`
   - `W4`: `n2 -> n65 (cos)`, `w0 = -1.212`, sensitivity RMSE `0.237`

---

## 4. Honest Visual Assessment (`branching_showcase_512.png` & `top12_multipart_512.png`)

Direct visual inspection of both `512×512` posters reveals a genuine leap over earlier phases in stylized multi-part form, alongside clear remaining limitations of CLIP-guided CPPN evolution:

### Clearly Recognizable Stylized / Multi-Part Forms (7 of Top 12)
- **`#1 eye` (`+0.0451`, gen 443, `15N/30E/D5`)**: Unmistakable almond-shaped eye with dark outline, red-pink iris, dark crescent pupil, and horizontal eyelid folds above and below. Best single result in the archive.
- **`#5 guitar` (`+0.0387`, gen 227, `13N/29E/D5`)**: Clearly multi-part — figure-8 acoustic body, centered dark sound hole, and a curved neck extending upward on a warm terracotta background.
- **`#7 apple` (`+0.0335`, gen 260, `13N/27E/D5`)**: Recognizable stylized fruit/apple cross-section with red body, green upper dimple/crown contour, and circular core highlight.
- **`#8 bell` (`+0.0334`, gen 426, `13N/29E/D5`)**: Clear hanging vertical cord at top, golden circular bell shell, and central vertical clapper/slit — reads immediately as a stylized jingle bell or ornament.
- **`#9 robot face` (`+0.0315`, gen 491, `14N/33E/D6`)**: Genuine Picbreeder-style multi-part mechanical/alien face with metallic olive-grey visor bands, centered nose ring, wide-set eyes, and curved lower jaw/grin.
- **`#12 mask` (`+0.0298`, gen 71, `13N/26E/D5`)**: Tilted golden masquerade/eye mask with two distinct dark eye openings and a continuous contoured rim.
- **`#3 frog` (`+0.0429`, gen 68, `12N/22E/D4`)**: Soft/blurry but clearly legible cartoon frog face — green palette, bilaterally symmetric upper eye hollows (`output_sym = 0.0533`), and wide undulating frog mouth.

### Borderline / Evocative Pareidolia (2 of Top 12 + 1 in Showcase 13–16)
- **`#2 pumpkin` (`+0.0440`, gen 286, `13N/28E/D5`)**: Glowing orange jack-o'-lantern smile and flanking spots on a black field. Strongly evokes a dark Halloween lantern smile, but lacks a closed pumpkin body or stem.
- **`#11 human face` (`+0.0311`, gen 446, `14N/32E/D5`)**: Clearly a sibling branch of the `#9 robot face` lineage (bronze banding, central nose ring, bottom smile curve) — reads as a stylized cartoon/tribal face rather than a realistic human face.
- **`#15 leaf` (`+0.028`, gen 217, `13N/30E`, in `branching_showcase_512.png`)**: Green trefoil/sprout on a vertical stem against orange — moderately recognizable stylized sprout/leaf.

### Abstract / Color-Texture CLIP Exploits (3 of Top 12 + 3 in Showcase 13–16)
- **`#4 moon` (`+0.0407`)**: Smooth yellow-gold undulating contour; lunar color palette but no recognizable moon/crescent silhouette.
- **`#6 bat` (`+0.0379`)**: Dark scalloped diagonal shadow edge; vaguely wing-like, lacks bilateral body/ears.
- **`#10 sword` (`+0.0315`)**: Single vertical metallic-grey seam on a smooth grey gradient; metallic texture triggers CLIP "sword" without a hilt, crossguard, or tip.
- **Tiles 13, 14, 16 (`bee`, `heart`, `strawberry`)**: `bee` (`19N/47E` at gen 496) is a blurry yellow-and-black bokeh blob — proving that high CPPN node/edge count alone does not guarantee crisp form; `heart` is a smooth pink concentric gradient; `strawberry` is a pink swirl.

### Diagnostic Takeaway
500 generations of CPU BF16 branching evolution clearly pushes autonomous Semantic EFE into **genuine multi-part stylized Picbreeder territory** (`eye`, `guitar`, `bell`, `apple`, `robot face`, `mask`) with clean, low-jitter UFR weight spaces. The remaining gap to crisp human-curated Picbreeder figures is **not compute** (500 gens took only 8.1 min on CPU) and **not diversity collapse** (53/64 niches, 0.002 revisit rate), but **CLIP low-frequency color/texture shortcuts** (e.g., yellow-black blur scoring high on `bee`, metallic gradient scoring high on `sword`). Stronger silhouette/edge-sharpness grounding or multi-scale DINOv2-patch / SAM-style foreground-figure priors would directly close that remaining gap.

---

## 5. Generated Artifacts

- Analysis script: `scripts/analyze_branching_500.py`
- Structured metrics & UFR audit JSON: `outputs/phase10_branching_500/analysis_500.json`
- 500-gen run summary: `outputs/phase10_branching_500/summary.json`
- 16-tile `512×512` Branching Showcase: `outputs/phase10_branching_500/branching_showcase_512.png`
- Top-12 `512×512` Multi-Part Showcase Poster: `outputs/phase10_branching_500/top12_multipart_512.png`
- Top-1 (`eye`) `256×256` 2×2 Animated Weight-Articulation GIF: `outputs/phase10_branching_500/top_elite_articulation.gif`
