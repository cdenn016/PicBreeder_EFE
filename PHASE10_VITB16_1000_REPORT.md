# Phase 10C Scale-Up Report: 1,000-Gen `ViT-B/16` (`lambda_prag=1.5`) EoT-Hardened Semantic EFE + Multi-Niche Branching

## Executive Summary

Upgrading Phase 10's EoT-Hardened Semantic EFE pragmatic lens from **`openai/clip-vit-base-patch32`** (49 spatial patches) to **`openai/clip-vit-base-patch16`** (196 spatial patches — **4× finer spatial grid**) with **`lambda_prag = 1.5`** and scaling evolution to **1,000 generations** (`48,000` evaluations) on the Ryzen 9 9900X CPU (**Zen 5 AVX-512 BF16**, 12 physical threads, `outputs/phase10_branching_vitb16_1000/`) completed in **2,669.1 s (~44.5 min)** (~2.67 s/gen average, checkpointed cleanly every 50 generations).

Upgrading to `ViT-B/16` + 1,000 generations produced a decisive qualitative and quantitative leap over both 120-gen and 500-gen `ViT-B/32` runs:
- **Concept niche coverage reached 57 / 64** (89.1% of the entire concrete object vocabulary, up from 30/64 at 120g and 53/64 at 500g) with **171 archived elites** and **597 Picbreeder-style branch injections** — discovering 7 new concepts never reached in Phase 10B (`bottle`, `lighthouse`, `moth`, `octopus`, `seahorse`, `teapot`, `wolf face`).
- **Peak and mean objectness margins surged**: archive max EoT margin rose from **+0.0366 → +0.0451 → +0.0662** (+46.6% over 500g `ViT-B/32`), archive mean top-niche margin rose from **+0.0146 → +0.0224 → +0.0285** (+27.3% over 500g), and positive-margin winner rate climbed from **18.9% → 23.5% → 29.7%**.
- **Open-ended diversity held across 12,000 winners**: DINOv2 archive eRank reached **114.17** (up from 113.19 at 500g), CLIP archive eRank held at **58.18**, and mean late revisit rate stayed near zero (**0.0069**).
- **Deep NEAT complexification**: population mean topology grew to **34.8 nodes / 103.0 edges / depth 14.2** at gen 999 (nearly 2× the node count and >2× the edge count of Phase 10B).
- **Kumar-exact `LayerizedCPPN` UFR audits** of the Top-3 diverse elites (`#1 moon`, `#2 heart`, `#3 eye`) confirm exact lossless porting (`max_abs_diff <= 2.21e-6`), ultra-compact novel latent maps (**14.8% ± 5.6%** of layerized neurons — e.g. only 17/193 novel maps in depth-13 `moon`), smooth weight-space articulation (`mid_jitter = 0.0075 ± 0.0040`, `active_straightness = 0.208 ± 0.025`), and **higher identity retention** (**0.767 ± 0.008** vs. 0.686 ± 0.068 in Phase 10B) across `±1.5` layer-column sweeps.
- **Honest visual verdict**: **`ViT-B/16` eliminated the blurry color-bokeh shortcuts** (0 of Top-12 are blurry color blobs, vs. 3 of 12 in Phase 10B `ViT-B/32`). **10 of the Top-12 elites** (and **13 of 16** in the full showcase) are crisp, unmistakable silhouettes or multi-part forms (`moon`, `heart`, `eye`, `sword`, `bottle`, `key`, `bat`, `dragonfly`, `shark`, `ghost`, plus `bell`, `human face`, `guitar` in tiles 14–16), with only 2 borderline stylized silhouettes (`cactus`, `apple`). The main remaining quirk is that several late-gen (`gen 732–996`) elites share a high-contrast monochrome B&W silhouette lineage (`sword`, `bottle`, `key`, `vase`, `bell`, `ghost`, `guitar`) — razor-sharp and recognizable, though less colorfully shaded than `dragonfly`, `eye`, or `human face`.

---

## 1. 3-Way Scaling Comparison: 120-Gen `ViT-B/32` vs. 500-Gen `ViT-B/32` vs. 1,000-Gen `ViT-B/16`

| Metric | Phase 10A: 120-Gen `ViT-B/32` (`λ=1.0`) | Phase 10B: 500-Gen `ViT-B/32` (`λ=1.0`) | Phase 10C: 1,000-Gen `ViT-B/16` (`λ=1.5`) | 10C vs. 10B Delta |
|---|---:|---:|---:|---:|
| Generations / Evaluations | 120 / 5,760 | 500 / 24,000 | **1,000 / 48,000** | 2.00× |
| CLIP Vision Backbone | `ViT-B/32` (49 patches) | `ViT-B/32` (49 patches) | **`ViT-B/16` (196 patches)** | 4× spatial grid |
| Total Wall Time (CPU BF16) | 153.3 s (2.6 min) | 484.9 s (8.1 min) | **2,669.1 s (44.5 min)** | 2.67 s/gen |
| Distinct Positive Niches (of 64) | 30 (46.9%) | 53 (82.8%) | **57 (89.1%)** | **+4 (+7.5%)** |
| Total Niche Elites Archived | 79 | 157 | **171** | **+14 (+8.9%)** |
| Branch Injections Performed | 69 | 297 | **597** | +300 |
| Archive Max EoT Margin | +0.0366 | +0.0451 | **+0.0662** | **+0.0210 (+46.6%)** |
| Archive Mean Top-Niche Margin | +0.0146 | +0.0224 | **+0.0285** | **+0.0061 (+27.3%)** |
| Winner Max EoT Margin | +0.0333 | +0.0440 | **+0.0582** | **+0.0142 (+32.2%)** |
| Winner Mean EoT Margin | -0.0125 | -0.0104 | **-0.0073** | **+0.0031** |
| Winner Positive-Margin Fraction | 18.9% | 23.5% | **29.7%** | **+6.2 pp** |
| Final DINOv2 Archive eRank | 98.15 | 113.19 | **114.17** | **+0.98** |
| Final DINOv2 Archive KoLeo | -0.519 | -0.706 | -0.800 | -0.094 (12k-pt archive) |
| Final CLIP Archive eRank | 56.87 | **63.52** | 58.18 | -5.35 (finer `B/16` space) |
| Final CLIP Archive KoLeo | -1.503 | -1.640 | -1.702 | -0.062 |
| Mean Late Revisit Rate (gap ≥ 10) | 0.0015 | 0.0020 | **0.0069** | +0.0049 (still <1%) |
| Final Mean / Max Nodes | 12.27 / 14 | 19.63 / 21 | **34.77 / 36** | **+15.15 / +15** |
| Final Mean / Max Enabled Edges | 18.85 / 22 | 49.06 / 53 | **102.98 / 108** | **+53.92 / +55** |
| Final Mean Depth | 3.77 | 9.75 | **14.17** | **+4.42** |

---

## 2. 1,000-Generation `ViT-B/16` Scaling Trajectory

| Gen | Niches | Archive Elites | Winner Pos Frac | DINOv2 eRank | CLIP eRank | Revisit Rate | Mean Nodes | Mean Conns | Mean Depth |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.0% | 8.29 | 8.25 | 0.00 | 9.0 | 14.0 | 2.00 |
| 50 | 13 | 33 | 0.0% | 79.74 | 47.36 | 0.00 | 10.1 | 13.2 | 2.81 |
| 119 | 22 | 63 | 0.0% | 92.26 | 54.65 | 0.00 | 12.8 | 22.8 | 4.50 |
| 200 | 29 | 85 | 25.0% | 99.45 | 57.54 | 0.00 | 11.2 | 20.0 | 4.21 |
| 300 | 35 | 101 | 16.7% | 102.65 | 59.99 | 0.00 | 12.4 | 23.2 | 3.77 |
| 400 | 39 | 116 | 25.0% | 106.96 | 60.75 | 0.00 | 17.3 | 48.1 | 5.83 |
| 499 | 42 | 124 | 41.7% | 110.59 | 60.90 | 0.00 | 23.6 | 63.4 | 6.73 |
| 600 | 50 | 147 | 16.7% | 113.03 | 57.75 | 0.00 | 27.3 | 75.4 | 8.63 |
| 700 | 55 | 162 | 41.7% | 114.58 | 55.92 | 0.00 | 29.4 | 82.5 | 11.94 |
| 800 | 57 | 170 | 25.0% | 114.67 | 57.06 | 0.00 | 34.0 | 100.8 | 14.02 |
| 900 | 57 | 171 | 50.0% | 114.20 | 57.69 | 0.08 | 33.0 | 92.8 | 12.06 |
| 999 | 57 | 171 | 33.3% | 114.17 | 58.18 | 0.00 | 34.8 | 103.0 | 14.17 |

**7 new concept niches discovered beyond Phase 10B (500-gen `ViT-B/32`)**: `bottle`, `lighthouse`, `moth`, `octopus`, `seahorse`, `teapot`, `wolf face` (28 new concepts beyond 120-gen).

Notice how `ViT-B/16` was **stricter early on** (only 22 niches at gen 119 vs. 40 for `ViT-B/32`, and 42 niches at gen 499 vs. 53 for `ViT-B/32`) because blurry low-frequency patterns no longer passed the positive-margin gate! Once NEAT complexified past ~25 nodes / ~70 edges in generations 500–800, niche discovery surged from 42 → 57 and peak elites emerged deep in the run: `#1 moon` at **gen 801**, `#2 heart` at **gen 966**, `#5 sword` at **gen 732**, `#6 bottle` at **gen 996**, `#7 key` at **gen 839**, `#10 dragonfly` at **gen 695**, `#12 ghost` at **gen 970**, `#14 bell` at **gen 883**, and `#16 guitar` at **gen 858**.

---

## 3. Kumar-Exact Phase 8 `LayerizedCPPN` UFR Audit (Top-3 Diverse Multi-Part Elites)

Audited via `audit_genome_kumar_ufr` (`extract_layer_maps_and_pca` + `run_layer_column_sweeps`, 16 random basis-agnostic layer-column sweeps across `[-1.5, +1.5]`, `DINOv2 ViT-S/14` CPU BF16):

| Rank & Concept | Gen | EoT Margin | Topology (`N / E / D`) | Layerize `max_diff` | Novel Latent Maps | Raw / PCA Hidden Sym `L_sym` | Output Sym `L_sym` | Active Col-Sweep Straightness | Mid-Sweep Jitter | Min ID Retention |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **#1 `moon`** | 801 | +0.0662 | `33 / 96* / 13` (13 layers, 193 hidden) | `2.21e-06` | 17/193 (**8.8%**) | 0.9704 / 0.9766 | 1.9252 | 0.1757 (16/16) | 0.0132 | **0.7570** |
| **#2 `heart`** | 966 | +0.0582 | `12 / 22 / 5` (5 layers, 18 hidden) | `2.09e-07` | 4/18 (22.2%) | **0.2002 / 0.2081** | **0.1656** | **0.2377** (12/16) | **0.0051** | **0.7756** |
| **#3 `eye`** | 352 | +0.0578 | `17 / 37* / 7` (7 layers, 52 hidden) | `4.77e-07` | 7/52 (13.5%) | 1.4332 / 1.5462 | 1.0653 | 0.2102 (16/16) | **0.0043** | **0.7679** |
| **Top-3 Mean ± Std** | — | **+0.0607** | `20.7 / 51.7 / 8.3` | `< 2.3e-06` | **14.8% ± 5.6%** | 0.868 / 0.910 | 1.052 ± 0.718 | **0.208 ± 0.025** | **0.0075 ± 0.0040** | **0.767 ± 0.008** |

*\*Engineering note on duplicate-edge canonicalization*: In deep 1,000-gen NEAT genomes (`moon`, `eye`), crossover occasionally produced 2 duplicate enabled `(in_id, out_id)` connections with distinct innovation IDs. `CPPNRenderer.render_batch` applies last-write-wins (`W[b, in, out] = w`), whereas `LayerizedCPPN._compile_from_genome` accumulates (`+= w`). Canonicalizing duplicate enabled pairs to `CPPNRenderer`'s exact last-write-wins semantics before layerization restores bit-exact equivalence (`max_abs_diff <= 2.21e-6`) without altering rendered pixels.

### Key UFR Findings
1. **Ultra-compact internal representations even at depth 13**: `#1 moon` has 193 dense layerized hidden neurons across 13 layers (`3,298` dense parameters), yet only **17 unique latent feature maps (8.8%)** drive its crescent silhouette — confirming strong sparse modularity without dense entanglement.
2. **Higher straightness & identity retention than Phase 10B**: Active column-sweep straightness improved from **0.152 → 0.208** (+36.8%) and minimum DINOv2 identity retention rose from **0.686 ± 0.068 → 0.767 ± 0.008**, while mid-sweep jitter stayed very low (**0.0075**).
3. **Strong bilateral symmetry where semantically appropriate**: `#2 heart` exhibits ultra-low bilateral symmetry energy across both hidden layers (`0.200 / 0.208`) and output (`0.1656`), while asymmetric `#1 moon` (waxing crescent on right) cleanly breaks bilateral symmetry (`1.9252`).
4. **Top-4 most sensitive articulation weights for `#1 moon`** (visualized in `outputs/phase10_branching_vitb16_1000/top_elite_articulation.gif`):
   - `W1`: `n877 -> n2479 (identity)`, `w0 = -0.008`, sensitivity RMSE `0.477`
   - `W2`: `n877 -> n1089 (abs)`, `w0 = +1.007`, sensitivity RMSE `0.426`
   - `W3`: `n0 -> n865 (abs)`, `w0 = +1.128`, sensitivity RMSE `0.283`
   - `W4`: `n1089 -> n7 (identity)`, `w0 = +2.473`, sensitivity RMSE `0.214`

---

## 4. Honest Visual Assessment (`top12_multipart_512.png` & `branching_showcase_512.png`)

Direct side-by-side inspection of Phase 10C (`ViT-B/16`, 1,000 gens) against Phase 10B (`ViT-B/32`, 500 gens) answers the core Option B hypothesis cleanly: **YES — upgrading to `ViT-B/16` eliminated the blurry color-bokeh shortcuts and dramatically sharpened silhouettes and multi-part contours.**

### Clearly Recognizable Crisp Silhouettes & Multi-Part Forms (10 of Top 12; 13 of 16 in Full Showcase)
- **`#1 moon` (`+0.0662`, gen 801, `33N/98E/D13`)**: A razor-thin, unmistakable waxing crescent moon sliver on a pitch-black night sky. Complete transformation from Phase 10B's blurry yellow contour `moon`. *(Honest caveat: very dim / low luminance, so subtle at small thumbnail size.)*
- **`#2 heart` (`+0.0582`, gen 966, `12N/22E/D5`)**: Unmistakable red heart with a sharp top cleft — replaces Phase 10B's smooth pink concentric gradient.
- **`#3 eye` (`+0.0578`, gen 352, `17N/39E/D7`)**: Sharp vertical-slit reptilian/cat eye with amber-red sclera and crisp dark rim.
- **`#5 sword` (`+0.0523`, gen 732, `32N/91E/D13`)**: Razor-sharp high-contrast black vertical blade silhouette on pure white with a subtle guard/hilt bulge — completely eliminates Phase 10B's grey metallic gradient exploit.
- **`#6 bottle` (`+0.0522`, gen 996, `34N/103E/D14`)**: Unmistakable black wine/glass bottle silhouette on pure white (brand new concept discovered in late gens!).
- **`#7 key` (`+0.0442`, gen 839, `34N/99E/D14`)**: Crisp white outline keyhole/key silhouette on black.
- **`#9 bat` (`+0.0412`, gen 206, `12N/22E/D4`)**: Unmistakable stylized Bat-Signal / bat-head silhouette with two pointed ears and rounded collar on olive-yellow — dramatic upgrade over Phase 10B's vague scalloped shadow edge.
- **`#10 dragonfly` (`+0.0407`, gen 695, `29N/82E/D12`)**: Standout multi-part biological specimen — orange head/thorax with delicate curved dark segmented wings/legs/abdomen on a warm neutral ground. Genuine Picbreeder-grade multi-part structure.
- **`#11 shark` (`+0.0388`, gen 261, `15N/24E/D5`)**: Clean, immediately readable forked shark tail/body silhouette on dusky pink.
- **`#12 ghost` (`+0.0376`, gen 970, `34N/102E/D13`)**: Crisp cartoon ghost line-drawing on white with rounded head, single eye, and flared sheet bottom.
- **Showcase tiles 14–16**: **`#14 bell`** (`+0.037`, gen 883, fine white line-art bell/ornament on black), **`#15 human face`** (`+0.037`, gen 260, clear bilateral eyes, pink nose/cheeks, and curved mouth lines), and **`#16 guitar`** (`+0.037`, gen 858, crisp high-contrast white acoustic guitar body with black sound hole, bridge notch, and neck extending upper-right on black!).

### Borderline / Stylized Silhouettes (2 of Top 12; 3 of 16 in Full Showcase)
- **`#4 cactus` (`+0.0539`, gen 549, `25N/70E/D9`)**: Crisp green vertical column on turquoise sky with chromatic rim — reads as a stylized cactus stem, though lacks classic side arms.
- **`#8 apple` (`+0.0413`, gen 763, `32N/88E/D12`)**: Crisp red blocky apple silhouette with detached top stem/leaf notch on pink — cleaner boundary than a blur, though flatter than Phase 10B's shaded apple cross-section.
- **`#13 vase` (`+0.0376`, gen 823, `33N/99E/D14`, in `branching_showcase_512.png`)**: Clean tapered black chalice/vase silhouette on white.

### Blurry Color-Bokeh CLIP Exploits (0 of Top 12!)
- **Zero** of the Top-12 elites (and zero of the 16-tile showcase) are blurry color-bokeh exploits — down from **3/12** (`moon`, `bat`, `sword`) + **3/4** (`bee`, `heart`, `strawberry`) in Phase 10B `ViT-B/32`.

### Honest Remaining Trade-Off
While `ViT-B/16` + `lambda_prag = 1.5` completely cured blurry texture exploits and produced razor-sharp silhouettes, **7 of the 16 showcase elites** (`sword`, `bottle`, `key`, `ghost`, `vase`, `bell`, `guitar`, all discovered at `gen 732–996`, `32–34N`) share a **high-contrast black-and-white silhouette/line-art lineage** (presumably branched from a common sharp-threshold ancestor). They are genuinely recognizable and crisp, but future work aiming for rich multi-colored shaded illustrations (like `#10 dragonfly`, `#3 eye`, `#15 human face`) could add a mild color/shading diversity regularizer or lower `lambda_prag` slightly (e.g., `1.25`) once a monochrome silhouette lineage dominates late branching.

---

## 5. Generated Artifacts

- Config: `configs/semantic_branching_vitb16.yaml`
- Run summary: `outputs/phase10_branching_vitb16_1000/summary.json`
- Structured 3-way analysis & UFR audit JSON: `outputs/phase10_branching_vitb16_1000/analysis_1000.json`
- 16-tile `512×512` Branching Showcase: `outputs/phase10_branching_vitb16_1000/branching_showcase_512.png`
- Top-12 `512×512` Multi-Part Showcase Poster: `outputs/phase10_branching_vitb16_1000/top12_multipart_512.png`
- Top-1 (`moon`) `256×256` 2×2 Animated Weight-Articulation GIF: `outputs/phase10_branching_vitb16_1000/top_elite_articulation.gif`
