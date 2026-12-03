# Phase 10D Scale-Up Report: 2,000-Gen `ViT-B/16` (`lambda_prag=1.5`) EoT-Hardened Semantic EFE + Multi-Niche Branching

## Executive Summary

Resuming Phase 10's EoT-Hardened Semantic EFE (`facebook/dinov2-small` + `openai/clip-vit-base-patch16`, `lambda_prag = 1.5`, CPU BF16, 12 threads) from **Gen 1,000 → Gen 2,000** (`96,000` total evaluations) into a dedicated directory (`outputs/phase10_branching_vitb16_2000/`, preserving `outputs/phase10_branching_vitb16_1000/` intact) completed cleanly in **3,262.5 s (~54.4 min)** for the second 1,000 generations (**5,931.7 s / ~98.9 min cumulative** across all 2,000 generations, ~2.97 s/gen average).

Doubling `ViT-B/16` evolution from 1,000 to 2,000 generations produced sustained open-ended scaling with **no diversity collapse** and broke out of Phase 10C's late-generation black-and-white silhouette monoculture:
- **Near-complete concept vocabulary coverage — 61 / 64 niches (95.3%)**: Up from `30 → 53 → 57 → 61` niches with **183 archived elites** and **1,197 Picbreeder-style branch injections**. Four new concrete concepts crossed the positive EoT margin gate in Gen 1,000–2,000: **`butterfly`**, **`cup`**, **`ladybug`**, and **`spaceship`** (leaving only 3 of 64 undiscovered: `beetle`, `house`, `turtle`).
- **Broad niche quality & floor surged**: Archive mean top-niche EoT margin rose from **+0.0285 → +0.0336** (+17.7% over 1,000g; +129.4% over 120g), winner max EoT margin rose to **+0.0594**, winner positive-margin rate climbed from **29.7% → 32.0%**, and the Top-16 showcase floor rose from **+0.037 → +0.043** (with **12 of the Top-16 elites** freshly evolved or upgraded during Gen 1,000–2,000).
- **Zero diversity collapse across 24,000 winners**: DINOv2 archive eRank climbed to a new high of **115.83** (up from 114.17 at 1,000g), CLIP archive eRank rebounded from **58.18 → 61.29** (+3.11), and mean late revisit rate remained very low at **0.0134** (~1.3%).
- **Kumar-exact `LayerizedCPPN` UFR audits**: Both the overall Top-3 (`#1 moon`, `#2 heart`, `#3 eye`) and newly evolved Gen 1,551–1,896 elites (`#4 bottle`, `#10 rabbit`, `#13 mushroom`) confirm exact lossless layerization (`max_abs_diff <= 2.20e-5`), ultra-compact novel latent maps (**9.8% ± 2.5%** on late-gen depth 10–13 CPPNs — e.g. only 9/117 novel maps in `mushroom` and 17/201 in `rabbit`), smooth weight-space articulation (`mid_jitter = 0.0082 ± 0.0015`, `active_straightness = 0.213 ± 0.041`), and strong identity retention (**0.751 ± 0.118**, peaking at **0.888** on `rabbit`).
- **Honest visual verdict**: **Zero blurry color-bokeh exploits** across all 16 showcase tiles. Gen 1,000–2,000 successfully **broke out of Phase 10C's late-gen monochrome B&W silhouette lineage** into shaded studio-vignette silhouettes (`bottle` g1551, `shark` g1665) and warm coral/rose multi-part forms (`rabbit` g1796, `mushroom` g1896, `leaf` g1396, `bee` g1893, `fish` g1895). **8 of Top-12** (and **11 of 16** in the full showcase) are clearly recognizable forms (`moon`, `heart`, `eye`, `bottle`, `key`, `rabbit`, `shark`, `fish` + `mushroom`, `leaf`, `bee`), while **4 of Top-12** (`cactus`, `sword`, `fox face`, `vase`) plus `violin` (#16) are borderline or overly dim (`moon` and `violin` suffer from very low luminance on pitch black).

---

## 1. 4-Way Scaling Comparison: `120g ViT-B/32` → `500g ViT-B/32` → `1,000g ViT-B/16` → `2,000g ViT-B/16`

| Metric | Phase 10A: 120g `ViT-B/32` (`λ=1.0`) | Phase 10B: 500g `ViT-B/32` (`λ=1.0`) | Phase 10C: 1,000g `ViT-B/16` (`λ=1.5`) | Phase 10D: 2,000g `ViT-B/16` (`λ=1.5`) | 10D vs. 10C Delta |
|---|---:|---:|---:|---:|---:|
| Generations / Evaluations | 120 / 5,760 | 500 / 24,000 | 1,000 / 48,000 | **2,000 / 96,000** | 2.00× |
| CLIP Vision Backbone | `ViT-B/32` (49 patches) | `ViT-B/32` (49 patches) | `ViT-B/16` (196 patches) | **`ViT-B/16` (196 patches)** | — |
| Wall Time (CPU BF16, 12T) | 153.3 s (2.6 min) | 484.9 s (8.1 min) | 2,669.1 s (44.5 min) | **3,262.5 s** (5,931.7 s cum.) | +54.4 min (3.26 s/gen) |
| Distinct Positive Niches (of 64) | 30 (46.9%) | 53 (82.8%) | 57 (89.1%) | **61 (95.3%)** | **+4 (+7.0%)** |
| Total Niche Elites Archived | 79 | 157 | 171 | **183** | **+12 (+7.0%)** |
| Branch Injections Performed | 69 | 297 | 597 | **1,197** | +600 |
| Archive Max EoT Margin | +0.0366 | +0.0451 | **+0.0662** | **+0.0662** | 0.0000 (held) |
| Archive Mean Top-Niche Margin | +0.0146 | +0.0224 | +0.0285 | **+0.0336** | **+0.0050 (+17.7%)** |
| Winner Max EoT Margin | +0.0333 | +0.0440 | +0.0582 | **+0.0594** | **+0.0012 (+2.1%)** |
| Winner Mean EoT Margin | -0.0125 | -0.0104 | -0.0073 | **-0.0066** | **+0.0007** |
| Winner Positive-Margin Fraction | 18.9% | 23.5% | 29.7% | **32.0%** | **+2.3 pp** |
| Final DINOv2 Archive eRank | 98.15 | 113.19 | 114.17 | **115.83** | **+1.66** |
| Final DINOv2 Archive KoLeo | -0.519 | -0.706 | -0.800 | -0.827 | -0.027 (24k-pt archive) |
| Final CLIP Archive eRank | 56.87 | **63.52** | 58.18 | **61.29** | **+3.11** |
| Final CLIP Archive KoLeo | -1.503 | -1.640 | -1.702 | **-1.657** | **+0.045** |
| Mean Late Revisit Rate (gap ≥ 10) | 0.0015 | 0.0020 | 0.0069 | **0.0134** | +0.0065 (still ~1.3%) |
| Final Mean / Max Nodes | 12.27 / 14 | 19.63 / 21 | **34.77 / 36** | 32.04 / 34 | -2.73 / -2 (branch reset) |
| Final Mean / Max Enabled Edges | 18.85 / 22 | 49.06 / 53 | **102.98 / 108** | 88.90 / 99 | -14.08 / -9 |
| Final Mean Depth | 3.77 | 9.75 | **14.17** | 10.88 | -3.29 |

*Note on late-gen topology*: Because Picbreeder branching injects under-explored stepping stones (some from 18–26 node niches) every 5 generations, population mean node count oscillates naturally in the 18–36 range during Gen 1,000–2,000 rather than bloating monotonically — preventing NEAT bloat while keeping deep 26–34N / 72–100E elites thriving.

---

## 2. 2,000-Generation `ViT-B/16` Scaling Trajectory

| Gen | Niches | Archive Elites | Winner Pos Frac | DINOv2 eRank | CLIP eRank | Revisit Rate | Mean Nodes | Mean Conns | Mean Depth |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0.0% | 8.29 | 8.25 | 0.00 | 9.0 | 14.0 | 2.00 |
| 50 | 13 | 33 | 0.0% | 79.74 | 47.36 | 0.00 | 10.1 | 13.2 | 2.81 |
| 119 | 22 | 63 | 0.0% | 92.26 | 54.65 | 0.00 | 12.8 | 22.8 | 4.50 |
| 200 | 29 | 85 | 25.0% | 99.45 | 57.54 | 0.00 | 11.2 | 20.0 | 4.21 |
| 400 | 39 | 116 | 25.0% | 106.96 | 60.75 | 0.00 | 17.3 | 48.1 | 5.83 |
| 499 | 42 | 124 | 41.7% | 110.59 | 60.90 | 0.00 | 23.6 | 63.4 | 6.73 |
| 600 | 50 | 147 | 16.7% | 113.03 | 57.75 | 0.00 | 27.3 | 75.4 | 8.63 |
| 800 | 57 | 170 | 25.0% | 114.67 | 57.06 | 0.00 | 34.0 | 100.8 | 14.02 |
| 999 | 57 | 171 | 33.3% | 114.17 | 58.18 | 0.00 | 34.8 | 103.0 | 14.17 |
| 1200 | 58 | 174 | 41.7% | 114.51 | 59.27 | 0.08 | 32.1 | 94.0 | 12.06 |
| 1400 | 59 | 177 | 16.7% | 114.37 | 59.56 | 0.00 | 33.0 | 97.2 | 13.15 |
| 1600 | 60 | 180 | 8.3% | 114.50 | 60.12 | 0.00 | 28.8 | 83.0 | 10.42 |
| 1800 | 60 | 180 | 33.3% | 114.73 | 60.97 | 0.00 | 33.5 | 94.0 | 11.46 |
| 1999 | **61** | **183** | 33.3% | **115.83** | **61.29** | **0.00** | 32.0 | 88.9 | 10.88 |

- **4 new concept niches discovered in Gen 1,000–2,000**: `butterfly`, `cup`, `ladybug`, `spaceship` (8 new beyond 500g; 31 new beyond 120g).
- **Only 3 concepts remaining undiscovered of 64**: `beetle`, `house`, `turtle`.
- **Steady late-gen diversity climb**: Notice that CLIP eRank had dipped from `60.90` (gen 499) to `57.06` (gen 800) during Phase 10C's monochrome silhouette phase, then **climbed monotonically** from `58.18 → 59.27 → 59.56 → 60.12 → 60.97 → 61.29` across Gen 1,000–2,000 as branching unlocked new colored/shaded multi-part lineages!

---

## 3. Kumar-Exact Phase 8 `LayerizedCPPN` UFR Audit

Audited via `audit_genome_kumar_ufr` (`extract_layer_maps_and_pca` + `run_layer_column_sweeps`, 16 random basis-agnostic layer-column sweeps across `[-1.5, +1.5]`, `DINOv2 ViT-S/14` CPU BF16, with duplicate enabled `(in_id, out_id)` edges canonicalized to `CPPNRenderer`'s last-write-wins semantics).

### 3A. Overall Top-3 Diverse Multi-Part Elites (Held from Gen 352–966)

| Rank & Concept | Gen | EoT Margin | Topology (`N / E* / D`) | Layerize `max_diff` | Novel Latent Maps | Raw / PCA Hidden Sym `L_sym` | Output Sym `L_sym` | Active Col-Sweep Straightness | Mid-Sweep Jitter | Min ID Retention |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **#1 `moon`** | 801 | +0.0662 | `33 / 96* / 13` (193 hidden) | `2.21e-06` | 17/193 (**8.8%**) | 0.9704 / 0.9766 | 1.9252 | 0.1757 (16/16) | 0.0132 | 0.7570 |
| **#2 `heart`** | 966 | +0.0582 | `12 / 22 / 5` (18 hidden) | `2.09e-07` | 4/18 (22.2%) | **0.2002 / 0.2081** | **0.1656** | **0.2377** (12/16) | **0.0051** | 0.7756 |
| **#3 `eye`** | 352 | +0.0578 | `17 / 37* / 7` (52 hidden) | `4.77e-07` | 7/52 (13.5%) | 1.4332 / 1.5462 | 1.0653 | 0.2102 (16/16) | **0.0043** | 0.7679 |
| **Top-3 Mean ± Std** | — | **+0.0607** | `20.7 / 51.7 / 8.3` | `< 2.3e-06` | **14.8% ± 5.6%** | 0.868 / 0.910 | 1.052 ± 0.718 | **0.208 ± 0.025** | **0.0075 ± 0.0040** | **0.767 ± 0.008** |

### 3B. Newly Evolved Gen 1,500–1,900 Multi-Part Elites (Phase 10D Additions)

| Rank & Concept | Gen | EoT Margin | Topology (`N / E* / D`) | Layerize `max_diff` | Novel Latent Maps | Raw / PCA Hidden Sym `L_sym` | Output Sym `L_sym` | Active Col-Sweep Straightness | Mid-Sweep Jitter | Min ID Retention |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **#4 `bottle`** | 1551 | +0.0577 | `32 / 88* / 11` (157 hidden) | `1.52e-06` | 21/157 (13.4%) | 0.9546 / 0.9791 | 1.0862 | **0.2583** (16/16) | **0.0073** | 0.7641 |
| **#10 `rabbit`** | 1796 | +0.0452 | `34 / 98* / 13` (201 hidden) | `2.20e-05` | 17/201 (**8.5%**) | 0.8702 / 1.0745 | 1.5497 | 0.2228 (16/16) | 0.0103 | **0.8882** |
| **#13 `mushroom`** | 1896 | +0.0432 | `26 / 71* / 10` (117 hidden) | `4.77e-07` | 9/117 (**7.7%**) | **0.3804 / 0.6996** | **0.6038** | 0.1589 (16/16) | **0.0068** | 0.5999 |
| **Late-Gen Mean ± Std** | — | **+0.0487** | `30.7 / 85.7 / 11.3` | `<= 2.2e-05` | **9.8% ± 2.5%** | 0.735 / 0.918 | 1.080 ± 0.386 | **0.213 ± 0.041** | **0.0082 ± 0.0015** | **0.751 ± 0.118** |

**Key UFR Takeaway**: Even after 1,896 generations of continuous NEAT complexification (`26–34` nodes, `10–13` layers, `117–201` dense hidden neurons), evolved CPPNs remain **hyper-compact and unified** — only **7.7%–13.4%** of layerized hidden neurons compute distinct latent feature maps, active column sweeps stay smooth (`mid_jitter = 0.0068–0.0103`) and straight (`0.2583` on `bottle`, `0.2228` on `rabbit`), and `rabbit` achieves **0.8882** minimum DINOv2 identity retention across `±1.5` sweeps while `mushroom` preserves strong bilateral symmetry (`raw_sym = 0.3804`, `out_sym = 0.6038`).

---

## 4. Animated Weight-Articulation GIFs (`256×256` 2×2, 32 Frames, `Δw ∈ [-1.5, +1.5]`)

Four 2×2 animated weight-articulation GIFs were rendered for the Top-3 diverse elites plus our standout multi-part biological specimen (`dragonfly`):

1. **`outputs/phase10_branching_vitb16_2000/top1_articulation.gif`** — **#1 `moon`** (`+0.0662`, gen 801, `33N/98E/D13`)
   - Top-4 weights: `n877→n2479(identity)` RMSE `0.477`, `n877→n1089(abs)` `0.426`, `n0→n865(abs)` `0.283`, `n1089→n7(identity)` `0.214`.
2. **`outputs/phase10_branching_vitb16_2000/top2_articulation.gif`** — **#2 `heart`** (`+0.0582`, gen 966, `12N/22E/D5`)
   - Top-4 weights: `n2→n5(cos)` RMSE `0.339`, `n2→n6(identity)` `0.211`, `n2→n877(gaussian)` `0.209`, `n5→n6(identity)` `0.199`.
3. **`outputs/phase10_branching_vitb16_2000/top3_articulation.gif`** — **#3 `eye`** (`+0.0578`, gen 352, `17N/39E/D7`)
   - Top-4 weights: `n2→n6(cos)` RMSE `0.307`, `n8→n1206(gaussian)` `0.280`, `n7→n6(cos)` `0.274`, `n3→n6(cos)` `0.247`.
4. **`outputs/phase10_branching_vitb16_2000/dragonfly_articulation.gif`** — **Bonus `dragonfly`** (`+0.0407`, gen 695, `29N/82E/D12`)
   - Top-4 weights: `n3→n4(sigmoid)` RMSE `0.106`, `n3→n877(identity)` `0.079`, `n865→n7(tanh)` `0.074`, `n2324→n7(tanh)` `0.073`.

---

## 5. Honest Visual Assessment (`top12_multipart_512.png` & `branching_showcase_512.png`)

Direct visual inspection of both `512×512` grids reveals a **major qualitative shift** between Gen 1,000 and Gen 2,000 — alongside clear, honest caveats:

### Major Qualitative Improvement: Breakout from B&W Monoculture
- **12 of the Top-16 showcase elites** were newly evolved or upgraded in Gen 1,000–2,000 (`bottle`, `sword`, `key`, `fox face`, `vase`, `rabbit`, `fish`, `shark`, `mushroom`, `leaf`, `bee`, `violin`), lifting the Top-16 EoT margin floor from `+0.037` to `+0.043`.
- Where Phase 10C's late generations (gen 732–996) had converged onto high-contrast pure black-and-white silhouettes, Gen 1,000–2,000 branched into **two richer visual families**:
  1. **Soft studio-vignette shaded silhouettes**: `#4 bottle` (`+0.0577`, gen 1551 — crisp neck, shoulder, base, and rimmed cap on soft radial grey lighting) and `#12 shark` (`+0.0437`, gen 1665 — unmistakable top-down shark silhouette with pointed snout and protruding pectoral/dorsal fins on soft grey studio backdrop).
  2. **Warm coral/rose shaded multi-part forms**: `#10 rabbit` (`+0.0452`, gen 1796 — bold black sitting rabbit silhouette in profile on coral-pink), `#13 mushroom` (`+0.0432`, gen 1896 — unmistakable dark-brown umbrella cap, glowing red collar ring, and vertical stem), `#14 leaf` (`+0.0431`, gen 1396 — clean pointed leaf with red stem bud), `#15 bee` (`+0.0429`, gen 1893 — striped red-and-black insect profile with eye-spot), and `#11 fish` (`+0.0442`, gen 1895 — elongated red vertical fish body with detached top tail fin).

### Tile-by-Tile Honest Breakdown (Top-16 Showcase)
- **Clearly recognizable crisp forms (8 of Top-12; 11 of 16 in Full Showcase)**:
  - `#1 moon` (`+0.066`, g801, crisp crescent sliver — *caveat: very dim/low luminance on black*), `#2 heart` (`+0.058`, g966), `#3 eye` (`+0.058`, g352), `#4 bottle` (`+0.058`, g1551), `#7 key` (`+0.051`, g1253, sleek white-rimmed keyhole silhouette on black), `#10 rabbit` (`+0.045`, g1796), `#11 fish` (`+0.044`, g1895), `#12 shark` (`+0.044`, g1665), plus showcase tiles `#13 mushroom` (`+0.043`, g1896), `#14 leaf` (`+0.043`, g1396), and `#15 bee` (`+0.043`, g1893).
- **Borderline / stylized / dim forms (4 of Top-12; 5 of 16 in Full Showcase)**:
  - `#5 cactus` (`+0.054`, g549): Clean green column on turquoise, lacks side arms.
  - `#6 sword` (`+0.052`, g1682): Ornate serrated chromatic-edged vertical spine on white — visually striking, though more abstract than Phase 10C's clean black blade (g732).
  - `#8 fox face` (`+0.046`, g1729): Minimalist dark nose smudge + red/black lip shape on dusty rose — reads more like nose-and-lips than a full fox face with ears.
  - `#9 vase` (`+0.045`, g1253): Very slender black fluted glass/column with specular highlights on black — abstract/borderline.
  - `#16 violin` (`+0.043`, g1491): Extremely dim thin dark outline of a violin body + scroll on near-pitch-black — barely visible without boosting brightness.
- **Blurry color-bokeh exploits**: **0 / 16** (completely eliminated by `ViT-B/16` + EoT jitter).

### Honest Remaining Limitations & Next Directions
1. **Ultra-dark low-luminance outlines (`moon`, `violin`)**: CLIP `ViT-B/16` can still award high margins to near-black images with a faint 2%-luminance contour (`moon` at `+0.066` remained #1 for 1,200 straight generations!). A lightweight minimum-contrast / luminance-floor check (e.g., penalizing `std(rgb) < 0.08`) would eliminate unreadable dark-on-black elites.
2. **Shared background palette in late coral-rose lineage**: Five of the Gen 1,396–1,896 elites (`fox face`, `fish`, `mushroom`, `leaf`, `bee`) share a dusty-rose background from a common stepping-stone ancestor — demonstrating authentic Picbreeder phylogenetic branching, though visually repetitive at the palette level.
3. **Diminishing returns on peak margin after Gen 1,000**: While breadth (`57 → 61` niches), floor (`+0.037 → +0.043`), mean niche margin (`+0.0285 → +0.0336`), and visual variety all improved meaningfully from Gen 1,000 → 2,000, the global peak margin (`+0.0662`) did not move, suggesting that further qualitative leaps beyond 2,000g will come more from richer multi-view / luminance-regularized pragmatic priors or higher-res rendering (`224×224`) than raw generation count alone.

---

## 6. Generated Artifacts

- Run summary: [`outputs/phase10_branching_vitb16_2000/summary.json`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_branching_vitb16_2000/summary.json)
- 4-way scaling & UFR audit JSON: [`outputs/phase10_branching_vitb16_2000/analysis_2000.json`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_branching_vitb16_2000/analysis_2000.json)
- 16-tile `512×512` Branching Showcase: [`outputs/phase10_branching_vitb16_2000/branching_showcase_512.png`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_branching_vitb16_2000/branching_showcase_512.png)
- Top-12 `512×512` Multi-Part Showcase Poster: [`outputs/phase10_branching_vitb16_2000/top12_multipart_512.png`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_branching_vitb16_2000/top12_multipart_512.png)
- Articulation GIFs (`256×256` 2×2):
  - [`top1_articulation.gif`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_branching_vitb16_2000/top1_articulation.gif) (`moon`)
  - [`top2_articulation.gif`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_branching_vitb16_2000/top2_articulation.gif) (`heart`)
  - [`top3_articulation.gif`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_branching_vitb16_2000/top3_articulation.gif) (`eye`)
  - [`dragonfly_articulation.gif`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase10_branching_vitb16_2000/dragonfly_articulation.gif) (`dragonfly`)
- 1,000-gen artifacts preserved untouched in `outputs/phase10_branching_vitb16_1000/`.
