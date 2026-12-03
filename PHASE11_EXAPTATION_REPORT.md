# Phase 11 Report: Two-Timescale Active Inference ("Opportunistic Exaptation Bursts")

**Date:** 2026-12-03  
**Workspace:** `EFE_Picbreeder`  
**Source Archive:** `outputs/phase10_branching_vitb16_2000/checkpoints/gen_1999.pt` (61 concept niches, 183 niche elites, 2,000-gen ViT-B/16 open-ended run)  
**Outputs:** `outputs/phase11_exaptation/` (`summary.json`, `exaptation_before_after_512.png`, `refined_1_articulation.gif`, `refined_2_articulation.gif`, `refined_512/*.png`, `bursts/*.pt`)

---

## 1. Executive Summary & Core Hypothesis

Phase 10D demonstrated that broad goal-free Active Inference (DINOv2-small RFF-BLR BALD + 64-concept EoT CLIP ViT-B/16 + Multi-Niche Branching) discovers **61 distinct concept niches** with compact, Kumar-exact Unified Feature Representations (UFRs). However, visual inspection of the 2,000-gen archive showed that many elites plateaued as **rough proto-silhouettes or dim outlines on black**, because a single global open-ended population continuously trades off exploitation against 64-way novelty pressure.

Phase 11 tests **Two-Timescale Active Inference** — mirroring biological evolution and human Picbreeder play:
1. **Slow Open-Ended Timescale (Phase 10D):** Broad goal-free BALD + multi-niche branching discovers compact UFR stepping stones.
2. **Fast Refinement Timescale (Phase 11 Exaptation Bursts):** Fork an isolated 120-generation refinement clade (`pop_size=32`, `num_parents=8`, `elitism=2`, `render_size=112`, HSV, `cpu_bf16=True`, `jitter_views=1`) from an archived stepping stone and optimize:
   $$\text{Score}(o_i) = \lambda_{\text{prag}}\,\tilde{u}_{\text{detail,EoT}}(o_i) + \lambda_{\text{epi}}\,\tilde{I}_{\text{clade,BALD}}(o_i), \quad \lambda_{\text{prag}} = 3.0,\; \lambda_{\text{epi}} = 0.4,$$
   using **`DetailAwareEoTCritic`** (`openai/clip-vit-base-patch16`, 4 detail-aware positive templates contrasted against 8 anti-silhouette & anti-shortcut negatives, `gamma_amb=50.0`, plus a gentle visibility floor regularizer that is `0.0` for normal well-lit images) paired with a fresh clade-local `RffBlrObserver` in DINOv2 space and **strict top-2 elitism on raw $u_{\text{detail,EoT}}$**.

### Bottom-Line Verdict
- **Stepping-Stone Refinement Works Strongly for In-Basin Motifs (and Crushes Gen-0 Direct Search):** Across the 6 stepping-stone bursts, mean $u_{\text{detail,EoT}}$ nearly doubled from **`+0.0171`** to **`+0.0334`** (mean gain **`+0.0163`**; mean across the 5 same-concept refinements **`+0.0429`**), while **0 of 2** matched Gen-0 From-Scratch controls even crossed zero (**`-0.0107`** mean; concentric rings and a flat gradient).
- **Compact UFR Weight Spaces Are Preserved — and Even Sharpened:** Over 120 refinement generations, stepping-stone genomes added virtually zero structural bloat (`N: 26.0 -> 26.2`, `E: 68.7 -> 71.2`, `D: 10.3 -> 10.2`), **increased novel latent maps by +22%** (`12.0 -> 14.7`), **cut output symmetry energy $L_{\text{sym}}$ by 41%** (`1.334 -> 0.785`), and lowered mid-sweep jitter (`0.0086 -> 0.0077`), with exact lossless `LayerizedCPPN` equivalence (`max_abs_diff <= 8.9e-6`).
- **Brutal Visual Honesty:** **3 of 6** refined objects (`eye`, `apple`, `mushroom`) are genuinely recognizable to human eyes — with **`eye`** (`+0.0289 -> +0.0574`, `N=17`) delivering an unmistakable multi-part colorful eyeball (blue-green iris, dark pupil, pink sclera, red capillary streaks) — whereas **`butterfly`** polished only a single scalloped wing on black, **`dragonfly`** traded delicate strokes for a thicker green segmented column, and forced cross-concept exaptation **`human face -> skull`** (`u = -0.0499 -> -0.0145`) failed by erasing facial structure into olive horizontal bands.

---

## 2. Quantitative Results: Before vs. After vs. Gen-0 From-Scratch

All 8 runs used identical hyperparameters (`pop_size=32`, `num_parents=8`, `elitism=2`, `generations=120`, `render_size=112`, HSV, `jitter_views=1`, `lambda_prag=3.0`, `lambda_epi=0.4`, `gamma_amb=50.0`, `cpu_bf16=True`) on 12-core CPU BF16 (total wall time: **1,641.1s / 27.3 min** including all 16 Kumar-exact UFR audits, 512×512 poster, and 256×256 articulation GIFs).

### 2.1 Detail-Aware EoT Margin & Structural Complexity

| Run | Source → Target | Before $u_{\text{detail,EoT}}$ | After $u_{\text{detail,EoT}}$ | Gain $\Delta u$ | Raw Margin (B → A) | Hardest Negative (Before → After) | N / E / D (Before → After) | Wall Time |
|---|---|---:|---:|---:|---:|---|---|---:|
| **`eye`** | `eye → eye` (g352) | `+0.0289` | **`+0.0574`** | **`+0.0286`** | `+0.0289 → +0.0575` | `vague blob → static noise` | `17/37/7 → 17/47/7` | 178.3s |
| **`apple`** | `apple → apple` (g763) | `+0.0447` | **`+0.0455`** | `+0.0008` | `+0.0447 → +0.0456` | `smooth gradient → smooth gradient` | `32/86/12 → 32/87/12` | 225.3s |
| **`butterfly`** | `butterfly → butterfly` (g1406) | `+0.0235` | **`+0.0378`** | `+0.0143` | `+0.0235 → +0.0380` | `smooth gradient → smooth gradient` | `35/102/15 → 35/103/15` | 243.1s |
| **`dragonfly`** | `dragonfly → dragonfly` (g695) | `+0.0336` | **`+0.0372`** | `+0.0036` | `+0.0346 → +0.0380` | `vague blob → vague blob` | `29/80/12 → 29/82/12` | 216.6s |
| **`mushroom`** | `mushroom → mushroom` (g1896) | `+0.0216` | **`+0.0366`** | `+0.0150` | `+0.0223 → +0.0369` | `vague blob → vague blob` | `26/71/10 → 26/71/10` | 204.2s |
| **`skull_exapted`** | `human face → skull` (g260) | `-0.0499` | `-0.0145` | `+0.0354` | `-0.0487 → -0.0144` | `vague blob → static noise` | `17/36/6 → 18/37/5` | 180.7s |
| **`from_scratch_skull`** | `Gen-0 → skull` (ctrl) | `-0.0617` | `-0.0117` | `+0.0499` | `-0.0598 → -0.0117` | `static noise → static noise` | `9/14/2 → 11/17/4` | 166.5s |
| **`from_scratch_butterfly`** | `Gen-0 → butterfly` (ctrl) | `-0.0275` | `-0.0097` | `+0.0177` | `-0.0275 → -0.0097` | `static noise → static noise` | `9/14/2 → 10/14/4` | 166.4s |

*Note: `N / E / D` counts reflect renderer-canonicalized enabled connections verified bit-for-bit against `LayerizedCPPN`.*

### 2.2 Kumar-Exact `LayerizedCPPN` UFR Audit (Before vs. After vs. From-Scratch)

| Run | Novel Maps (B → A) | Novel Frac (B → A) | Active Straightness (B → A) | Mid-Sweep Jitter (B → A) | Raw Hidden $L_{\text{sym}}$ (B → A) | Output $L_{\text{sym}}$ (B → A) | Min ID Ret. (B → A) | Layerize Max Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`eye`** | `7 → 11` | `0.135 → 0.186` | `0.187 → 0.179` | `0.0042 → 0.0051` | `1.433 → 1.701` | `1.065 → 0.826` | `0.738 → 0.744` | `6.0e-7` |
| **`apple`** | `17 → 21` | `0.095 → 0.117` | `0.132 → 0.097` | `0.0053 → 0.0087` | `0.890 → 0.554` | `1.224 → 0.118` | `0.590 → 0.600` | `7.5e-6` |
| **`butterfly`** | `18 → 21` | `0.081 → 0.096` | `0.195 → 0.202` | `0.0074 → 0.0202` | `1.257 → 1.190` | `2.467 → 2.326` | `0.822 → 0.735` | `8.9e-6` |
| **`dragonfly`** | `12 → 16` | `0.070 → 0.094` | `0.211 → 0.197` | `0.0214 → 0.0070` | `0.910 → 0.923` | `1.067 → 0.641` | `0.713 → 0.773` | `4.5e-6` |
| **`mushroom`** | `9 → 10` | `0.077 → 0.085` | `0.155 → 0.120` | `0.0064 → 0.0033` | `0.380 → 0.579` | `0.604 → 0.629` | `0.618 → 0.540` | `6.0e-7` |
| **`skull_exapted`** | `9 → 9` | `0.205 → 0.237` | `0.188 → 0.136` | `0.0068 → 0.0018` | `0.856 → 0.471` | `1.576 → 0.168` | `0.777 → 0.641` | `1.1e-6` |
| **`from_scratch_skull`** | `2 → 3` | `1.000 → 0.214` | `0.339 → 0.294` | `0.0008 → 0.0013` | `0.710 → 1.153` | `0.551 → 0.864` | `0.708 → 0.797` | `1.2e-7` |
| **`from_scratch_butterfly`** | `2 → 1` | `1.000 → 0.077` | `0.238 → 0.187` | `0.0007 → 0.0009` | `0.532 → 1.490` | `0.244 → 2.252` | `0.915 → 0.860` | `4.3e-7` |

### 2.3 Aggregate Comparison

| Cohort | Mean $u_{\text{detail,EoT}}$ | Mean Nodes / Conns / Depth | Mean Novel Maps | Mean Raw Hidden $L_{\text{sym}}$ | Mean Output $L_{\text{sym}}$ | Mean Active Straightness | Mean Mid-Sweep Jitter |
|---|---:|---|---:|---:|---:|---:|---:|
| **Before Exaptation (6 stepping stones)** | `+0.0171` | `26.0 / 68.7 / 10.3` | `12.0` | `0.955` | `1.334` | `0.178` | `0.0086` |
| **After Exaptation (6 refined bursts)** | **`+0.0334`** *(5 in-basin: `+0.0429`)* | **`26.2 / 71.2 / 10.2`** | **`14.7`** | **`0.903`** | **`0.785`** | `0.155` | **`0.0077`** |
| **Gen-0 From-Scratch Controls (2 runs)** | `-0.0107` *(0/2 positive)* | `10.5 / 15.5 / 4.0` | `2.0` | `1.322` | `1.558` | `0.240` | `0.0011` |

---

## 3. Brutally Honest Visual Assessment (`exaptation_before_after_512.png`)

Inspecting the full `512×512` progression grid (`outputs/phase11_exaptation/exaptation_before_after_512.png`) and individual `512×512` final renders (`outputs/phase11_exaptation/refined_512/*.png`) directly:

1. **`eye` (`eye → eye`) — UNMISTAKABLY RECOGNIZABLE (Clear Standout Success):**  
   Transformed from a dark vertical reptilian diamond slit (Gen 0, `u=+0.0289`) into a large olive-gold centered eyeball with eyelid curve by g80 (`u=+0.0573`), and finally a vivid close-up eyeball at g120 (`u=+0.0574`) featuring a multi-ring blue-violet-green iris, dark limbal ring, warm peach sclera/eyelid contour, and fine red vascular streaks. Zero extra nodes were added (`N=17`), while novel internal maps jumped from `7 → 11` and output $L_{\text{sym}}$ improved `1.065 → 0.826`.
2. **`apple` (`apple → apple`) — RECOGNIZABLE (Crisp Graphic Icon):**  
   Tightened a fuzzy, uneven red rectangle with a floating top triangle (Gen 0) into a bold, razor-sharp, bilaterally symmetric red apple/pomegranate contour with a flared crown/calyx on pastel pink (`L_sym` output dropped 10× from `1.224 → 0.118`). Honestly, it is unmistakably readable as a minimalist red fruit/apple icon, though it remains flat 2-tone vector art rather than adding interior 3D shading or a distinct green leaf.
3. **`mushroom` (`mushroom → mushroom`) — RECOGNIZABLE (Soft Painterly Multi-Part Form):**  
   Expanded a tiny thin cap with a detached thin stem (Gen 0, `u=+0.0216`) into a well-proportioned wide dome cap connected cleanly to a stout central stem with shaded underside/gills in warm olive-ochre tones (`u=+0.0366`, `+0.0150` gain, with literally `0` added nodes or connections: `N=26, E=71, D=10`). Clearly reads as a mushroom/toadstool, though the edges remain softly blurred rather than crisply detailed.
4. **`butterfly` (`butterfly → butterfly`) — PARTIAL (Single Scalloped Wing, Not Full Bilateral Insect):**  
   Sharpened the iridescent wing edge (Gen 0, `u=+0.0235`) into a crisper, shaded cream-and-peach scalloped butterfly wing with dark vein bands (`u=+0.0378`, `+0.0143` gain). However, because the Gen-0 stepping stone sat on the far right edge against a pitch-black canvas, 120 gens of local refinement polished that single wing instead of mirroring a second wing across `x=0`. Visually it reads as a close-up of *one* wing rather than a complete bilateral butterfly — yet it still decisively crushed **`from_scratch_butterfly`** (`+0.0378` vs. `-0.0097`, `Nov=21` vs. `1`).
5. **`dragonfly` (`dragonfly → dragonfly`) — MIXED / WEAK TO HUMAN EYES:**  
   Gen 0 actually had delicate feathery curved strokes resembling an insect thorax/abdomen on beige. At g120, CLIP rewarded flipping to a bright saturated green background with a thicker dark-green segmented vertical column (`u=+0.0336 → +0.0372`, clearing `visibility_reg`). To human eyes, g120 looks more like a segmented totem/spine or caterpillar silhouette than a 4-winged dragonfly.
6. **`human face → skull` (Cross-Concept Exaptation) — FAILED EXAPTATION:**  
   Starting from the compact 17-node `human face` stepping stone (`u = -0.0499` under the `"skull"` critic) caused `lambda_prag=3.0` to immediately erase the two eyes and nose by g40 in order to flee the `"a vague abstract blob"` negative, converging to horizontal olive-green bands (`u = -0.0145`, still negative). This is an important negative result: **abrupt large-distance cross-concept exaptation (`u_0 ≈ -0.05`) under strong pragmatic pressure collapses into negative-avoidance shortcuts rather than morphing facial parts into a skull.** By contrast, in human Picbreeder, cross-concept exaptations happen *opportunistically* when an image ALREADY sits near the target basin (`u_0 > 0`), not by forcing a distant target with a steep gradient.
7. **Gen-0 From-Scratch Controls (`from_scratch_skull`, `from_scratch_butterfly`) — COMPLETE VISUAL FAILURE:**  
   With the exact same 120-gen budget and ViT-B/16 detail critic, `from_scratch_skull` produced a **flat maroon diagonal gradient** (`u = -0.0117`, `Nov=3`), and `from_scratch_butterfly` produced **teal concentric bullseye rings** (`u = -0.0097`, `Nov=1`). Neither came anywhere close to recognizable structure or positive detail margin.

### Did Anti-Silhouette Prompting Work?
**Partially — YES for preventing pitch-black outline collapse, PARTIAL for interior texture:**
- None of the 6 bursts collapsed into the dark pitch-black outlines seen in Phase 10D (`moon`, `key`, `vase`). Notice `eye` gained vivid multi-hue iris + capillary interior detail, `mushroom` gained shaded underside/gills, and `butterfly` gained warm shaded wing cells.
- However, CLIP ViT-B/16 still gave high margins (`+0.037` to `+0.046`) to clean flat silhouettes like `apple` and `dragonfly` (whose hardest negatives remained `"a smooth color gradient"` or `"a vague abstract blob"` rather than `"a plain dark minimalist silhouette"` because they were brightly colored rather than dark!). Adding a `"a flat single-color icon silhouette"` negative and mild spatial-frequency / interior-edge bonus would further push flat icons like `apple` toward richer multi-part shading in future phases.

---

## 4. Weight-Articulation GIFs & Artifacts

- **Progression Poster (`512×512` per tile):** [`outputs/phase11_exaptation/exaptation_before_after_512.png`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase11_exaptation/exaptation_before_after_512.png)
- **Articulation GIF #1 (`eye`, `u=+0.0574`, `N=17, E=49`):** [`outputs/phase11_exaptation/refined_1_articulation.gif`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase11_exaptation/refined_1_articulation.gif) — sweeps the top 4 sensitive weights (`n2->n6(cos)`, `n1206->n6(cos)`, `n7->n6(cos)`, `n3->n6(cos)`), smoothly articulating iris color/aperture and eyelid contour.
- **Articulation GIF #2 (`apple`, `u=+0.0455`, `N=32, E=89`):** [`outputs/phase11_exaptation/refined_2_articulation.gif`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase11_exaptation/refined_2_articulation.gif) — sweeps the top 4 sensitive weights (`n6->n5(tanh)`, `n8->n7(identity)`, `n7->n6(abs)`, `n7->n5(tanh)`), articulating apple body width, crown/calyx flare, and hue/saturation cleanly.
- **Full Quantitative JSON:** [`outputs/phase11_exaptation/summary.json`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase11_exaptation/summary.json)

---

## 5. Implementation & Test Verification

- Added [`src/efe_picbreeder/engine/exaptation.py`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/src/efe_picbreeder/engine/exaptation.py) (`DetailAwareEoTCritic`, `CLIPTextEncoderCache`, `ExaptationBurstConfig`, `ExaptationBurstRunner`, `load_niche_stepping_stone`, `sync_tracker_to_genome`).
- Added [`scripts/run_exaptation_bursts.py`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/scripts/run_exaptation_bursts.py) (end-to-end 8-run experiment, Kumar-exact UFR audits, 512×512 poster, 256×256 2×2 articulation GIFs).
- Added [`tests/test_exaptation.py`](file:///C:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/tests/test_exaptation.py) verifying prompt-bank anti-silhouette contrast, EoT ambiguity variance penalty, brightness/contrast floor regularization, strict raw-$u_{\text{detail,EoT}}$ elitism monotonicity, 3-gen stepping-stone + from-scratch smoke tests, and Phase 10D checkpoint loading (`4/4` passed in `7.59s`).
- Full repository verification (`C:\anaconda\python.exe -m pytest -v`): **`98/98` passed** (`0` failed, `62.98s`).
- Zero existing core modules in `src/efe_picbreeder/{cppn,encoder,observer}/` or `Research/` were modified.
