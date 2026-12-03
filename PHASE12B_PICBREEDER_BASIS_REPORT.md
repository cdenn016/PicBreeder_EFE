# Phase 12B Report: Picbreeder-Exact `[-1, 1]` Basis + EoT Branching + Exaptation

**Date:** 2026-12-03  
**Workspace:** `EFE_Picbreeder`  
**Script:** [`scripts/run_picbreeder_basis_branching.py`](file:///c:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/scripts/run_picbreeder_basis_branching.py)  
**Outputs:** `outputs/phase12_picbreeder_basis/` (`summary.json`, `picbreeder_basis_showcase_512.png`, `picbreeder_basis_exapted_512.png`, `checkpoints/gen_0299.pt`, `metrics.jsonl`, `bursts/*.pt`, `refined_512/*.png`)  
**Baseline:** `outputs/phase10_branching_vitb16_1000/` evaluated at exact matched Gen 300 (`gen_0299.pt` + `metrics.jsonl[0:300]`)

---

## 1. Executive Summary & Core Hypothesis

Phase 8 implemented Kumar et al. (2025, App. A.1–A.2)'s **Picbreeder-Exact `[-1, 1]` CPPN basis**:
- **Zero-centered activations** (`activation_preset="picbreeder"`): `gaussian` $= 2e^{-x^2}-1$, `sigmoid` $= 2\sigma(x)-1$, unscaled `sin(x)`, `cos(x)`, `tanh(x)`, `identity(x)` (6 activations; `abs` excluded).
- **Scaled radial input:** $d = 1.4\sqrt{x^2 + y^2}$ (`radial_scale=1.4`).
- **Picbreeder HSV color mapping** (`color_mode="picbreeder_hsv"`): $H = h \bmod 1$, $S = \operatorname{clip}(s, 0, 1)$, $V = \operatorname{clip}(|v|, 0, 1)$.

**Hypothesis Tested:** Does switching strictly from our Default `[0, 1]` HSV basis (`exp(-2.5x^2)`, `sin(pi*x)`, `cos(pi*x)`, `sigmoid(4.9x)`, `abs`, `r=1.0`, `sigmoid(s)`, `sigmoid(v)`) to the Picbreeder-Exact `[-1, 1]` `picbreeder_hsv` basis under identical Phase 10D EoT-Hardened Semantic EFE (`ViT-B/16`, `lambda_prag=1.5`, `pop=48`, `M=12`, `112×112`, `cpu_bf16=True`, `jitter_views=1`, `seed=42`, `300` gens):
1. Unlock bilateral multi-part iconic forms (`butterfly`, `skull`, `mask`, `face`, `eye`, `apple`) and lower archive bilateral symmetry energy $L_{\text{sym,out}}$?
2. Reduce or eliminate HSV rainbow hue-wrap corona banding during evolution and weight sweeps?

### Bottom-Line Verdict (Nuanced, Mechanistically Grounded)
1. **Semantic Discovery & EoT Margin — DECISIVE WIN FOR PICBREEDER-EXACT:** In 300 generations, Picbreeder-Exact discovered **`43` positive concept niches (`129` elites)** vs. **`35` niches (`101` elites)** for Default HSV (**`+22.9%`**), boosted winner positive-margin fraction **2.78×** (`14.9% -> 41.4%`), raised mean winner EoT margin by **`+0.0094`** (`-0.0123 -> -0.0029`, max `+0.0464 -> +0.0542`), and unlocked **`11/12`** primary iconic targets (`skull` @ g184, `mask` @ g47, `lion face` @ g249, plus all 6 other faces, `eye`, `apple` — only `butterfly` remained undiscovered at Gen 300) vs. `8/12` for Default HSV (which did not reach `skull` until g530 or `mask` until g785).
2. **Bilateral Symmetry $L_{\text{sym,out}}$ & Embedding Diversity — HYPOTHESIS REFUTED (Default HSV Wins):** Contrary to naive expectation, Picbreeder-Exact produced **worse** archive mean output bilateral symmetry energy (**`1.441` vs. `1.217`** on top-1 elites; **`1.560` vs. `1.156`** across all elites; only **`2.3%`** strongly symmetric $< 0.25$ vs. **`20.0%`** in Default HSV) and lower archive embedding diversity (**DINOv2 eRank `85.70` vs. `102.62`**, **CLIP eRank `54.04` vs. `59.99`**).
3. **HSV Rainbow Hue-Wrap Banding — COMPLETELY ELIMINATED (0.0% Corona), BUT VIA ACHROMATIC LINE-ART COLLAPSE:** Picbreeder-Exact achieved **`0.0%`** rainbow corona banding across all 129 archive elites and across all 72 top-4 weight-sweep frames (`mean_temporal_h_shift = 0.000`, `max_hue_sectors <= 1`, vs. up to `1.915` full hue wraps on Phase 11 Default-HSV `mushroom` and `0.854` chromatic span on `eye`). **Crucial mechanistic discovery:** `clip(s, 0, 1)` + `clip(|v|, 0, 1)` drove **92.5%** of the archive into a **black-ink zero-level-set (`|v| = 0`) line-art-on-white-paper regime** (`achromatic_frac = 92.5%` vs. `7.1%` in Default HSV). This explains *all four* empirical findings simultaneously: CLIP strongly rewards black-on-white sketches (`+8` niches, `+26.5 pp` positive winners), sparse off-center strokes inflate pixel-wise $L_{\text{sym,out}}$, zero color/texture compresses DINOv2 eRank (`-16.9`), and `clip(s, 0, 1)` cleanly gates color into single-hue fills during weight sweeps (`apple` `W1 dw=+1.2` glows pure red inside the ink outline with `Hspan=0.10`, zero rainbow corona!).

---

## 2. Quantitative Gen-300 Head-to-Head Comparison

All hyperparameters were held strictly identical (`seed=42`, `pop_size=48`, `M=12`, `112×112`, `DINOv2-small + CLIP ViT-B/16`, `cpu_bf16=True`, `jitter_views=1`, `lambda_prag=1.5`, `tau=20.0`, `gamma_amb=50.0`, `branch_interval=5`, `branch_inject_count=3`, `300` gens = `gen 0..299`). Picbreeder-Exact ran on `torch.set_num_threads(4)` (1,396.0s for 300 gens; 1,869.2s total including both 80-gen bursts, UFR audits, and 512×512 renders).

### 2.1 Discovery, Diversity, Symmetry, Hue-Wrap & Complexity at Gen 300

| Metric (Gen 300 / `gen=299`) | Default `[0, 1]` HSV (`r=1.0`, 7 acts incl. `abs`) | Picbreeder-Exact `[-1, 1]` `picbreeder_hsv` (`r=1.4`, 6 acts, no `abs`) | Delta (Picbreeder − Default) |
|---|---:|---:|---:|
| **Positive Concept Niches Discovered** | `35` | **`43`** | **`+8` (+22.9%)** |
| **Total Archived Niche Elites** | `101` | **`129`** | **`+28` (+27.7%)** |
| **Primary Iconic Niches Found (of 12)** | `8` *(6 faces, eye, apple)* | **`11`** *(+`skull`, `mask`, `lion face`)* | **`+3`** |
| **All Bilateral / Iconic Niches Found** | `12` | **`17`** | **`+5`** |
| **Winner EoT Margin — Mean (3,600 winners)** | `-0.0123` | **`-0.0029`** | **`+0.0094`** |
| **Winner EoT Margin — Median / Max** | `-0.0138` / `+0.0464` | **`-0.0039` / `+0.0542`** | **`+0.0099` / `+0.0078`** |
| **Winner Positive Margin Fraction** | `14.9%` | **`41.4%`** | **`+26.5 pp` (2.78×)** |
| **Archive Top-1 Niche EoT Margin (Mean / Max)** | `+0.0168` / `+0.0464` | **`+0.0266` / `+0.0612`** | **`+0.0099` / `+0.0148`** |
| **DINOv2 Archive eRank (KoLeo)** | **`102.62`** (`-0.802`) | `85.70` (`-1.126`) | `-16.92` (`-0.324`) |
| **CLIP Archive eRank (KoLeo)** | **`59.99`** (`-1.771`) | `54.04` (`-2.086`) | `-5.94` (`-0.315`) |
| **Archive Top-1 Mean $L_{\text{sym,out}}$ (↓ better)** | **`1.217`** *(med `1.338`)* | `1.441` *(med `1.593`)* | `+0.224` |
| **Archive All-Elites Mean $L_{\text{sym,out}}$ (↓ better)** | **`1.156`** *(med `1.259`)* | `1.560` *(med `1.670`)* | `+0.404` |
| **Strongly Symmetric Top-1 Elites ($L_{\text{sym,out}} < 0.25$)** | **`20.0%`** *(7/35)* | `2.3%` *(1/43: `heart`)* | `-17.7 pp` |
| **Moderately Symmetric Top-1 Elites ($L_{\text{sym,out}} < 0.50$)** | **`28.6%`** *(10/35)* | `11.6%` *(5/43)* | `-16.9 pp` |
| **Archive Mean Achromatic Fraction ($s < 0.05$)** | `7.1%` (top-1) / `6.5%` (all) | **`92.5%` (top-1) / `90.9%` (all)** | **`+85.4 pp`** |
| **Archive Top-1 Mean Chromatic `raw_h` Span** | `0.018` (`0.97` hue sectors) | `0.065` (`0.21` hue sectors) | `+0.047` (`-0.76` sectors) |
| **Archive Top-1 Hue-Wrap (`>= 1.0`) / Corona Rate** | `0.0%` / `0.0%` | `2.3%` (1/43 `shield`, 1 sector) / **`0.0%`** | `+2.3 pp` / `0.0 pp` |
| **Mean Late Revisit Rate (gens 10–299)** | **`0.0020`** | `0.0075` | `+0.0055` *(both `< 0.8%`)* |
| **Gen-299 Pop Complexity (Mean N / E / D)** | `12.6 / 24.4 / 4.3` *(5 spp.)* | `16.0 / 33.0 / 7.5` *(11 spp.)* | `+3.5N / +8.6E / +3.3D` |
| **Archive Top-1 Complexity (Mean N / E / D)** | `12.3 / 21.1 / 4.0` | `16.2 / 29.0 / 7.2` | `+3.9N / +7.9E / +3.3D` |

*Exact activation-set audit verified `0` occurrences of `abs` across the entire 300-gen final population, all 129 archive elites, and both 80-gen exaptation burst elites.*

### 2.2 Why Zero-Centered `picbreeder_hsv` Produced Higher $L_{\text{sym,out}}$ Yet More Concepts
Three coupled mathematical mechanisms explain the exact pattern in Table 2.1:
1. **Zero-Level-Set Ink Contours (`v = clip(|raw_v|, 0, 1)`):** Whenever a smooth signed hidden field crosses `0`, `|raw_v|` creates a narrow, high-contrast black contour (`v = 0`) embedded in bright white (`|raw_v| >= 1 -> v = 1`). Combined with `s = clip(raw_s, 0, 1)` clamping negative saturation to `0.0`, the CPPN naturally renders **minimalist black-ink line drawings on white paper** (`achromatic_frac = 92.5%`). CLIP ViT-B/16 rewards crisp ink sketches heavily over abstract gradients/stripes, driving `43` niches and `41.4%` positive winners by Gen 300.
2. **Absence of `abs(x)` + Unpenalized Off-Center Contours:** Removing `abs` removes the sharpest reflection-symmetry primitive across $x = 0$, while thin high-contrast ink strokes suffer large pixel-wise L2 flip error $L_{\text{sym,out}}$ whenever a curve shifts slightly off-center (e.g., `#6 apple` at `L_sym=2.101`, `#2 guitar` at `2.049`, `#1 bat` at `1.893`). Only compositions whose contour happens to sit symmetrically across $x = 0$ (`#9 heart` `L_sym=0.021`, `#5 moon` `0.332`, `car` `0.349`, `rocket` `0.364`, `cat face` `0.459`, `human face` `0.505`) score low $L_{\text{sym,out}}$.
3. **Color-Subspace Collapse Compresses DINOv2 eRank:** Because 39 of 43 top-1 niches are 100% or near-100% grayscale (`achromatic_frac >= 0.75`), the archive occupies a lower-dimensional achromatic slice of DINOv2 feature space (`eRank 85.70` vs. `102.62`), even while spanning `+8` more CLIP semantic niches.

---

## 3. 80-Gen Exaptation Bursts, Kumar-Exact UFR Audit & Weight-Sweep Hue-Banding Check

Automatic priority selection over discovered primary iconic niches picked the top 2 distinct concepts by EoT margin:
1. **`apple`** (`g128` stepping stone, `EoT = +0.0469`, `16N/26E/7D`)
2. **`wolf face`** (`g298` stepping stone, `EoT = +0.0427`, `16N/32E/8D`)

Both underwent isolated **80-generation `ExaptationBurstRunner`** refinement (`pop=32`, `M=8`, `elitism=2`, `lambda_prag=3.0`, `lambda_epi=0.4`, `gamma_amb=50.0`, ViT-B/16 `DetailAwareEoTCritic`, `seed=101/102`), verified via runtime assertions to preserve `activation_preset="picbreeder"`, `radial_scale=1.4`, `color_mode="picbreeder_hsv"`, and the 6-activation Picbreeder set.

### 3.1 Exaptation Refinement & Kumar-Exact `LayerizedCPPN` UFR Metrics

| Burst (`80` gens) | $u_{\text{detail,EoT}}$ (Before → After, $\Delta u$) | Raw Margin (B → A) | Hardest Neg (B → A) | N / E / D (B → A) | Dense Params | Layerize Max Diff | Novel Maps (B → A) | Raw / PCA Hidden $L_{\text{sym}}$ (B → A) | Output $L_{\text{sym}}$ (B → A) | Col-Sweep Act. Str. (B → A) | Mid Jitter (B → A) | Min ID Ret. (B → A) |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`apple`** (`238.1s`) | `+0.0415 → +0.0528` (`+0.0113`) | `+0.0420 → +0.0531` | `vague blob → solid blank` | `16/26/7 → 16/27/7` | `376 → 350` | `4.2e-6 / 4.8e-6` | `4 → 5` (`8.9% → 11.6%`) | `1.034/0.751 → 1.556/0.768` | `2.101 → 2.126` | `0.183 → 0.165` | `0.0154 → 0.0130` | `0.722 → 0.644` |
| **`wolf face`** (`203.9s`) | `+0.0532 → +0.0593` (`+0.0061`) | `+0.0538 → +0.0595` | `static noise → static noise` | `16/32/8 → 16/32/8` | `399 → 399` | `5.4e-6 / 4.6e-6` | `7 → 7` (`14.3% → 14.3%`) | `0.660/0.722 → 0.667/0.808` | `1.592 → 1.449` | `0.170 → 0.209` | `0.0231 → 0.0252` | `0.622 → 0.643` |

**Key UFR findings:**
- **Ultra-Compact Lossless UFRs:** Both Picbreeder-exact refined genomes stayed astonishingly compact (`350–399` dense layerized parameters, only `5–7` novel latent feature maps out of `43–49` hidden neurons, lossless equivalence `<= 5.4e-6`), with **zero node bloat** (`+0` nodes on both, `+1` edge on `apple`, `+0` edges on `wolf face`).
- **Fast Plateau on White-Paper Sketches:** Both bursts hit their final `u_detail_eot` peak by Gen 25 and plateaued through Gen 79 (`+0.0528` for `apple`, `+0.0593` for `wolf face` — numerically exceeding Phase 11 Default-HSV `eye`'s `+0.0574`!). Why? Because bright white-paper line art (`mean_lum ≈ 0.90`) completely bypasses Phase 11's dark-silhouette penalty (`min_brightness=0.08`, `visibility_reg = 0.0`) and anti-silhouette negatives (`"a plain dark minimalist silhouette"`, `"a dim blurry outline on black"`), giving CLIP no incentive to add interior color or shading!

### 3.2 Weight-Sweep HSV Hue-Wrap & Rainbow Corona Audit (Picbreeder-Exact vs. Phase 11 Default HSV)

Across the top 4 pixel-sensitive weights swept over $\Delta w \in [-1.2, +1.2]$ (`9` steps = `36` frames per genome):

| Refined Elite & Basis | Mean / Max Chromatic `raw_h` Span | Max Hue Sectors (of 6) | Max Temporal `raw_h` Shift | Hue-Wrap Frame Frac (`>= 1.0`) | Rainbow Corona Frac | Mean Sweep Achromatic Frac | Mean Sweep $L_{\text{sym,out}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`apple` (Phase 12B Picbreeder-Exact)** | `0.020 / 0.171` | **`1`** *(pure red fill!)* | **`0.000`** | **`0.0%`** | **`0.0%`** | `88.2%` | `1.977` |
| **`wolf face` (Phase 12B Picbreeder-Exact)** | `0.000 / 0.000` | **`0`** *(pure ink)* | **`0.000`** | **`0.0%`** | **`0.0%`** | `100.0%` | `1.465` |
| *`eye` (Phase 11 Default HSV ref.)* | `0.854 / 0.854` | `2` | `0.000` | `0.0%` | `0.0%` | `0.0%` | `0.939` |
| *`apple` (Phase 11 Default HSV ref.)* | `0.000 / 0.000` | `1` | `0.000` | `0.0%` | `0.0%` | `0.0%` | `0.184` |
| *`butterfly` (Phase 11 Default HSV ref.)* | `0.260 / 0.606` | `3` | `0.603` | `0.0%` | `0.0%` | `0.0%` | `2.268` |
| *`mushroom` (Phase 11 Default HSV ref.)* | `0.000 / 0.000` | `1` | **`1.915`** *(~2 full hue wraps!)* | `0.0%` | `0.0%` | `0.0%` | `0.670` |

**Hue-Wrap Verdict:** `picbreeder_hsv` **decisively eliminates HSV rainbow corona banding and hue-wrap drift** (`0.0%` corona, `0.000` temporal hue shift across all 72 sweep frames). Most impressively, when a saturation-connected weight IS swept (`apple` `W1: n214->n5(sigmoid)`), `clip(s, 0, 1)` smoothly gates color from `s = 0` (white paper) into a **clean, single-hue red apple fill (`Hspan = 0.10`, `1/6` hue sector)** without spawning a single rainbow ring!

---

## 4. Brutally Honest Visual Assessment (`512×512` Renders)

Both `512×512` plates were inspected directly via `read_file`:

### 4.1 Top-12 Discovered Elites ([`picbreeder_basis_showcase_512.png`](file:///c:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_picbreeder_basis/picbreeder_basis_showcase_512.png))
Every single Top-12 elite rendered as **crisp black-ink contour line art on pure white paper** (`Hspan = 0.00`, `achromatic_frac = 100%`):
- **Genuinely Recognizable to Human Eyes (`4/12`):**
  1. **`#5 moon`** (`EoT +0.050`, `L_sym=0.332`, `g269`, `19N/40E`): **Standout visual gem.** An unmistakable, cleanly drawn crescent moon in black ink centered on pure white.
  2. **`#9 heart`** (`EoT +0.038`, `L_sym=0.021`, `g267`, `20N/36E`): A **near-perfectly symmetric (`L_sym=0.021`)** glowing white heart nestled cleanly inside a soft charcoal wave band.
  3. **`#6 apple`** (`EoT +0.047`, `L_sym=2.101`, `g128`, `16N/26E`): Clearly readable minimalist black-ink outline of a plump apple with a curved top-left stem notch, though cropped/off-center right and completely uncolored.
  4. **`#2 guitar`** (`EoT +0.054`, `L_sym=2.049`, `g221`, `17N/24E`): Crisp black-ink outline of a circular acoustic guitar body and neck extending right.
- **Suggestive / Stylized Contour Sketches (`3/12`):**
  - **`#1 bat`** (`+0.061`), **`#3 key`** (`+0.052`, `L_sym=0.727`), **`#4 sword`** (`+0.052`): Expressive scalloped/notched black-ink strokes evocative of serrated bat wings, a key bow/shaft, and a barbed blade, though still minimalist single-stroke contours.
- **Weak / CLIP Line-Art Hallucinations (`5/12`):**
  - **`#7 wolf face`** (`+0.043`), **`#8 fox face`** (`+0.039`), **`#10 fish`** (`+0.037`), **`#11 elephant`** (`+0.036`), **`#12 shark`** (`+0.036`): Single-contour jagged or looped ink doodles lacking recognizable eyes, limbs, or internal multi-part anatomy. CLIP ViT-B/16 over-rewards these white-paper ink strokes relative to abstract controls.

### 4.2 Before → After 80-Gen Exaptation + 2×2 Weight-Sweep Check ([`picbreeder_basis_exapted_512.png`](file:///c:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_picbreeder_basis/picbreeder_basis_exapted_512.png))
1. **`#1 apple` (`u_detail +0.0415 -> +0.0528`):**
   - **Before → After:** Visually almost unchanged — the crisp black-ink apple outline tightened subtly and acquired a faint pink blush on the right edge, remaining essentially monochrome line art rather than gaining filled interior detail.
   - **2×2 Weight Sweep (Standout Finding):** Sweeping `W1 n214->n5(sigmoid)` to `dw = +1.2` **instantly fills the exact interior of the black-ink apple outline with a luminous, clean red glow** (`Hspan=0.10`, `1/6` hue sector, `clean`), while `dw = -1.2` fills the exterior background red (`Hspan=0.17`, `1/6`, `clean`) — **zero rainbow corona banding!** Sweeping `W2 n2->n8(cos)` to `dw = -1.2` cleanly articulates an inner ink circle (`Hspan=0.00`, `clean`). This proves the Picbreeder-exact UFR *does* encode a clean, disentangled color-fill axis right next to the monochrome optimum — CLIP simply didn't require turning `W1` positive because the black-and-white outline already scored `+0.0528`!
2. **`#2 wolf face` (`u_detail +0.0532 -> +0.0593`):**
   - **Before → After:** Despite the highest numerical `u_detail_eot` (`+0.0593`) observed across Phases 11–12B, visually this is **NOT a recognizable frontal wolf face** — both Before and After look like a single asymmetric black-ink arch with jagged claw/fang tips on white paper.
   - **2×2 Weight Sweep:** Clean structural ink articulation with zero color artifacts (`Hspan=0.00`, `0/6`, `clean` across all 4 tiles); `W1 n8->n128(cos) dw=+1.2` morphs the arch into a markedly more bilaterally symmetric dual-fang crest (`L_sym` drops `1.449 -> 1.08`), while `W2 n1->n182(gaussian) dw=-1.2` closes the jaw into a clean loop.

---

## 5. Actionable Design Takeaways for Future Phases

1. **Best of Both Worlds (Hybrid Color/Symmetry Prior):** `picbreeder_hsv` solves HSV rainbow corona banding and unlocks crisp graphic contours (`+22.9%` niches, `2.78×` positive winner rate), **but** `clip(s, 0, 1)` + `clip(|v|, 0, 1)` causes a **92.5% achromatic line-art local optimum** under CLIP alone (which bypasses dark-silhouette negatives and removes `abs(x)` bilateral symmetry).
2. **Concrete Fix for Next Iteration:** Keep the zero-centered `[-1, 1]` Picbreeder activations and `picbreeder_hsv` (for clean zero-corona weight sweeps!), **but** (a) re-include `abs` OR add a gentle bilateral-symmetry prior for iconic multi-part objects, (b) add `"a plain black and white line sketch on white"` / `"a minimal monochrome outline"` to `ANTI_SILHOUETTE_NEGATIVE_PROMPTS`, and (c) bias `raw_s` initialization slightly positive (`+0.35`) or add a mild chromatic-saturation floor during Exaptation Bursts so CLIP explores the clean single-hue fills (like `apple W1 dw=+1.2`!) already latent in the Picbreeder-exact UFR.

---

## 6. Artifacts & Verification
- **Experiment Script:** [`scripts/run_picbreeder_basis_branching.py`](file:///c:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/scripts/run_picbreeder_basis_branching.py)
- **Top-12 `512×512` Showcase:** [`outputs/phase12_picbreeder_basis/picbreeder_basis_showcase_512.png`](file:///c:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_picbreeder_basis/picbreeder_basis_showcase_512.png)
- **Exaptation + 2×2 Weight-Sweep Poster (`512×512`):** [`outputs/phase12_picbreeder_basis/picbreeder_basis_exapted_512.png`](file:///c:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_picbreeder_basis/picbreeder_basis_exapted_512.png)
- **Full Quantitative Summary:** [`outputs/phase12_picbreeder_basis/summary.json`](file:///c:/Users/chris%20and%20christine/Desktop/EFE_Picbreeder/outputs/phase12_picbreeder_basis/summary.json)
- **Core Module Isolation:** Zero edits made to `src/` or `Research/`.
