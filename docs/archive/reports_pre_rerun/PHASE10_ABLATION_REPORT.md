> **Audit Remediation Notice (2026-12-09):** This report is a historical pre-remediation snapshot generated prior to commit `03d568b` and the subsequent Round-2 visual-package fixes (`D1`, `D2`, `D3`, `B1`, `B2`, `C4`, `C5`, `H1`-`H5`). On-disk summary dispersion in this snapshot used `ddof=0` prior to the `ddof=1` fix, and post-remediation evaluations supersede these historical tables; see `outputs/wave_c_p1_reverify/` and the updated Paper 1 manuscript.

# Phase 10E Controlled 5-Seed Ablation Report: Isolating BALD Epistemic Value & EoT Pragmatic Hardening

## Executive Summary

To causally isolate **DINOv2 BALD epistemic repulsion** and **Expectation-over-Transformations (EoT) CLIP pragmatic hardening** from the 64-concept `MultiNicheBranchingArchive` itself (Innovation-Engines / MAP-Elites confound) on the clean post-Wave 2/3 codebase (fixed NEAT crossover, banned `OUTPUT -> *` connections, fixed branching elitism, and Wave 3 fast paths), we ran a matched **3-condition × 5-seed (`[42, 137, 256, 512, 1024]`) × 200-generation** controlled ablation (`15` runs, `9,600` evaluations/run, `144,000` total evaluations; `82.06 min` total wall time on 3 pinned CPU threads + `interop=1`, `cpu_bf16=True`, `ViT-B/32`, `112×112`, `pop_size=48`, `M=12`, HSV, `jitter_views=1`):

- **`Control A (No BALD)`**: `lambda_epi=0.0, lambda_prag=1.0, use_eot=True, gamma_amb=50.0` (64-concept MAP-Elites / Innovation-Engines branching baseline with EoT pragmatic prior, **no BALD**; uses Wave 3 `8×` DINOv2 population-skip fast path, `283.1 ± 31.7 s/run`).
- **`Control B (No EoT)`**: `lambda_epi=1.0, lambda_prag=1.0, use_eot=False, gamma_amb=0.0` (DINOv2 BALD + 64-concept branching with **single-view unperturbed CLIP** pragmatic prior, **no CLIP EoT**; uses Wave 3 `2×` single-view CLIP fast path, `257.7 ± 38.2 s/run`).
- **`Full EoT-EFE`**: `lambda_epi=1.0, lambda_prag=1.0, use_eot=True, gamma_amb=50.0` (Full Phase 10 EoT-Hardened Semantic EFE + Multi-Niche Branching, `355.3 ± 44.4 s/run`).

Every run (`15/15`) was evaluated uniformly at completion under the **exact same evaluators**:
1. **2-view EoT** (`jitter_views=1`, `gamma_amb=50.0`) & **5-view EoT spatial-jitter stress test** (`jitter_views=5`, `gamma_amb=50.0`),
2. **Multi-scale native resolution invariance audit** (`64×64`, `112×112`, `224×224`),
3. **Detail-aware anti-silhouette EoT critic (`u_detail_eot`)** and raw Top-1 exploit ratios,
4. **Top-8 visual clone clustering** (DINOv2 & CLIP pairwise similarity / connected components),
5. **Archive DINOv2 & CLIP eRank / KoLeo entropy**, late revisit rate ($\Delta t \ge 10$), and NEAT topology complexity, and
6. **Kumar-exact Phase 8 `LayerizedCPPN` UFR audit** on the Top-3 diverse elites per run (**15 elites per condition**, `45` total, `16` basis-agnostic layer-column sweeps each, lossless `max_abs_diff <= 7.33e-6` across all 45 elites).

All paired comparisons report exact paired seed win counts (`k/5`), exact two-sided sign-flip permutation p-values (`2^5 = 32` sign assignments; minimum attainable two-sided $p = 2/32 = 0.0625$ for a unanimous `5/5` sweep), 10,000-resample paired bootstrap 95% confidence intervals on the mean difference, and ratios computed strictly from raw unrounded floats.

### Core Findings (Orthogonal Causal Decomposition)

1. **BALD Epistemic Value (`Full EoT-EFE` vs. `Control A: No BALD`) is decisively responsible for open-ended niche discovery, representation diversity, anti-collapse exploration, and CPPN complexification (unanimous `5/5` seeds, $p = 0.0625$):**
   - **Unique 2-View EoT Concept Niches (of 64)**: **`39.0 ± 5.0`** vs. **`28.8 ± 5.7`** (**`1.354×`**, `+10.2` niches / `+35.4%`, **5/5 seeds**, $p = 0.0625$, 95% CI `[+5.4, +15.8]`). Under 5-view stress: **`39.0 ± 5.0`** vs. **`27.8 ± 6.0`** (**`1.403×`**, `+11.2`, **5/5 seeds**, $p = 0.0625$, CI `[+6.2, +18.0]`).
   - **Final DINOv2 Archive eRank (2,400 winners)**: **`102.87 ± 1.42`** vs. **`52.56 ± 17.98`** (**`1.957×`**, `+50.31`, **5/5 seeds**, $p = 0.0625$, CI `[+39.05, +68.63]`).
   - **Final CLIP Archive eRank (2,400 winners)**: **`59.34 ± 2.01`** vs. **`28.07 ± 10.21`** (**`2.114×`**, `+31.27`, **5/5 seeds**, $p = 0.0625$, CI `[+22.01, +41.69]`).
   - **Archive KoLeo Entropy**: DINOv2 **`-0.612 ± 0.036`** vs. **`-3.220 ± 0.842`** (`+2.608` nats, **5/5**, $p = 0.0625$, CI `[+2.122, +3.473]`); CLIP **`-1.573 ± 0.040`** vs. **`-3.977 ± 1.166`** (`+2.404` nats, **5/5**, $p = 0.0625$, CI `[+1.695, +3.617]`).
   - **Mean Late Revisit Rate ($\Delta t \ge 10$)**: **`0.00026 ± 0.00035`** (exact `0.0000` on 3/5 seeds) vs. **`0.1810 ± 0.1343`** (**`687.7×` lower**, `-99.85%`, **5/5 seeds**, $p = 0.0625$, CI `[-0.3155, -0.0982]`). Without BALD, Seed 512 collapsed to `44.6%` revisit rate and DINOv2 eRank `17.2` (`23` niches), and every single `Control A` seed revisited `7.7%–44.6%`.
   - **Top-8 Visual Clone Collapse & Diversity**: `Full` lowers Top-8 mean pairwise CLIP cosine on **5/5 seeds** (`0.827` vs. `0.853`, $p = 0.0625$, CI `[-0.0410, -0.0093]`), raises unique CLIP clusters (`@0.90`) **`1.60×`** (`6.4` vs. `4.0`, 4/5, CI `[+0.4, +4.0]`), raises Top-8 CLIP eRank (`6.13` vs. `5.54`, 4/5, CI `[+0.05, +1.17]`), and achieves `8.0/8` strict unique DINOv2 elites (`@0.80` & `@0.85`) on 5/5 seeds while reducing loose DINOv2 clones (`@0.70`: `1.6` vs. `3.0` clones; `Control A` collapsed to `2/8` unique clusters on Seed 1024 and `3/8` on Seed 256).
   - **NEAT Complexification & Internal Latent Maps**: Without BALD, `Control A` stagnates near minimal Gen-0 topologies (`11.08 ± 1.17 N / 16.67 ± 2.10 E / depth 4.07`), whereas `Full` complexifies cleanly to **`18.69 ± 2.13 N / 35.01 ± 6.39 E / depth 6.82`** (`1.686×` nodes, `2.100×` edges, **5/5 seeds**, $p = 0.0625$), doubling absolute UFR novel latent maps (`7.13` vs. `3.40`, **`2.098×`**, **5/5 seeds**, $p = 0.0625$, CI `[+2.47, +5.33]`) and lifting peak `top8_max_u_detail_eot` by `+21.4%` (`+0.0426` vs. `+0.0351`, 4/5, CI `[+0.0017, +0.0136]`).
   - **Honest trade-off vs. `Control A`**: Because `Control A` spends 100% of selection pressure hill-climbing `u_EoT` on shallow 11-node smooth gradients, it attains higher final-population positive-margin fraction (`27.9%` vs. `7.5%`, 0/5), higher 5-view mean archive margin (`+0.0160` vs. `+0.0139`, 0/5), smaller multi-scale worst drop (`0.00160` vs. `0.00286`, 0/5), and lower UFR mid-sweep jitter (`0.0033` vs. `0.0050`, 1/5 — reflecting its tiny `3.6`-hidden-node circuits).

2. **CLIP EoT Pragmatic Hardening (`Full EoT-EFE` vs. `Control B: No EoT`) acts specifically as a precision sub-pixel & multi-scale stabilizer, false-positive filter, and UFR hidden-symmetry regularizer on the clean post-Wave 2/3 codebase:**
   - **Uniform 2-View EoT Elite Survival & False-Positive Elimination**: **`99.82% ± 0.36%`** (exact `100.0%` on 4/5 seeds; 1 boundary elite on Seed 512) vs. **`98.73% ± 0.87%`** (**4/5 wins, 1 tie, 0 losses**, $p = 0.1250$, 95% CI **`[+0.24 pp, +1.95 pp]`** — excludes zero), cutting 2-view archive false-positive admissions **`7.06×`** (`0.18%` vs. `1.27%`).
   - **Sub-Pixel & Multi-Scale Margin Stability**: `Full` cuts **Top-8 2-view sub-pixel margin drop `3.24×`** (`0.00037` vs. `0.00119`, `-69.1%`, **4/5 seeds**, 95% CI **`[-0.00177, -0.00006]`** — excludes zero), cuts full-archive 2-view sub-pixel drop **`1.81×`** (`0.00035` vs. `0.00063`, 4/5), cuts full-archive 5-view stress drop **`1.62×`** (`0.00061` vs. `0.00098`, 4/5), cuts Top-8 multi-scale worst-resolution drop (`64/112/224`) **`1.50×`** (`0.00297` vs. `0.00446`, 4/5), and cuts raw Top-1 2-view / 5-view exploit drop ratios **`3.40×` / `1.59×`** (`0.94%` vs. `3.21%`; `3.70%` vs. `5.88%`).
   - **CLIP Archive eRank & UFR Hidden Symmetry**: `Full` achieves **`+3.36%`** higher CLIP archive eRank (`59.34 ± 2.01` vs. `57.41 ± 2.06`, **4/5 seeds**, 95% CI **`[+0.93, +2.88]`** — excludes zero), **unanimously cleaner basis-independent UFR PCA hidden symmetry energy `L_sym`** (`1.164` vs. `1.317`, `-11.6%`, **5/5 seeds**, $p = 0.0625$, CI **`[-0.261, -0.056]`**), cleaner raw hidden symmetry (`1.168` vs. `1.279`, 4/5, CI `[-0.222, -0.024]`), and `2.6×` tighter edge-count variance (`35.0 ± 6.4` vs. `41.9 ± 16.7` edges, preventing structural bloat like `Control B` Seed 1024's `29.1 N / 63.6 E`).
   - **Important Honest Mechanistic Finding (Why `Control B` Narrowed the Gap Post-Wave 2/3)**: Unlike the pre-fix 3-seed run (where broken NEAT crossover and `OUTPUT -> *` cycles caused `Control B` to admit `4.5%` false positives and drop 2 niches/seed on 3/3 seeds), on the clean post-Wave 2/3 DAG codebase **`Control B` still benefits from DINOv2 BALD's `alpha_jit=2.0` spatial-jitter suppression**. Consequently, `Control B` already avoids gross aliasing (`98.73%` 2v survival, `98.11%` 5v survival) and — because CLIP EoT's `gamma_amb=50` variance penalty slightly damps high-contrast edges at coarse `ViT-B/32` resolution — **`Control B` attains higher `top8_mean_u_detail_eot`** (`+0.0209` vs. `+0.0146`, Full wins 1/5, CI `[-0.0108, -0.0009]`), slightly higher Top-8 DINOv2 cluster diversity at `@0.70` (`7.8/8` vs. `6.4/8`, Full wins 0/5 + 1 tie), and slightly higher DINOv2 KoLeo (`-0.551` vs. `-0.612`, 0/5), while tying on EoT-verified niche count (`39.0` vs. `39.6`, $p = 0.8750$) and DINOv2 eRank (`102.87` vs. `104.85`, $p = 0.3125$).

---

## 1. Complete 5-Seed (`[42, 137, 256, 512, 1024]`) Quantitative Comparison (Table 3)

All aggregate values are **5-seed `mean ± std`** (`ddof=0`, matching `phase10_ablation_curves.png` and primary `std` in `outputs/phase10_ablation_5seed/summary.json`; sample `ddof=1` SDs equal `1.1180×` `ddof=0` and are stored in both `summary.json` and `summary.csv`). Paired statistics report `wins/5` (`ties`), exact two-sided `2^5 = 32` sign-flip permutation $p$, and 10,000-resample paired bootstrap 95% CI on `Full − Control`.

| Metric (5-Seed `mean ± std`, 200 Gens) | Control A: No BALD (`λ_epi=0`, EoT) | Control B: No EoT (BALD, 1-View) | **Full EoT-EFE** (`λ_epi=1`, EoT) | Full vs. A (`Wins`, `p`, 95% CI) | Full vs. B (`Wins`, `p`, 95% CI) |
|---|---:|---:|---:|:---:|:---:|
| **Uniform 2v EoT Positive Niches (of 64) ↑** | `28.8 ± 5.7` | **`39.6 ± 3.5`** | `39.0 ± 5.0` | **5/5**, `p=0.0625`, `[+5.4, +15.8]` (**`1.35×`**) | 1/5 (1t), `p=0.8750`, `[-3.8, +3.4]` |
| Raw Internal Niches (before uniform EoT) ↑ | `28.8 ± 5.7` | **`40.2 ± 3.9`** | `39.0 ± 5.0` | **5/5**, `p=0.0625`, `[+5.4, +15.8]` | 1/5, `p=0.6250`, `[-4.0, +2.6]` |
| **5v Stress Positive Niches (of 64) ↑** | `27.8 ± 6.0` | **`39.4 ± 3.6`** | `39.0 ± 5.0` | **5/5**, `p=0.0625`, `[+6.2, +18.0]` (**`1.40×`**) | 1/5 (1t), `p=1.0000`, `[-3.6, +4.0]` |
| **Uniform 2v EoT Elite Survival % ↑** | `99.53% ± 0.94%` | `98.73% ± 0.87%` | **`99.82% ± 0.36%`** | 1/5 (3t), `p=1.0000`, `[-0.54, +1.41]` pp | **4/5 (1t)**, `p=0.1250`, **`[+0.24, +1.95]` pp** |
| **2v Archive False-Positive Rate ↓** | `0.47% ± 0.94%` | `1.27% ± 0.87%` | **`0.18% ± 0.36%`** | 1/5 (3t), `p=1.0000`, `[-1.41, +0.54]` pp | **4/5 (1t)**, `p=0.1250`, **`[-1.95, -0.24]` pp** (**`7.06×` ↓**) |
| **5v Stress Elite Survival % ↑** | `98.14% ± 2.14%` | `98.11% ± 1.13%` | **`98.44% ± 0.60%`** | 3/5, `p=0.7500`, `[-1.58, +2.39]` pp | 2/5, `p=0.8125`, `[-1.07, +1.73]` pp |
| **Multi-Scale (`64/112/224`) Survival % ↑** | **`93.86% ± 2.12%`** | `89.43% ± 1.05%` | `89.25% ± 3.78%` | 1/5, `p=0.1250`, `[-7.64, -1.36]` pp | 2/5, `p=0.9375`, `[-4.25, +3.99]` pp |
| Archive Mean Top-Niche 2v EoT Margin ↑ | **`+0.0177 ± 0.0019`** | `+0.0165 ± 0.0005` | `+0.0160 ± 0.0022` | 2/5, `p=0.2500`, `[-0.0037, +0.0003]` | 1/5, `p=0.6875`, `[-0.0020, +0.0013]` |
| Top-8 Diverse Mean 2v EoT Margin ↑ | `+0.0314 ± 0.0036` | **`+0.0317 ± 0.0030`** | `+0.0302 ± 0.0030` | 2/5, `p=0.5625`, `[-0.0037, +0.0011]` | 1/5, `p=0.3125`, `[-0.0037, +0.0003]` |
| 5v Stress Mean Archive EoT Margin ↑ | **`+0.0160 ± 0.0017`** | `+0.0138 ± 0.0007` | `+0.0139 ± 0.0016` | 0/5, `p=0.0625`, `[-0.0032, -0.0010]` | 3/5, `p=0.8125`, `[-0.0011, +0.0012]` |
| **Sub-Pixel Drop (Archive 1v → 2v) ↓** | **`0.00011 ± 0.00016`** | `0.00063 ± 0.00015` | `0.00035 ± 0.00031` | 2/5, `p=0.3750`, `[-0.00008, +0.00063]` | **4/5**, `p=0.1875`, `[-0.00059, +0.00009]` (**`1.81×` ↓**) |
| **Sub-Pixel Drop (Top-8 1v → 2v) ↓** | **`-0.00015 ± 0.00049`** | `0.00119 ± 0.00056` | `0.00037 ± 0.00063` | 2/5, `p=0.5000`, `[-0.00032, +0.00147]` | **4/5**, `p=0.1875`, **`[-0.00177, -0.00006]`** (**`3.24×` ↓**) |
| **Sub-Pixel Drop (Archive 1v → 5v) ↓** | **`0.00030 ± 0.00018`** | `0.00098 ± 0.00020` | `0.00061 ± 0.00043` | 2/5, `p=0.3750`, `[-0.00008, +0.00078]` | **4/5**, `p=0.1875`, `[-0.00076, +0.00010]` (**`1.62×` ↓**) |
| **Multi-Scale Drop (Archive Worst) ↓** | **`0.00160 ± 0.00046`** | `0.00309 ± 0.00071` | `0.00286 ± 0.00073` | 0/5, `p=0.0625`, `[+0.00070, +0.00183]` | 3/5, `p=0.7500`, `[-0.00137, +0.00079]` (`1.08×` ↓) |
| **Multi-Scale Drop (Top-8 Worst) ↓** | **`0.00155 ± 0.00065`** | `0.00446 ± 0.00167` | `0.00297 ± 0.00122` | 1/5, `p=0.1250`, `[+0.00033, +0.00250]` | **4/5**, `p=0.3750`, `[-0.00378, +0.00090]` (**`1.50×` ↓**) |
| **Mean Top-8 `u_detail_eot` ↑** | `+0.0143 ± 0.0075` | **`+0.0209 ± 0.0034`** | `+0.0146 ± 0.0037` | 3/5, `p=0.9375`, `[-0.0056, +0.0063]` | 1/5, `p=0.1875`, `[-0.0108, -0.0009]` |
| **Max Top-8 `u_detail_eot` ↑** | `+0.0351 ± 0.0047` | `+0.0413 ± 0.0052` | **`+0.0426 ± 0.0037`** | **4/5**, `p=0.1250`, **`[+0.0017, +0.0136]`** | 2/5, `p=0.7500`, `[-0.0031, +0.0066]` |
| **Raw Top-1 2v Exploit Drop Ratio ↓** | `2.68% ± 2.04%` | `3.21% ± 3.52%` | **`0.94% ± 4.13%`** | 3/5, `p=0.3125`, `[-4.20, +0.44]` pp (`2.84×` ↓) | 3/5, `p=0.3750`, `[-6.33, +1.83]` pp (**`3.40×` ↓**) |
| **Raw Top-1 5v Exploit Drop Ratio ↓** | `4.10% ± 3.29%` | `5.88% ± 4.06%` | **`3.70% ± 5.80%`** | 2/5, `p=0.8125`, `[-3.17, +1.68]` pp | 3/5, `p=0.4375`, `[-6.16, +2.26]` pp (`1.59×` ↓) |
| **Top-8 Unique Visual Clusters (DINO `@0.70`) ↑** | `5.0 ± 2.3` (`3.0` clones) | **`7.8 ± 0.4`** (`0.2` clones) | `6.4 ± 1.4` (`1.6` clones) | 3/5 (1t), `p=0.5000`, `[-1.6, +4.4]` | 0/5 (1t), `p=0.1250`, `[-2.8, -0.4]` |
| **Top-8 Strict Unique Elites (DINO `@0.80` / `@0.85`) ↑** | `7.2 ± 1.2` / `7.6 ± 0.8` | **`8.0 ± 0.0` / `8.0 ± 0.0`** | **`8.0 ± 0.0` / `8.0 ± 0.0`** | 2/5 (3t) / 1/5 (4t) | 5/5 ties |
| **Top-8 Unique CLIP Clusters (`@0.90`) ↑** | `4.0 ± 2.1` | **`6.4 ± 1.9`** | **`6.4 ± 1.4`** | **4/5**, `p=0.1875`, **`[+0.4, +4.0]`** (**`1.60×`**) | 2/5, `p=1.0000`, `[-2.2, +2.6]` |
| **Top-8 Mean Pairwise CLIP Cosine ↓** | `0.853 ± 0.018` | **`0.821 ± 0.024`** | `0.827 ± 0.018` | **5/5**, `p=0.0625`, **`[-0.0410, -0.0093]`** | 2/5, `p=0.6250`, `[-0.0159, +0.0254]` |
| **Final DINOv2 Archive eRank (2,400 winners) ↑** | `52.56 ± 17.98` | **`104.85 ± 2.24`** | `102.87 ± 1.42` | **5/5**, `p=0.0625`, **`[+39.05, +68.63]`** (**`1.96×`**) | 1/5, `p=0.3125`, `[-4.33, +0.72]` |
| **Final DINOv2 Archive KoLeo Entropy ↑** | `-3.220 ± 0.842` | **`-0.551 ± 0.019`** | `-0.612 ± 0.036` | **5/5**, `p=0.0625`, **`[+2.122, +3.473]`** | 0/5, `p=0.0625`, `[-0.084, -0.034]` |
| **Final CLIP Archive eRank (2,400 winners) ↑** | `28.07 ± 10.21` | `57.41 ± 2.06` | **`59.34 ± 2.01`** | **5/5**, `p=0.0625`, **`[+22.01, +41.69]`** (**`2.11×`**) | **4/5**, `p=0.1250`, **`[+0.93, +2.88]`** (`+3.4%`) |
| **Final CLIP Archive KoLeo Entropy ↑** | `-3.977 ± 1.166` | **`-1.525 ± 0.021`** | `-1.573 ± 0.040` | **5/5**, `p=0.0625`, **`[+1.695, +3.617]`** | 1/5, `p=0.1250`, `[-0.083, -0.006]` |
| **Niche-Elites DINOv2 / CLIP eRank ↑** | `18.61 / 16.06` | **`27.33 / 22.26`** | `26.02 / 21.90` | **5/5** (`p=0.0625`) / **5/5** (`p=0.0625`) | 1/5 / 2/5 |
| **Mean Late Revisit Rate ($\Delta t \ge 10$) ↓** | `0.1810 ± 0.1343` | **`0.0000 ± 0.0000`** | `0.00026 ± 0.00035` | **5/5**, `p=0.0625`, **`[-0.3155, -0.0982]`** (**`687.7×` ↓**) | 0/5 (3t), `p=0.5000`, `[0.0000, +0.0006]` |
| **Final Pop Topology (`Nodes / Conns / Depth`)** | `11.1 / 16.7 / 4.1` | `20.2 / 41.9 / 7.0` | `18.7 / 35.0 / 6.8` | **5/5** (`N`, `E`, `p=0.0625`); 4/5 (`D`) | `2.7×` / `2.6×` tighter `N`/`E` SD |
| Wall Time / 200-Gen Run (s, 3 pinned CPU threads) | `283.1 ± 31.7` | **`257.7 ± 38.2`** | `355.3 ± 44.4` | Wave 3 `8×` DINO skip | Wave 3 `2×` CLIP skip |

---

## 2. Per-Seed Breakdown (`[42, 137, 256, 512, 1024]`)

Every `Control A` seed suffers elevated late revisit (`7.7%–44.6%`), shallow frozen topologies (`9.3–12.4` nodes), and collapsed DINOv2/CLIP eRank (culminating in catastrophic collapse on Seed 512: `44.6%` revisit, DINOv2 eRank `17.2`, CLIP eRank `11.5`; and severe Top-8 visual clone collapse on Seed 1024 `2/8` and Seed 256 `3/8` DINOv2 clusters). Both BALD conditions eliminate revisit collapse across **5/5 seeds** (`<= 0.09%`), while `Full EoT-EFE` eliminates `Control B`'s 2-view false-positive niche drops (`4/5` seeds at exact `100.0%` 2-view survival vs. `Control B` losing elites on `4/5` seeds, including `-2` niches on Seed 1024 and `-1` on Seed 512).

| Regime | Seed | Raw → 2v EoT Niches | 2v / 5v Surv % | Top-8 2v EoT | Top-8 `u_detail_eot` | 2v / 5v Drop ↓ | MS Worst Drop ↓ | DINO / CLIP eRank | Late Rev ↓ | Top-8 Clust (D`.70`/C`.90`) | Final `N / E` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `control_a_no_bald` | 42 | 21 → 21 | 100.0 / 100.0 | +0.0274 | +0.0159 | `0.00008 / 0.00014` | `0.00109` | `64.5 / 29.5` | `0.1197` | `8/8` / `3/8` | `9.3 / 15.1` |
| `control_a_no_bald` | 137 | 34 → 34 | 97.6 / 97.6 | +0.0337 | +0.0238 | `-0.00005 / 0.00011` | `0.00136` | `64.3 / 41.3` | `0.0768` | `5/8` / `8/8` | `12.4 / 15.9` |
| `control_a_no_bald` | 256 | 35 → 35 | 100.0 / 98.8 | +0.0333 | +0.0023 | `0.00027 / 0.00047` | `0.00185` | `61.1 / 34.9` | `0.1180` | **`3/8`** / `2/8` | `10.3 / 14.8` |
| `control_a_no_bald` | 512 | 23 → 23 | 100.0 / 94.2 | +0.0268 | +0.0101 | `0.00032 / 0.00056` | `0.00238` | **`17.2 / 11.5`** | **`0.4461`** | `7/8` / `4/8` | `12.2 / 20.6` |
| `control_a_no_bald` | 1024 | 31 → 31 | 100.0 / 100.0 | +0.0357 | +0.0194 | `-0.00008 / 0.00024` | `0.00131` | `55.7 / 23.2` | `0.1443` | **`2/8`** / `3/8` | `11.2 / 17.1` |
| `control_b_no_eot` | 42 | 35 → 35 | 100.0 / 98.9 | +0.0290 | +0.0231 | `0.00083 / 0.00110` | `0.00403` | `105.0 / 54.3` | `0.0000` | `8/8` / `7/8` | `24.0 / 55.6` |
| `control_b_no_eot` | 137 | 41 → 41 | 99.0 / 97.1 | +0.0342 | +0.0144 | `0.00053 / 0.00090` | `0.00294` | `102.2 / 56.1` | `0.0000` | `7/8` / `6/8` | `19.4 / 43.6` |
| `control_b_no_eot` | 256 | 42 → 42 | 98.2 / 96.4 | +0.0364 | +0.0227 | `0.00048 / 0.00081` | `0.00237` | `103.3 / 58.0` | `0.0000` | `8/8` / `8/8` | `15.2 / 27.1` |
| `control_b_no_eot` | 512 | 37 → 36 | 99.0 / 99.0 | +0.0289 | +0.0236 | `0.00051 / 0.00079` | `0.00232` | `104.9 / 60.3` | `0.0000` | `8/8` / `3/8` | `13.2 / 19.5` |
| `control_b_no_eot` | 1024 | 46 → 44 | 97.4 / 99.1 | +0.0302 | +0.0206 | `0.00080 / 0.00132` | `0.00381` | `108.8 / 58.3` | `0.0000` | `8/8` / `8/8` | `29.1 / 63.6` |
| `full_eot_efe` | 42 | 30 → 30 | 100.0 / 98.6 | +0.0269 | +0.0208 | `0.00004 / 0.00009` | `0.00167` | `101.0 / 56.8` | `0.0000` | `4/8` / `4/8` | `17.4 / 33.3` |
| `full_eot_efe` | 137 | 40 → 40 | 100.0 / 99.1 | +0.0355 | +0.0169 | `0.00090 / 0.00133` | `0.00246` | `105.1 / 59.5` | `0.0009` | `6/8` / `7/8` | `15.8 / 24.5` |
| `full_eot_efe` | 256 | 38 → 38 | 100.0 / 98.9 | +0.0310 | +0.0129 | `0.00006 / 0.00026` | `0.00362` | `101.8 / 58.0` | `0.0000` | `7/8` / `6/8` | `22.2 / 43.8` |
| `full_eot_efe` | 512 | 43 → 43 | 99.1 / 98.2 | +0.0279 | +0.0107 | `0.00041 / 0.00066` | `0.00300` | `103.7 / 62.8` | `0.0000` | `7/8` / `8/8` | `19.4 / 38.6` |
| `full_eot_efe` | 1024 | 44 → 44 | 100.0 / 97.4 | +0.0299 | +0.0119 | `0.00033 / 0.00069` | `0.00355` | `102.7 / 59.6` | `0.0004` | `8/8` / `7/8` | `18.7 / 34.9` |

---

## 3. Kumar-Exact `LayerizedCPPN` UFR Audit (Top-3 Diverse Elites × 5 Seeds = 15 Elites / Condition)

All **45 audited elites** (`15` per condition) ported losslessly to `LayerizedCPPN` (`max_abs_diff <= 7.33e-6` overall; `<= 3.01e-6` across all 15 `Full EoT-EFE` elites) and were audited with 16 basis-agnostic layer-column sweeps (`[-1.5, +1.5]`, 17 steps, DINOv2 ViT-S/14 CPU BF16). Table shows pooled 15-elite `mean ± std` (`ddof=0`) alongside seed-level paired tests (`5` matched seeds):

| UFR Metric (Pooled 15 Elites / Condition) | Control A: No BALD | Control B: No EoT | **Full EoT-EFE** | Full vs. A (Seed Wins, `p`, CI) | Full vs. B (Seed Wins, `p`, CI) |
|---|---:|---:|---:|:---:|:---:|
| Layerize Max Abs Diff (worst of 15) ↓ | **`1.79e-6`** | `7.33e-6` | `3.01e-6` | Lossless (`< 1e-5`) | Lossless (`< 1e-5`) |
| Audited Elite Nodes / Hidden Nodes | `10.6 ± 1.4 / 3.6` | `16.8 ± 4.4 / 9.8` | `16.7 ± 3.9 / 9.7` | `+6.13 N` (**5/5** larger, `p=0.0625`) | Matched (`-0.07 N`, `p=1.0000`) |
| **Active Connections (`num_enabled_conns`)** | `17.1 ± 3.0` | `32.2 ± 11.1` | `32.5 ± 12.2` | **`1.91×`** (**5/5** larger, `p=0.0625`) | Matched (`+0.33 E`, `p=1.0000`) |
| **Topological Depth (`max_depth`)** | `3.6 ± 1.2` | `6.7 ± 2.1` | `6.2 ± 1.8` | **`1.72×`** (**5/5** deeper, `p=0.0625`) | `-0.53` (`p=0.7500`) |
| **Absolute Novel Latent Maps (`\|ρ\| ≤ 0.98`) ↑** | `3.40 ± 1.31` | **`7.47 ± 2.92`** | `7.13 ± 2.28` | **5/5**, `p=0.0625`, **`[+2.47, +5.33]`** (**`2.10×`**) | 2/5, `p=0.8125`, `[-2.87, +1.80]` |
| **Novel Latent Map Fraction (`\|ρ\| ≤ 0.98`)** | `28.9% ± 8.2%`* | `19.3% ± 6.7%` | **`20.4% ± 9.1%`** | 0/5 (`-8.4 pp`, shallow denominator*) | 2/5 (`+1.1 pp`), `p=0.7500` |
| **Raw Hidden Symmetry Energy `L_sym` ↓** | **`1.009 ± 0.375`** | `1.279 ± 0.364` | `1.168 ± 0.419` | 1/5, `p=0.4375`, `[-0.096, +0.440]` | **4/5**, `p=0.1250`, **`[-0.222, -0.024]`** |
| **PCA-Basis Hidden Symmetry Energy `L_sym` ↓** | **`1.163 ± 0.328`** | `1.317 ± 0.273` | **`1.164 ± 0.281`** | 2/5, `p=1.0000`, `[-0.178, +0.180]` | **5/5**, `p=0.0625`, **`[-0.261, -0.056]`** (**`-11.6%`**) |
| **Col-Sweep Active Straightness ↑** | `0.219 ± 0.049` | **`0.223 ± 0.056`** | `0.201 ± 0.059` | 2/5, `p=0.5000`, `[-0.063, +0.032]` | 2/5, `p=0.3750`, `[-0.067, +0.023]` |
| **Col-Sweep Symmetry Preservation ↑** | **`0.907 ± 0.061`** | `0.902 ± 0.048` | `0.880 ± 0.083` | 2/5, `p=0.3750`, `[-0.072, +0.018]` | 2/5, `p=0.4375`, `[-0.063, +0.021]` |
| **Col-Sweep Active Mid-Sweep Jitter ↓** | **`0.0033 ± 0.0012`** | `0.0044 ± 0.0022` | `0.0050 ± 0.0027` | 1/5, `p=0.1250`, `[+0.0004, +0.0030]` | 2/5, `p=0.5625`, `[-0.0007, +0.0022]` |
| **Col-Sweep Min Identity Retention ↑** | `0.757 ± 0.086` | `0.761 ± 0.057` | **`0.769 ± 0.042`** | 3/5, `p=0.6250`, `[-0.069, +0.089]` | 2/5, `p=0.8750`, `[-0.010, +0.036]` |

*\*Note on `Control A` novel-map fraction*: `Control A`'s `28.9%` fraction is an artifact of frozen shallow graphs (`3.6` hidden nodes, `~12` dense hidden slots, yielding only `3.4` novel maps), whereas both BALD regimes build deep hierarchical circuits (`9.7–9.8` hidden nodes, `depth 6.2–6.7`, `32+` active connections) that maintain high Kumar UFR internal compactness (`~19%–20%` novel-map fraction — `4×` leaner than dense SGD FER baselines at `80%–93%`) while computing **`2.10×` more novel internal feature maps** (`7.13` vs. `3.40`, **5/5 seeds**). Between the two equal-depth BALD regimes, CLIP EoT (`Full` vs. `Control B`) yields **unanimously cleaner basis-independent PCA hidden symmetry (`5/5`, `-11.6%`)** while straightness (`0.201` vs. `0.223`), symmetry preservation (`0.880` vs. `0.902`), and mid-sweep jitter (`0.0050` vs. `0.0044`) remain statistically indistinguishable (`p >= 0.375`).

---

## 4. Honest Comparison Against the Pre-Fix 3-Seed Run

Comparing the pre-Wave-2/3 3-seed ablation (`outputs/phase10_ablation/summary.json`, seeds `[42, 137, 256]`) against this clean post-Wave-2/3 5-seed study (`outputs/phase10_ablation_5seed/summary.json`, seeds `[42, 137, 256, 512, 1024]`) reveals two clear, informative shifts caused by Wave 1+2's NEAT crossover fix, banned `OUTPUT -> *` edges, and branching elitism fix:

| Metric | Pre-Fix 3-Seed (`A / B / Full`) | Post-Fix 5-Seed (`A / B / Full`) | Scientific Explanation |
|---|---:|---:|---|
| **2v EoT Positive Niches (of 64)** | `35.3 / 37.3 / 36.7` | **`28.8 / 39.6 / 39.0`** | Clean branching elitism + fixed crossover **strengthened BALD's niche advantage** from `+1.3` (2/3) to **`+10.2` (5/5, `1.35×`)** as `Control A` no longer piggybacked on corrupted crossover diversity. |
| **2v EoT Elite Survival %** | `100.0% / 95.5% / 100.0%` | **`99.5% / 98.7% / 99.8%`** | Banning `OUTPUT -> *` and fixing NEAT crossover eliminated most brittle high-frequency edge artifacts in `Control B`, lifting its 2v survival from `95.5%` → `98.7%`; `Full` still cuts 2v false positives **`7.06×`** (`0.18%` vs. `1.27%`, 4/5 + 1t). |
| **Sub-Pixel Drop (1v → 2v / 1v → 5v)** | `0.00013 / 0.00088 / 0.00037` | **`0.00011 / 0.00063 / 0.00035`** | `Full` preserves a consistent **`1.81×` archive / `3.24×` Top-8** 2v drop reduction and **`1.62×`** 5v drop reduction vs. `Control B` (`4/5` seeds). |
| **DINOv2 / CLIP Archive eRank** | `50.5 / 104.9 / 105.2` · `24.3 / 61.7 / 57.4` | **`52.6 / 104.8 / 102.9` · `28.1 / 57.4 / 59.3`** | `~2×` BALD diversity separation replicates identically across all 5 seeds; `Full` now also beats `Control B` on CLIP eRank (`4/5`, CI excludes 0). |
| **Late Revisit Rate ↓** | `0.279 / 0.0003 / 0.0003` | **`0.181 / 0.0000 / 0.0003`** | Replicates cleanly across 5/5 seeds (`687.7×` reduction vs. `Control A`). |
| **Final Pop Nodes / Conns** | `15.9 / 17.3 / 12.1` N | **`11.1 / 20.2 / 18.7`** N | Clean NEAT crossover unlocked genuine complexification in both BALD regimes (`18.7–20.2 N`) while exposing `Control A`'s structural stagnation (`11.1 N`). |
| **UFR Mid-Sweep Jitter ↓** | `0.0083 / 0.0043 / 0.0037` | **`0.0033 / 0.0044 / 0.0050`** | Pre-fix `Control A` had bloated `23.4N/57.4E` Seed-137 graphs with high jitter (`0.0083`); post-fix `Control A` froze at tiny `10.6N` graphs (`0.0033` jitter), while deeper `16.7N` `Full` graphs sit cleanly at `0.0050`. |

---

## 5. Honest Visual Inspection of Publication Figures

Both 5-seed publication figures were visually inspected directly:

- **5-Seed Ablation Curves (`mean ± 1 SD`)**: [phase10_ablation_curves.png](outputs/phase10_ablation_5seed/phase10_ablation_curves.png)
  - Crisp 4-panel rendering with zero overlapping labels or clipped error bars.
  - **Panel A** shows immediate, monotonic divergence in concept discovery after ~Gen 35: both BALD regimes climb cleanly to `39.0–39.6` EoT-verified niches while `Control A (No BALD)` stalls at `28.8 ± 5.7`.
  - **Panel B** delivers the starkest quantitative separation: DINOv2 eRank climbs tightly to `102.9 ± 1.4` (`Full`) and `104.8 ± 2.2` (`Control B`) vs. `52.6 ± 18.0` (`Control A`), while `Full` edges ahead of `Control B` on CLIP eRank (`59.3 ± 2.0` vs. `57.4 ± 2.1`).
  - **Panel C** contrasts `Control A`'s persistent revisit spikes (`0.181 ± 0.134`) and flat node count (`11.1 ± 1.2`) against flat-zero revisit (`0.000`) and smooth structural growth (`18.7–20.2` nodes) in both BALD regimes.
  - **Panel D** summarizes all `45` audited `LayerizedCPPN` elites (`15/regime`), showing matched symmetry preservation (`0.88–0.91`) and straightness (`0.20–0.22`) alongside `Control A`'s higher shallow-graph novel fraction (`0.29` vs. `0.19–0.20`) and lower shallow-graph jitter (`0.33` vs. `0.44–0.50 × 10^-2`).

- **Seed 42 Top-8 `256×256` Elite Showcase Comparison**: [phase10_ablation_showcases_seed42.png](outputs/phase10_ablation_5seed/phase10_ablation_showcases_seed42.png)
  - Crisp 3-row × 8-col dark-mode grid with concept, 2v EoT margin, `u_detail_eot`, generation, and topology cleanly legible on every tile.
  - **Row 1 — `Control A (No BALD)`** (`21` EoT niches, DINOv2 eRank `64.5`, Rev `0.120`, `Top-8 Clust: 8/8` DINO `@0.70`, `3/8` CLIP `@0.90`): **Severe low-complexity smooth-contour stagnation.** Every Top-8 elite is frozen at `9–10` nodes (`14–20` edges); four tiles (`#1 eye`, `#2 robot face`, `#3 human face`, `#6 alien face`) share the same soft mauve-pink concentric contour palette, and `#4 moon`, `#5 frog`, `#7 apple`, `#8 mushroom` are blurry gradient bands/arches (`0–1/8` marginally recognizable). Across other seeds, `Control A` degrades into overt clone collapse (`2/8` unique DINOv2 clusters on Seed 1024, `3/8` on Seed 256).
  - **Row 2 — `Control B (No EoT)`** (`35` EoT niches, DINOv2 eRank `105.0`, Rev `0.000`, `Top-8 Clust: 8/8`): **Strong visual palette diversity and ~4/8 recognizable stylized forms** (`#6 moon` razor-crisp red-ground crescent, `#5 bee` yellow-black striped body, `#7 vase` curved silver amphora, `#1 eye` misty dark pupil), alongside abstract textures (`#4 lion face` marble swirl, `#2 sword` vertical seam, `#3 strawberry`, `#8 human face`). Note the heavier structural bloat on late elites (`#6 moon` `24N/53E`, `#8 human face` `25N/60E`) and brittle crisp edges (`#6 moon` fails anti-silhouette check at `uDet -0.010`, and across 5 seeds `Control B` suffers `3.24×` larger Top-8 2v sub-pixel margin drop and `7.06×` higher 2v false-positive rate).
  - **Row 3 — `Full EoT-EFE`** (`30` EoT niches on Seed 42 — `Full`'s lowest-niche seed vs. `38–44` on Seeds 137–1024; DINOv2 eRank `101.0`, Rev `0.000`, `Top-8 Clust: 4/8` `@0.70` / `8/8` `@0.80`): **Clean, alias-free, compact topologies (`10–17` nodes, `15–32` edges, zero bloat)** with standout high-detail forms (`#1 apple` vivid chartreuse-green notched form achieving the row's highest `uDet +0.046`, `#2 eye` crisp cobalt-blue stylized eye `uDet +0.034`, `#4 frog` olive-green dome `uDet +0.032`, `#6 lion face` warm layered amber curves `uDet +0.038`). Honestly, on Seed 42 specifically, `Full`'s bottom-ranked tiles (`#5 human face`, `#7 robot face`, `#8 moon`) are softer red/tan abstract contours than `Control B`'s sharpest Seed 42 tiles (`#5 bee`, `#6 moon`, `#7 vase`), reflecting both Seed 42 variance and the `gamma_amb=50` sharpness trade-off at coarse `ViT-B/32` resolution.

---

## 6. Reproducibility & Artifacts

- **Ablation runner CLI**: [run_phase10_ablation.py](scripts/run_phase10_ablation.py)
  ```bash
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
    python scripts/run_phase10_ablation.py \
      --seeds 42 137 256 512 1024 --generations 200 \
      --output-dir outputs/phase10_ablation_5seed --num-threads 3 --device cpu --resume
  ```
- **5-Seed Data & Figures** (all paths repo-relative POSIX):
  - [summary.json](outputs/phase10_ablation_5seed/summary.json)
  - [summary.csv](outputs/phase10_ablation_5seed/summary.csv)
  - [phase10_ablation_curves.png](outputs/phase10_ablation_5seed/phase10_ablation_curves.png)
  - [phase10_ablation_showcases_seed42.png](outputs/phase10_ablation_5seed/phase10_ablation_showcases_seed42.png)
- **Prior Pre-Fix 3-Seed Baseline Archive (read-only reference)**:
  - [summary.json](outputs/phase10_ablation/summary.json)
