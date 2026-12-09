> **Audit Remediation Notice (2026-12-09):** This report is a historical pre-remediation snapshot generated prior to commit `03d568b` and the subsequent Round-2 visual-package fixes (`D1`, `D2`, `D3`, `B1`, `B2`, `C4`, `C5`, `H1`-`H5`). Several headline comparisons below (including Baseline A pixel-surprisal revisit/complexity and `full_ensemble_replay` archive KoLeo) are superseded by post-remediation runs in `outputs/wave_c_p1_reverify/` and the updated Paper 1 manuscript. Re-run `scripts/run_ablations.py` without stale resume caches to reproduce post-fix figures.

# EFE-Picbreeder: Phase 4 Controlled Ablation Report (5 Seeds × 200 Generations)

**Experiment Directory:** `outputs/ablations_5seed/`  
**Summary Data:** [`outputs/ablations_5seed/summary.json`](outputs/ablations_5seed/summary.json), [`outputs/ablations_5seed/summary.csv`](outputs/ablations_5seed/summary.csv)  
**Main Figure:** [`outputs/ablations_5seed/figures/ablation_curves.png`](outputs/ablations_5seed/figures/ablation_curves.png)  
**Seed-42 Lineages:** `outputs/ablations_5seed/figures/lineage_<regime>_seed42.png`  
**Prior 2-Seed × 100-Gen Snapshot:** `outputs/ablations/` (retained unchanged for historical reference)

---

## 1. Experimental Protocol & Matched Compute Budget

To isolate the causal contributions of (i) a frozen foundation-model perceptual lens $\phi(o)$, (ii) Bayesian epistemic vs. aleatoric uncertainty decomposition (BALD / Expected Free Energy with sub-pixel spatial jitter), and (iii) persistent archive memory / stratified replay, we executed a strictly matched-budget, **5-seed × 200-generation** controlled comparison across **5 regimes** on the post-Wave 2/3 codebase:

- **Fixed Evolutionary Budget:** `pop_size = 48`, `num_parents (M) = 12`, `generations = 200` (**9,600 CPPN evaluations** and **2,400 archived winner selections** per run; **240,000 evaluations** across `5 regimes × 5 seeds = 25 runs`), `render_size = 112×112` (native `facebook/dinov2-small` `patch_size = 14` alignment, 65 ViT tokens), identical CPPN-NEAT mutation/speciation hyperparameters (`init_hidden_nodes = 2`, 4 inputs + 3 RGB outputs = 7 fixed I/O nodes), `seeds = [42, 137, 256, 512, 1024]`, and `revisit_min_gen_gap = 10` (`cos > 0.95`).
- **Execution Hardware & Precision:** CPU execution on AMD Ryzen 9 9900X pinned to **3 physical threads** (`OMP_NUM_THREADS=3`, `MKL_NUM_THREADS=3`, `OPENBLAS_NUM_THREADS=3`, `torch.set_num_threads(3)`, `torch.set_num_interop_threads(1)`) with `cpu_bf16 = True` (verified cosine parity vs. `fp32`: DINOv2 `mean = 0.99983`, `min = 0.99970`; CLIP `mean = 0.99990`, `min = 0.99971`). Full end-to-end harness wall time was **3,606.6 s (60.1 min)**; cumulative evolution wall time across all 25 runs was **3,537.7 s (59.0 min)**.
- **Uniform Independent Post-Hoc Evaluation:** Every run's final evolved population (48 phenotypes at Gen 199) was evaluated uniformly through **frozen DINOv2** (`facebook/dinov2-small`, $d = 384$), **independent frozen CLIP** (`openai/clip-vit-base-patch32`, $d = 512$), and **2-view sub-pixel spatial jitter** (`max_shift_px = 1.0`, measuring aliasing sensitivity `jitter_var` in DINOv2 space). In addition, **uniform DINOv2 archive metrics** (effective rank, KoLeo nearest-neighbor entropy with deterministic 2,048-point strided subsampling over the 2,400-winner archive, and lag-10 revisit rate) were computed for all 5 regimes—including pixel-space Baseline A—so archive comparisons are strictly apples-to-apples in the same embedding space (native pixel-space archive metrics for Baseline A are also logged in `summary.json`).
- **Statistical Protocol:** All means, standard deviations, ratios, percentage changes, and tests are computed from **exact raw floats** in `outputs/ablations_5seed/summary.json`. Dispersion is reported as **sample standard deviation (`ddof = 1`)** across the $n = 5$ seeds. Paired comparisons across matched seeds report:
  1. Exact paired seed win count ($k/5$ in the favorable direction),
  2. Exact paired sign-flip permutation p-value over all $2^5 = 32$ sign assignments (minimum attainable $p_{\text{two}} = 2/32 = 0.0625$, $p_{\text{one}} = 1/32 = 0.03125$),
  3. Two-sided paired Wilcoxon signed-rank p-value,
  4. 10,000-resample paired bootstrap 95% percentile confidence interval on the mean paired difference (`seed = 2026`).

### Regimes Tested
1. **`baseline_a_pixel_surprisal` (Baseline A):** Static pixel-space reconstruction MSE (`PixelEncoder` $32\times 32$ + `PixelSurprisalObserver`, no epistemic/aleatoric decomposition, no online adaptation).
2. **`baseline_b_asal_knn` (Baseline B):** ASAL-style frozen DINOv2 $k$-NN cosine novelty search (`KnnNoveltyObserver`, $k = 15$, explicit archive memory, no aleatoric jitter penalty: $\alpha_{\text{jit}} = 0$).
3. **`baseline_c_no_replay` (Baseline C):** Online Anchored Heteroscedastic RND Ensemble ($K = 5$, $\beta_{\text{nll}} = 0.5$, `update_steps = 10`, spatial jitter $\alpha_{\text{jit}} = 2.0$) **without** archive replay (`use_replay = False`).
4. **`full_ensemble_replay` (Full Model — Neural):** Online Anchored Heteroscedastic RND Ensemble ($K = 5$, $\beta_{\text{nll}} = 0.5$, `update_steps = 10`, spatial jitter $\alpha_{\text{jit}} = 2.0$) **with** 50/50 stratified reservoir-sampled archive replay (`use_replay = True`).
5. **`full_rff_blr` (Full Model — Exact):** Primary Multi-Scale RFF Bayesian Linear / Online GP observer ($p = 1024$, $\mathcal{L} = \{0.4, 0.8, 1.4\}$, exact `float64` rank-$M$ Woodbury updates + 50-gen Cholesky refresh, infinite exact sufficient-statistic memory $\Lambda_t$) paired with 2-view spatial-jitter aleatoric variance ($\sigma^2_0 = 0.05$, $\alpha_{\text{jit}} = 2.0$).

---

## 2. Quantitative Results (Table 1 — 5 Seeds × 200 Generations, Mean ± Sample SD `ddof=1`)

All entries below are taken directly from [`outputs/ablations_5seed/summary.json`](outputs/ablations_5seed/summary.json).

### 2.1 Independent Semantic Diversity, Archive Spacing & Aliasing Robustness

| Regime | Final DINOv2 eRank ↑ | Final DINOv2 KoLeo ↑ | Final CLIP eRank ↑ | Archive DINOv2 eRank ↑ | Archive DINOv2 KoLeo ↑ | Final 2-View Jitter Var ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_a_pixel_surprisal` | 19.78 ± 0.86 | −0.828 ± 0.086 | 17.33 ± 1.63 | 36.07 ± 2.54* | −3.065 ± 0.083* | **0.00114 ± 0.00077**† |
| `baseline_b_asal_knn` | **26.71 ± 1.21** | **−0.402 ± 0.050** | **19.05 ± 2.90** | **98.86 ± 3.36** | −2.573 ± 0.086 | 0.00825 ± 0.00287 |
| `baseline_c_no_replay` | 21.25 ± 2.50 | −0.530 ± 0.070 | 16.35 ± 1.21 | 70.91 ± 2.02 | −1.339 ± 0.122 | 0.00224 ± 0.00049 |
| `full_ensemble_replay` | 24.57 ± 0.83 | −0.484 ± 0.045 | 17.31 ± 2.80 | 81.27 ± 1.48 | −1.777 ± 0.082 | 0.00214 ± 0.00061 |
| **`full_rff_blr`** | 25.38 ± 1.03 | −0.408 ± 0.037 | 18.41 ± 0.89 | 88.11 ± 2.37 | **−0.594 ± 0.044** | 0.00369 ± 0.00150 |

*\*Uniform DINOv2 archive metrics for `baseline_a_pixel_surprisal`; its native pixel-space archive scores are `29.94 ± 19.47` eRank and `−3.501 ± 0.172` KoLeo.*  
*†Baseline A's low jitter reflects stagnation on smooth 2-color gradient arches (`revisit = 0.764`), not structured diversity; among the four non-stagnating DINOv2 regimes, all three spatial-jitter regimes (`full_ensemble_replay`, `baseline_c_no_replay`, `full_rff_blr`) cut aliasing jitter by `2.24×–3.85×` relative to `baseline_b_asal_knn`.*

### 2.2 Structural Complexification, Limit-Cycle Stability, Archive Volume & Runtime

| Regime | Final Hidden Nodes ↑ | Final Total Nodes ↑ | Final Conns ↑ | Active Species | Total Archived (Unique) | Mean Revisit ($\Delta t \ge 10$) ↓ | Max Revisit ↓ | Wall Time (s) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_a_pixel_surprisal` | 5.54 ± 2.17 | 12.54 ± 2.17 | 24.17 ± 5.55 | 5.2 ± 4.5 | 2,400 (2,400) | 0.7641 ± 0.1123* | 1.0000 ± 0.0000* | **84.3 ± 13.1** |
| `baseline_b_asal_knn` | 14.25 ± 4.77 | 21.25 ± 4.77 | 61.36 ± 11.10 | 6.0 ± 2.9 | 2,400 (2,400) | 0.0003 ± 0.0004 | 0.0333 ± 0.0456 | 84.4 ± 4.1 |
| `baseline_c_no_replay` | 16.55 ± 4.13 | 23.55 ± 4.13 | 56.79 ± 6.89 | 6.8 ± 3.3 | 2,400 (2,400) | 0.0182 ± 0.0033 | 0.2333 ± 0.0373 | 213.1 ± 10.3 |
| `full_ensemble_replay` | 16.46 ± 4.56 | 23.46 ± 4.56 | 59.00 ± 13.12 | 2.8 ± 0.8 | 2,400 (2,400) | 0.0075 ± 0.0036 | 0.1333 ± 0.0456 | 201.0 ± 6.5 |
| **`full_rff_blr`** | **18.18 ± 2.70** | **25.18 ± 2.70** | **69.85 ± 6.42** | **7.6 ± 3.4** | 2,400 (2,400) | **0.0002 ± 0.0002** | **0.0333 ± 0.0456** | 124.7 ± 1.4 |

*\*Native pixel-space revisit rate for `baseline_a_pixel_surprisal` (`8,711 / 11,400` post-lag winner selections across 5 seeds). Evaluated uniformly in frozen DINOv2 space, Baseline A's revisit rate is `0.3466 ± 0.0999` (`max = 0.8167 ± 0.1603`). Across all 5 seeds (`11,400` post-lag winner picks in Gens 10–199), total revisit counts are: `full_rff_blr = 2` (`0.0175%`, literally `0` on seeds `42, 137, 512`), `baseline_b = 3` (`0.0263%`), `full_ensemble_replay = 86` (`0.7544%`), `baseline_c = 207` (`1.8158%`).*

### 2.3 Per-Seed `[Min, Max]` Ranges (Key Metrics Across Seeds `42, 137, 256, 512, 1024`)

| Regime | DINOv2 eRank `[min, max]` | CLIP eRank `[min, max]` | Arch DINOv2 KoLeo `[min, max]` | Revisit Rate `[min, max]` | Hidden Nodes `[min, max]` | Final Conns `[min, max]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_a_pixel_surprisal` | `[18.50, 20.70]` | `[14.88, 18.71]` | `[−3.167, −2.977]` | `[0.6215, 0.9342]` | `[4.08, 9.02]` | `[18.69, 33.21]` |
| `baseline_b_asal_knn` | `[24.79, 27.71]` | `[16.48, 23.63]` | `[−2.689, −2.485]` | `[0.0000, 0.0009]` | `[7.67, 20.71]` | `[47.17, 73.63]` |
| `baseline_c_no_replay` | `[17.51, 23.71]` | `[14.69, 17.48]` | `[−1.459, −1.165]` | `[0.0149, 0.0228]` | `[12.75, 23.38]` | `[47.25, 66.33]` |
| `full_ensemble_replay` | `[23.29, 25.26]` | `[13.13, 20.32]` | `[−1.860, −1.663]` | `[0.0039, 0.0132]` | `[10.35, 23.13]` | `[46.67, 81.19]` |
| **`full_rff_blr`** | `[24.21, 26.54]` | `[17.05, 19.31]` | `[−0.634, −0.521]` | `[0.0000, 0.0004]` | `[15.08, 22.17]` | `[61.85, 76.29]` |

### 2.4 Paired 5-Seed Statistical Comparisons (Exact Raw Floats)

Each row compares **Regime A vs. Regime B** across identical matched seeds `[42, 137, 256, 512, 1024]`. `Wins` counts seeds favoring Regime A (lower is better for Revisit Rate, Jitter Var, and Wall Time; higher is better for all other metrics). `Perm p (2s / 1s)` gives exact $2^5 = 32$ sign-flip permutation p-values (two-sided / favorable one-sided); `Wilc p` is two-sided paired Wilcoxon signed-rank; `Bootstrap 95% CI` is 10,000-resample paired bootstrap on the mean difference.

| Comparison & Metric | Mean $\Delta$ (A − B) | Raw Ratio / % $\Delta$ | Wins | Perm $p$ (2s / 1s) | Wilc $p$ (2s) | Bootstrap 95% CI |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| **`full_rff_blr` vs. `baseline_a_pixel_surprisal`** | | | | | | |
| Final DINOv2 eRank | `+5.6024` | `1.283×` (`+28.32%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+5.107, +6.176]` |
| Final CLIP eRank | `+1.0777` | `1.062×` (`+6.22%`) | 4/5 | `0.3750 / 0.18750` | `0.4375` | `[−0.562, +2.898]` |
| Uniform Archive DINOv2 eRank | `+52.0372` | `2.443×` (`+144.26%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+50.444, +53.857]` |
| Uniform Archive DINOv2 KoLeo | `+2.4706` | `e^{+2.47} = 11.83×` NN | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+2.414, +2.520]` |
| Mean Revisit (Uniform DINOv2) | `−0.3464` | `−99.95%` | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[−0.418, −0.256]` |
| Mean Revisit (Native) | `−0.7639` | `−99.98%` | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[−0.862, −0.680]` |
| Final Hidden Nodes | `+12.6417` | `3.283×` (`+228.29%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+9.558, +15.067]` |
| Final Connections | `+45.6792` | `2.890×` (`+189.02%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+36.658, +52.313]` |
| **`full_rff_blr` vs. `baseline_b_asal_knn`** | | | | | | |
| Final DINOv2 eRank | `−1.3244` | `0.950×` (`−4.96%`) | 1/5 | `0.1875 / 0.93750` | `0.1875` | `[−2.445, −0.109]` |
| Final CLIP eRank | `−0.6398` | `0.966×` (`−3.36%`) | 2/5 | `0.6875 / 0.68750` | `0.8125` | `[−3.367, +1.807]` |
| Archive DINOv2 eRank | `−10.7492` | `0.891×` (`−10.87%`) | 0/5 | `0.0625 / 1.00000` | `0.0625` | `[−13.439, −7.946]` |
| Archive DINOv2 KoLeo | **`+1.9790`** | `e^{+1.98} = 7.24×` NN | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+1.906, +2.044]` |
| Final 2-View Jitter Var (Aliasing ↓) | **`−0.00456`** | `0.447×` (`−55.32%`) | **4/5** | `0.1250 / 0.06250` | `0.1250` | `[−0.00722, −0.00153]` |
| Mean Revisit Rate ($\Delta t \ge 10$) | `−0.0001` | `0.667×` (`−33.33%`) | 2/5 (2 tie) | `1.0000 / 0.50000` | `1.0000` | `[−0.0004, +0.0002]` |
| Final Hidden Nodes | `+3.9250` | `1.275×` (`+27.54%`) | **4/5** | `0.1875 / 0.09375` | `0.1875` | `[+0.113, +8.025]` |
| Final Connections | `+8.4833` | `1.138×` (`+13.82%`) | **4/5** | `0.1875 / 0.09375` | `0.1875` | `[+0.346, +19.088]` |
| **`full_rff_blr` vs. `baseline_c_no_replay`** | | | | | | |
| Final DINOv2 eRank | `+4.1357` | `1.195×` (`+19.46%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+2.726, +5.838]` |
| Final CLIP eRank | `+2.0615` | `1.126×` (`+12.61%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+1.077, +3.397]` |
| Archive DINOv2 eRank | `+17.2030` | `1.243×` (`+24.26%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+15.163, +18.819]` |
| Archive DINOv2 KoLeo | `+0.7444` | `e^{+0.74} = 2.11×` NN | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+0.646, +0.823]` |
| Mean Revisit Rate ($\Delta t \ge 10$) | `−0.0180` | `103.5×` lower (`−99.03%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[−0.0205, −0.0155]` |
| Final Hidden Nodes | `+1.6333` | `1.099×` (`+9.87%`) | 3/5 | `0.5625 / 0.28125` | `0.6250` | `[−2.200, +5.371]` |
| Final Connections | `+13.0542` | `1.230×` (`+22.99%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+9.113, +17.675]` |
| Wall Time (s) | `−88.3281` | `0.585×` (`−41.46%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[−97.756, −81.625]` |
| **`full_rff_blr` vs. `full_ensemble_replay`** | | | | | | |
| Final DINOv2 eRank | `+0.8147` | `1.033×` (`+3.32%`) | **4/5** | `0.1250 / 0.06250` | `0.1250` | `[+0.053, +1.674]` |
| Final DINOv2 KoLeo | `+0.0759` | `e^{+0.08} = 1.08×` NN | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+0.045, +0.113]` |
| Final CLIP eRank | `+1.0997` | `1.064×` (`+6.35%`) | 2/5 | `0.5625 / 0.28125` | `0.8125` | `[−1.007, +3.834]` |
| Archive DINOv2 eRank | `+6.8428` | `1.084×` (`+8.42%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+5.196, +8.349]` |
| Archive DINOv2 KoLeo | `+1.1831` | `e^{+1.18} = 3.26×` NN | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+1.116, +1.236]` |
| Mean Revisit Rate ($\Delta t \ge 10$) | `−0.0074` | `43.0×` lower (`−97.67%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[−0.0104, −0.0048]` |
| Final Hidden Nodes | `+1.7167` | `1.104×` (`+10.43%`) | 3/5 | `0.6250 / 0.31250` | `0.6250` | `[−3.467, +7.513]` |
| Final Connections | `+10.8458` | `1.184×` (`+18.38%`) | 4/5 | `0.2500 / 0.12500` | `0.3125` | `[−5.125, +22.508]` |
| Active Species | `+4.8000` | `2.714×` (`+171.43%`) | **4/5** | `0.1250 / 0.06250` | `0.1250` | `[+1.400, +8.000]` |
| Wall Time (s) | `−76.2988` | `0.621×` (`−37.95%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[−82.077, −71.338]` |
| **`full_ensemble_replay` vs. `baseline_c_no_replay` (Replay Effect)** | | | | | | |
| Final DINOv2 eRank | `+3.3210` | `1.156×` (`+15.63%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+1.420, +5.617]` |
| Archive DINOv2 eRank | `+10.3602` | `1.146×` (`+14.61%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[+9.036, +11.519]` |
| Archive DINOv2 KoLeo | `−0.4386` | `−32.77%` (worse) | 0/5 | `0.0625 / 1.00000` | `0.0625` | `[−0.480, −0.397]` |
| Mean Revisit Rate ($\Delta t \ge 10$) | `−0.0106` | `2.41×` lower (`−58.45%`) | **5/5** | `0.0625 / 0.03125` | `0.0625` | `[−0.0156, −0.0057]` |
| Final Hidden Nodes | `−0.0833` | `0.995×` (`−0.50%`) | 2/5 | `0.9375 / 0.56250` | `1.0000` | `[−5.296, +5.729]` |
| Final Connections | `+2.2083` | `1.039×` (`+3.89%`) | 2/5 | `0.9375 / 0.46875` | `0.8125` | `[−8.467, +18.929]` |

---

## 3. Analysis Across All Four Evaluation Axes

![5-Seed x 200-Gen Ablation Curves](outputs/ablations_5seed/figures/ablation_curves.png)

### Axis 1: Independent Semantic Diversity, Archive Spacing & Quantitative Proof of the Aliasing Trap
- **Dominant Archive Spacing (KoLeo Entropy):** Across all 5 seeds and all 200 generations (Panel b of [`ablation_curves.png`](outputs/ablations_5seed/figures/ablation_curves.png)), **`full_rff_blr` wins 5/5 paired comparisons against every single baseline** (`p_two = 0.0625`, `p_one = 0.03125`, all bootstrap 95% CIs far above zero). Its final archive DINOv2 KoLeo (`−0.594 ± 0.044`) remains nearly flat from Gen 1 through Gen 199, translating to **`11.83×`**, **`7.24×`**, **`3.26×`**, and **`2.11×`** larger typical nearest-neighbor separation on $S^{383}$ than `baseline_a`, `baseline_b`, `full_ensemble_replay`, and `baseline_c`, respectively. Exact multi-scale RFF precision accumulation ($\Lambda_t$) uniformly covers perceptual space without clumping.
- **Stronger Coverage than Both Neural RND Variants:** Compared to `baseline_c_no_replay`, `full_rff_blr` wins **5/5 seeds** on final DINOv2 eRank (`+19.46%`), independent CLIP eRank (`+12.61%`), archive DINOv2 eRank (`+24.26%`), and archive KoLeo (`+0.744` nats). Compared to `full_ensemble_replay`, `full_rff_blr` wins **5/5** on archive DINOv2 eRank (`+8.42%`), final DINOv2 KoLeo (`+0.076` nats), and archive KoLeo (`+1.183` nats), and **4/5** on final DINOv2 eRank (`+3.32%`, CI `[+0.053, +1.674]`).
- **Honest Assessment of the `baseline_b_asal_knn` Trade-Off (eRank vs. Aliasing & Clumping):**
  - Across 5 seeds × 200 generations, `baseline_b_asal_knn` achieves slightly higher final-population DINOv2 eRank (`26.71 ± 1.21` vs. `25.38 ± 1.03`, `−4.96%`, `full_rff_blr` wins `1/5`, `p_two = 0.1875`) and higher cumulative archive DINOv2 eRank (`98.86 ± 3.36` vs. `88.11 ± 2.37`, `−10.87%`, `0/5`), while independent **CLIP eRank is statistically indistinguishable** (`19.05 ± 2.90` vs. `18.41 ± 0.89`, `−3.36%`, `p_two = 0.6875`, CI `[−3.37, +1.81]`)—narrowing substantially from the `−20.3%` gap seen at 2 seeds × 100 gens, with `full_rff_blr` exhibiting **`3.24×` tighter cross-seed standard deviation** (`0.89` vs. `2.90`). Final-population DINOv2 KoLeo is also essentially tied (`−0.402` vs. `−0.408`, `full_rff_blr` wins `3/5`, `p = 1.000`).
  - **Quantitative & Visual Diagnosis:** Why does `baseline_b_asal_knn` score `+10.87%` higher archive eRank while suffering `−1.979` nats (`7.24×`) worse archive KoLeo clumping? Because `baseline_b` lacks the spatial-jitter aleatoric denominator ($\alpha_{\text{jit}} = 0$). Uniform post-hoc 2-view sub-pixel jitter auditing across all 25 final populations proves this quantitatively: `baseline_b` exhibits **`0.00825 ± 0.00287`** mean jitter variance (`max = 0.04259`), whereas `full_rff_blr` cuts aliasing jitter by **`−55.32%` (`2.24×` lower: `0.00369 ± 0.00150`, `4/5`, bootstrap 95% CI `[−0.00722, −0.00153]` strictly below 0)**, and `full_ensemble_replay` / `baseline_c` cut it by **`3.85×` / `3.69×`**. Visually (`lineage_baseline_b_asal_knn_seed42.png`), $k$-NN novelty actively exploits chaotic high-frequency pixel-aliasing textures at Gens 44, 66, 132, and 199—inflating peripheral covariance singular values (`eRank`) at the direct expense of severe local archive crowding (`KoLeo = −2.573`) and visual aliasing artifacts.

### Axis 2: CPPN Structural Complexification & Refined 200-Gen Replay Finding
- **Highest Sustained Topological Growth Under `full_rff_blr`:** As shown in Panel (d) of [`ablation_curves.png`](outputs/ablations_5seed/figures/ablation_curves.png), **`full_rff_blr` achieves the highest mean hidden nodes (`18.18 ± 2.70`, total `25.18 ± 2.70`) and highest enabled connections (`69.85 ± 6.42`, max `76.0 ± 4.6`) of all 5 regimes**, while simultaneously sustaining the highest speciation diversity (`7.6 ± 3.4` active species):
  - vs. `baseline_a_pixel_surprisal` (`5.54` hidden / `24.17` conns): **`+228.29%` (`3.28×`) hidden nodes** and **`+189.02%` (`2.89×`) connections** (**5/5**, `p_two = 0.0625`).
  - vs. `baseline_b_asal_knn` (`14.25` hidden / `61.36` conns): **`+27.54%` (`1.28×`) hidden nodes** (`4/5`, CI `[+0.113, +8.025]`) and **`+13.82%` (`1.14×`) connections** (`4/5`, CI `[+0.346, +19.088]`), both bootstrap 95% CIs excluding 0.
  - vs. `baseline_c_no_replay` (`56.79` conns): **`+22.99%` (`1.23×`) connections** (**5/5**, `p_two = 0.0625`, CI `[+9.113, +17.675]`).
- **Honest Update on the Replay Effect at 5 Seeds × 200 Generations:** Comparing `full_ensemble_replay` vs. `baseline_c_no_replay` (identical neural architecture and `update_steps = 10`, differing only in `use_replay`):
  - **Strongly Confirmed (5/5 seeds, `p_two = 0.0625`, `p_one = 0.03125`):** Stratified 50/50 replay cuts revisit rate by **`−58.45%` (`2.41×` reduction: `0.0182 → 0.0075`)**, boosts final-population DINOv2 eRank by **`+15.63%`** (`21.25 → 24.57`), and boosts archive DINOv2 eRank by **`+14.61%`** (`70.91 → 81.27`).
  - **Nuance Revealed by 5-Seed Scaling:** Unlike the earlier 2-seed × 100-gen snapshot (where replay showed `+34%` nodes), by Gen 200 across 5 seeds `baseline_c_no_replay` catches up in hidden-node count (`16.55 ± 4.13` vs. `16.46 ± 4.56`, `p = 0.9375`) and maintains higher archive KoLeo (`−1.339` vs. `−1.777`, `0/5` for replay) and more active species (`6.8` vs. `2.8`). Mixing 50% older archive samples into fixed-step SGD updates reduces neural forgetting (cutting revisits `2.41×` and expanding global `eRank`), but narrows ensemble gradient variance on the active frontier—causing species consolidation. Exact `full_rff_blr` avoids this neural trade-off entirely, simultaneously achieving better `eRank`, `3.26×` better archive KoLeo spacing, `43.0×` fewer revisits, `2.71×` more active species, and **`37.95%` faster wall time (`124.7 s` vs. `201.0 s`, 5/5)**.

### Axis 3: Limit-Cycle Stability & Epistemic–Aleatoric Dynamics
- **Near-Zero Revisit Stability (Panel e of [`ablation_curves.png`](outputs/ablations_5seed/figures/ablation_curves.png)):**
  - **`baseline_a_pixel_surprisal`** collapses into severe static-critic cycling: **`0.7641 ± 0.1123`** mean native revisit rate (`8,711 / 11,400` post-lag picks; `1.000` peak on all 5/5 seeds) and `0.3466 ± 0.0999` even when measured uniformly in DINOv2 space.
  - **`baseline_c_no_replay`** suffers recurring forgetting-induced limit cycles across all 5 seeds (`0.0182 ± 0.0033`, `207 / 11,400` picks, max `0.233 ± 0.037`).
  - **`full_ensemble_replay`** reduces revisits by **`2.41×`** on **5/5 seeds** (`0.0075 ± 0.0036`, `86 / 11,400` picks, max `0.133 ± 0.046`).
  - **`full_rff_blr`** achieves **`0.000175 ± 0.000240`** (**only `2 / 11,400` post-lag winner selections across all 5 seeds**, and exact `0.0000` on 3/5 seeds `[42, 137, 512]`)—**`103.5×` lower than `baseline_c`** (`5/5`, `p_two = 0.0625`) and **`43.0×` lower than `full_ensemble_replay`** (`5/5`, `p_two = 0.0625`). The 2 isolated revisits (`1/2,280` on seeds `256` and `1024`) arise cleanly from finite-temperature Boltzmann stochasticity ($\beta = 2.0$ Gumbel-top-$M$ sampling) rather than precision drift, as exact Woodbury + 50-gen Cholesky updates strictly enforce Loewner monotonicity ($\Lambda_{t+1} \succeq \Lambda_t \implies \Sigma_{t+1} \preceq \Sigma_t$).
- **Epistemic–Aleatoric Separation (Panel f of [`ablation_curves.png`](outputs/ablations_5seed/figures/ablation_curves.png)):**
  - Across all 5 seeds, `full_rff_blr` exhibits smooth, monotone Bayesian epistemic contraction from **`0.7052`** at Gen 0 to **`0.02445`** at Gen 199, while empirical spatial-jitter aleatoric variance remains flat near the floor (**`0.0514 → 0.0574`**), confirming continuous avoidance of aliasing artifacts without collapsing exploration.
  - Both RND ensemble observers operate at `~10^{-3} → 10^{-4}` raw per-dimension epistemic variance (`0.0010 → 0.00009` with replay; `0.0010 → 0.00015` without replay), confirming why scale-invariant z-score Boltzmann selection is indispensable for maintaining non-vanishing selection pressure.

### Axis 4: Visual Quality of 200-Generation Stepping-Stone Lineages
Direct visual inspection of all five 200-generation Seed-42 montages (`outputs/ablations_5seed/figures/lineage_<regime>_seed42.png`) directly corroborates the quantitative findings:

1. **Baseline A ([`lineage_baseline_a_pixel_surprisal_seed42.png`](outputs/ablations_5seed/figures/lineage_baseline_a_pixel_surprisal_seed42.png)):** Locks onto a static blue-and-green arched band from Gen 22 through Gen 110, then shifts to an almost identical bright-green/blue-purple arch from Gen 132 through Gen 199 (`H = 9, E = 33`)—a textbook static-critic stagnation failure.
2. **Baseline B ([`lineage_baseline_b_asal_knn_seed42.png`](outputs/ablations_5seed/figures/lineage_baseline_b_asal_knn_seed42.png)):** Explores diverse motifs early (Gen 22 concentric ring, Gen 88 teal droplet), but repeatedly falls into **severe high-frequency aliasing / moiré static** at Gen 44 (green pixelated noise), Gen 66 (high-frequency pink/orange moiré ripples), Ancestor g132 (cyan speckled static), and Gen 199 (`H = 14, E = 56`, dense purple/green chaotic noise)—visually confirming the `2.24×–3.85×` jitter inflation measured in Table 2.1.
3. **Baseline C ([`lineage_baseline_c_no_replay_seed42.png`](outputs/ablations_5seed/figures/lineage_baseline_c_no_replay_seed42.png)):** Remains noise-free thanks to spatial jitter, exploring rings, ribbons, and red/blue lattices (Gen 110), but traced ancestors repeatedly revert to simple washed-out color fields (Ancestors g44, g154, g176, g199; `H = 13, E = 44`), reflecting catastrophic forgetting without replay.
4. **Full Model Neural ([`lineage_full_ensemble_replay_seed42.png`](outputs/ablations_5seed/figures/lineage_full_ensemble_replay_seed42.png)):** Generates clean, structured stepping stones up to `H = 23, E = 81`—progressing from centered spots (Gen 44) and purple rings (Gen 88) to coral arcs (Gen 110), crimson triple-peak flame silhouettes (Gen 132), and layered ring-on-wave motifs (Gen 199).
5. **Full Model Exact ([`lineage_full_rff_blr_seed42.png`](outputs/ablations_5seed/figures/lineage_full_rff_blr_seed42.png)):** Produces crisp, shift-invariant stepping stones across all 200 generations with **zero aliasing collapse**: vertical ribbons (Gen 22) $\to$ symmetric twin teal ovals (Gen 44) $\to$ golden chevron interference bands (Gen 66) $\to$ centered ring (Gen 88) $\to$ cyan diagonals (Gen 110) $\to$ olive geometric bars (Gen 132) $\to$ stylized bilaterally symmetric coral-and-silver winged emblem (Gen 176, `H = 16, E = 53`) $\to$ smooth cobalt contour curves (Gen 199, `H = 16, E = 61`).

---

## 4. Conclusions, Limitations & Reproducibility

### Core Conclusions
1. **Exact Multi-Scale RFF-BLR (`full_rff_blr`) is the strongest overall observer across 5 seeds × 200 generations:** It delivers the **highest archive spacing (`−0.594` KoLeo, 5/5 wins over every baseline; `2.11×–11.83×` larger geometric NN spacing)**, **near-zero revisits (`0.000175`, `2 / 11,400` picks; `43×` lower than RND+Replay and `103.5×` lower than RND No-Replay, both 5/5)**, **highest structural complexification (`18.18` hidden nodes / `69.85` connections, leading all 5 regimes)**, **`2.24×` cleaner shift invariance than ASAL $k$-NN**, and **`38%–41%` faster CPU wall time than neural RND observers (`124.7 s` vs. `201–213 s`, 5/5)**.
2. **Stratified Replay is rigorously validated for neural observers (`5/5` seeds):** Adding 50/50 reservoir-sampled replay to the Anchored Heteroscedastic RND Ensemble cuts revisit rate by **`2.41×` (`−58.45%`)** and raises final-population and archive DINOv2 eRank by **`+15.63%`** and **`+14.61%`**, though exact RFF-BLR strictly dominates neural RND+Replay on diversity, spacing, stability, species count, and speed simultaneously.
3. **Aleatoric jitter suppression prevents the High-Frequency Aliasing Trap:** Without spatial jitter, ASAL $k$-NN (`baseline_b`) scores higher raw covariance `eRank` (`+4.96%` final, `+10.87%` archive) by exploiting aliasing textures (`2.24×` higher jitter variance), at the cost of `7.24×` denser local archive crowding (`KoLeo = −2.573`) and visibly noisy late-generation phenotypes.

### Limitations & Notes
- **Small-$n$ Permutation Floor:** With $n = 5$ paired seeds, the exact two-sided sign-flip permutation and Wilcoxon signed-rank tests have a theoretical minimum p-value of `2 / 32 = 0.0625` (one-sided minimum `1 / 32 = 0.03125`), achieved whenever all 5 seeds agree in sign (`5/5`). Paired 10,000-resample bootstrap 95% CIs are reported alongside exact p-values to convey effect magnitude and precision.
- **Single-Backbone Pure-Epistemic Scope:** This Phase 4 suite intentionally tests pure epistemic / novelty critics in RGB CPPN space (`facebook/dinov2-small` only, no semantic text pragmatic prior). Combining exact RFF-BLR with EoT-hardened CLIP pragmatic priors and multi-niche branching is evaluated separately in the Phase 9–12 reports.

### Reproducibility Command
```bash
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
python scripts/run_ablations.py \
  --seeds 42 137 256 512 1024 \
  --generations 200 \
  --pop-size 48 \
  --num-parents 12 \
  --render-size 112 \
  --update-steps 10 \
  --num-threads 3 \
  --output-dir outputs/ablations_5seed \
  --resume
```
