# Wave C: Paper 1 Targeted Post-Audit Re-Verification Report

All multi-seed standard deviations use sample SD (`ddof=1`). All paired p-values are exact two-sided `2^n` sign-flip permutation p-values across matched seeds (`n=5` minimum `p=0.0625`).

## 1. VC-01: Fixed Baseline A (`PixelSurprisalObserver` + `PixelEncoder`)

### 1.1 Five-Stimulus Sanity Check

| Stimulus / Check | Pre-Fix (Audit) | Post-Fix (Online Step 0) | Post-Fix (Static Spatial) |
|---|---:|---:|---:|
| `white == gray50` collapse | `True` (BUG) | `False` (L2 diff `27.71`) | `False` |
| `black` score | `0.000000000` | `0.000000000` | `0.000000000` |
| `white` score | `0.000328014` | `0.000000000` | `0.000000000` |
| `gray50` score | `0.000328014` | `0.000000000` | `0.000000000` |
| `iid_noise` score | `0.000326600` | `0.002351840` | `0.002351364` |
| `ramp` score | `0.000328845` | `0.000059922` | `0.000059915` |
| `score(iid_noise) > score(white/gray)` | `False` (BUG) | `True` | `True` |

### 1.2 Five-Seed Evolutionary Baseline A vs. Pre-Fix & EFE RFF-BLR (Table 1 Budget: 200 Gens, N=48, M=12)

| Metric (5-Seed Mean +/- SD, ddof=1) | Pre-Fix Baseline A | Post-Fix Baseline A | EFE RFF-BLR (Ref) | Paired p (Post vs Pre) |
|---|---:|---:|---:|---:|
| Final DINOv2 eRank | 19.78 +/- 0.86 | 20.92 +/- 1.36 | 25.38 +/- 1.03 | 0.2500 |
| Archive DINOv2 eRank | 36.07 +/- 2.54 | 37.18 +/- 4.29 | 88.11 +/- 2.37 | 0.6875 |
| Archive DINOv2 KoLeo | -3.065 +/- 0.083 | -2.972 +/- 0.132 | -0.594 +/- 0.044 | 0.4375 |
| Final DINOv2 Diversity (CosDist) | 0.2603 +/- 0.0371 | 0.3344 +/- 0.0207 | 0.4691 +/- 0.0326 | 0.1250 |
| Final CLIP eRank | 17.33 +/- 1.63 | 20.06 +/- 1.64 | 18.41 +/- 0.89 | 0.0625 |
| Final Hidden Nodes | 5.54 +/- 2.17 | 16.98 +/- 1.97 | 18.18 +/- 2.70 | 0.0625 |
| Final Enabled Conns | 24.17 +/- 5.55 | 55.46 +/- 3.15 | 69.85 +/- 6.42 | 0.0625 |
| Native Revisit Rate (lag10) | 0.7641 +/- 0.1123 | 0.0124 +/- 0.0045 | 0.0002 +/- 0.0002 | 0.0625 |
| Uniform DINOv2 Revisit (lag10) | 0.3466 +/- 0.0999 | 0.1046 +/- 0.0541 | 0.0002 +/- 0.0002 | 0.0625 |
| Final 2-View Jitter Var | 0.0011 +/- 0.0008 | 0.0082 +/- 0.0018 | 0.0037 +/- 0.0015 | 0.0625 |
| Final DINOv2 Vendi Score | 3.73 +/- 0.55 | 4.95 +/- 0.35 | 8.67 +/- 1.05 | 0.1250 |
| Final Image Sharpness (LapVar) | 0.0006 +/- 0.0006 | 0.0441 +/- 0.0240 | 0.0022 +/- 0.0032 | 0.0625 |

## 2. VC-02: Fixed Option B (`RndEnsembleObserver`)

### 2.1 d=384 Unit-Sphere Calibration & DINOv2 Sanity Checks

| Calibration Metric | Pre-Fix (Audit / Table A1) | Post-Fix (75e4bb3) |
|---|---:|---:|
| `y_target` per-dim variance (d=384 unit sphere) | `0.001292` | `2.759694` |
| Pinned dead `raw_log_var` after 5 steps | `41.4%` | `0.00%` |
| `alea / epi` ratio at `jv=0.05, alpha_jit=2.0` (step 0 / step 5) | `141.6x` | `0.20x` / `0.48x` |
| `alea / epi` ratio at `jv=0.003, alpha_jit=2.0` (step 5) | n/a | `0.32x` |
| DINOv2 Check 1: Struct/Noise BALD ratio | `114.38x` | `15.98x` (pass=True) |
| DINOv2 Check 1: Struct/Blank BALD ratio | `4.42x` | `2.43x` |
| DINOv2 Check 1: Alias/Struct Aleatoric ratio | `23.09x` | `17.07x` (Top-8=8/8) |
| DINOv2 Check 2: Decay A(0->10) / B(10)/A(10) / A(20)/A(0) | `95.4%` / `22.06x` / `11.7%` | `95.0%` / `19.60x` / `4.9%` (pass=True) |

### 2.2 Five-Seed Evolutionary Option B (RND + Replay) vs. Pre-Fix & EFE RFF-BLR (Table 1 Budget)

| Metric (5-Seed Mean +/- SD, ddof=1) | Pre-Fix Option B | Post-Fix Option B | EFE RFF-BLR (Ref) | Paired p (Post vs Pre) |
|---|---:|---:|---:|---:|
| Final DINOv2 eRank | 24.57 +/- 0.83 | 23.49 +/- 0.64 | 25.38 +/- 1.03 | 0.1250 |
| Archive DINOv2 eRank | 81.27 +/- 1.48 | 75.96 +/- 3.80 | 88.11 +/- 2.37 | 0.0625 |
| Archive DINOv2 KoLeo | -1.777 +/- 0.082 | -0.571 +/- 0.024 | -0.594 +/- 0.044 | 0.0625 |
| Final DINOv2 Diversity (CosDist) | 0.4254 +/- 0.0113 | 0.4088 +/- 0.0307 | 0.4691 +/- 0.0326 | 0.3125 |
| Final CLIP eRank | 17.31 +/- 2.80 | 18.15 +/- 0.88 | 18.41 +/- 0.89 | 0.6250 |
| Final Hidden Nodes | 16.46 +/- 4.56 | 22.86 +/- 2.12 | 18.18 +/- 2.70 | 0.0625 |
| Final Enabled Conns | 59.00 +/- 13.12 | 73.14 +/- 4.94 | 69.85 +/- 6.42 | 0.1250 |
| Native Revisit Rate (lag10) | 0.0075 +/- 0.0036 | 0.0044 +/- 0.0016 | 0.0002 +/- 0.0002 | 0.1875 |
| Uniform DINOv2 Revisit (lag10) | 0.0075 +/- 0.0036 | 0.0044 +/- 0.0016 | 0.0002 +/- 0.0002 | 0.1875 |
| Final 2-View Jitter Var | 0.0021 +/- 0.0006 | 0.0049 +/- 0.0031 | 0.0037 +/- 0.0015 | 0.0625 |
| Final DINOv2 Vendi Score | 7.33 +/- 0.37 | 6.79 +/- 0.74 | 8.67 +/- 1.05 | 0.1875 |
| Final Image Sharpness (LapVar) | 0.0007 +/- 0.0008 | 0.0065 +/- 0.0074 | 0.0022 +/- 0.0032 | 0.0625 |

## 3. VE-01 + VE-02 + VE-05: Fixed Cascading Exaptation (Table 6 Protocol, 5 Seeds)

- **VE-01 `branch_offspring` survival on coincident branch+burst generation:** Pre-Fix `0%` (`0/8`) -> Post-Fix `100%` (`8/8`, elitism survival `100%`).
- **Burst #1 Effective Retention (`k/N`):** Pre-Fix `29/29` (`100.0%`) -> Post-Fix `30/30` (`100.0%`).

| Metric (5-Seed Mean +/- SD, ddof=1) | Pre-Fix Cascading | Post-Fix Cascading | Post-Fix Flat (Ref) | Paired p (Post vs Pre) | Note |
|---|---:|---:|---:|---:|---|
| Occupied 2v-Positive Niches | 40.60 +/- 5.41 | 40.40 +/- 4.28 | 47.80 +/- 3.56 | 1.0000 | Post Casc vs Flat p=0.0625 |
| Total Raw Niches | 41.00 +/- 5.61 | 40.60 +/- 4.67 | 48.00 +/- 3.24 | 1.0000 | Post Casc vs Flat p=0.0625 |
| Archive Max u_detail_eot | 0.0660 +/- 0.0104 | 0.0561 +/- 0.0111 | 0.0494 +/- 0.0062 | 0.1875 | Post Casc vs Flat p=0.1875 |
| Top-8 Mean u_detail_eot | 0.0425 +/- 0.0049 | 0.0430 +/- 0.0034 | 0.0381 +/- 0.0042 | 0.8125 | Post Casc vs Flat p=0.0625 |
| Top-16 Mean u_detail_eot | 0.0325 +/- 0.0031 | 0.0335 +/- 0.0017 | 0.0323 +/- 0.0029 | 0.6875 | Post Casc vs Flat p=0.3125 |
| Archive Mean Broad EoT Margin | 0.0147 +/- 0.0019 | 0.0145 +/- 0.0010 | 0.0144 +/- 0.0019 | 0.8750 | Post Casc vs Flat p=0.9375 |
| Archive Max Broad EoT Margin | 0.0570 +/- 0.0055 | 0.0461 +/- 0.0060 | 0.0512 +/- 0.0155 | 0.1250 | Post Casc vs Flat p=0.5000 |
| Outer Cross-Concept Cascades (Niches) | 37.40 +/- 9.18 | 35.80 +/- 4.21 | n/a | 0.7500 | Cascade-only metric |
| Final #1 Outer Cascades | 30.20 +/- 12.70 | 29.60 +/- 3.78 | n/a | 1.0000 | Cascade-only metric |
| Outer Descendant Count (Event Total) | 1861.80 +/- 1172.63 | 286.40 +/- 138.96 | n/a | 0.0625 | Cascade-only metric |
| Burst-to-Burst Cascade Chains | 3.40 +/- 2.70 | 6.00 +/- 2.83 | n/a | 0.3750 | Cascade-only metric |
| In-Burst Concept Shifts | 0.60 +/- 0.55 | 0.00 +/- 0.00 | n/a | 0.2500 | Cascade-only metric |

## 4. VE-03 + VE-09 + VA-06: Matched-Horizon (`gen_0149.pt`) Fixed `LayerizedCPPN` UFR & Kumar Alignment

Pre-Fix Paper 1 Table 2 mixed Seed 42 `gen_0199.pt` with Seeds 137 & 256 `gen_0149.pt`, used `ddof=0` SD, and included early output nodes (`is_output=True`) in hidden layers. Below, Pre-Fix SDs are recomputed with `ddof=1` for an apples-to-apples dispersion comparison alongside Post-Fix matched `gen_0149.pt` across all 3 seeds `{42, 137, 256}` with `is_output=True` excluded and `nanmean`.

| Metric (3-Seed Mean +/- SD, ddof=1) | Pre-Fix (Mixed G199/G149, raw hidden) | Post-Fix (Matched G149, `is_output` excl.) |
|---|---:|---:|
| EFE Structural Novel | 20.33 +/- 7.09 | 15.67 +/- 3.21 |
| EFE Empirical Novel Maps | 11.67 +/- 2.31 | 11.00 +/- 2.65 |
| EFE Novel Map Fraction | 0.112 +/- 0.063 | 0.138 +/- 0.066 |
| EFE Raw Active Sym Energy | 1.316 +/- 0.441 | 1.194 +/- 0.376 |
| EFE PCA Active Sym Energy | 1.247 +/- 0.203 | 1.292 +/- 0.171 |
| EFE Col-Sweep Straightness | 0.234 +/- 0.118 | 0.210 +/- 0.077 |
| EFE Col-Sweep Jitter | 0.0027 +/- 0.0014 | 0.0028 +/- 0.0013 |
| EFE Dense Forget Held-Out MSE | 0.0139 +/- 0.0016 | 0.0232 +/- 0.0196 |
| EFE Dense Forget DINOv2 Drift | 0.3692 +/- 0.3048 | 0.3270 +/- 0.2286 |
| EFE PCA PC1% | 57.07 +/- 10.08 | 57.62 +/- 13.07 |
| SGD Structural Novel | 20.33 +/- 7.09 | 15.67 +/- 3.21 |
| SGD Empirical Novel Maps | 95.33 +/- 31.79 | 77.00 +/- 28.48 |
| SGD Novel Map Fraction | 0.806 +/- 0.065 | 0.855 +/- 0.027 |
| SGD Raw Active Sym Energy | 1.222 +/- 0.520 | 1.117 +/- 0.354 |
| SGD PCA Active Sym Energy | 1.617 +/- 0.048 | 1.597 +/- 0.033 |
| SGD Col-Sweep Straightness | 0.244 +/- 0.099 | 0.221 +/- 0.066 |
| SGD Col-Sweep Jitter | 0.0034 +/- 0.0021 | 0.0040 +/- 0.0016 |
| SGD Dense Forget Held-Out MSE | 0.0114 +/- 0.0037 | 0.0184 +/- 0.0091 |
| SGD Dense Forget DINOv2 Drift | 0.1924 +/- 0.0644 | 0.3393 +/- 0.2703 |
| SGD PCA PC1% | 75.78 +/- 2.23 | 75.52 +/- 0.44 |
| ReLU Structural Novel | 119.33 +/- 42.22 | 97.67 +/- 35.53 |
| ReLU Empirical Novel Maps | 71.00 +/- 35.93 | 74.67 +/- 34.15 |
| ReLU Novel Map Fraction | 0.607 +/- 0.219 | 0.748 +/- 0.099 |
| ReLU Raw Active Sym Energy | 1.316 +/- 0.403 | 1.617 +/- 0.527 |
| ReLU PCA Active Sym Energy | 1.654 +/- 0.267 | 1.662 +/- 0.274 |
| ReLU Col-Sweep Straightness | 0.157 +/- 0.034 | 0.162 +/- 0.025 |
| ReLU Col-Sweep Jitter | 0.0059 +/- 0.0021 | 0.0068 +/- 0.0009 |
| ReLU Dense Forget Held-Out MSE | 0.0125 +/- 0.0041 | 0.0215 +/- 0.0146 |
| ReLU Dense Forget DINOv2 Drift | 0.2492 +/- 0.1727 | 0.2700 +/- 0.2153 |
| ReLU PCA PC1% | 72.76 +/- 10.47 | 64.76 +/- 3.52 |
| Sparse-DAG EFE Forget Held-Out MSE | 0.0102 +/- 0.0040 | 0.0088 +/- 0.0058 |
| Sparse-DAG SGD Forget Held-Out MSE | 0.0102 +/- 0.0025 | 0.0152 +/- 0.0106 |
| Dense UFR/FER Held-Out MSE Ratio (EFE/SGD) | `1.226x` | `1.260x` |
| Sparse-DAG UFR/FER Held-Out MSE Ratio (EFE/SGD) | `1.003x` | `0.581x` |

