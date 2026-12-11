# Round-2 Step 2 Verification Report (Paper 1: C2, C3, B1, H1)

All statistics use unbiased sample SD (`ddof=1`) across seeds and exact two-sided `2^n` paired sign-flip p-values.

## Block 1 (C2): Fresh Matched-Code 5-Seed Visual EFE RFF-BLR

Matched 200-gen, N=48, M=12, RGB 112x112 runs on HEAD `dcc2d0f` compared against Wave C post-fix Baseline A and Option B (same `EvolutionRunner`).

| Metric | EFE RFF-BLR (Fresh Matched) | Option B (Post-Fix) | Baseline A (Post-Fix) | RFF vs OptB p | RFF vs BaseA p | RFF Fresh vs Pre-Fix p |
| --- | --- | --- | --- | --- | --- | --- |
| Archive DINOv2 eRank | 88.38 +/- 2.78 | 75.96 +/- 3.80 | 37.18 +/- 4.29 | 0.0625 | 0.0625 | 0.7500 |
| Archive DINOv2 KoLeo | -0.581 +/- 0.036 | -0.571 +/- 0.024 | -2.972 +/- 0.132 | 0.7500 | 0.0625 | 0.1875 |
| Final DINOv2 Vendi | 8.04 +/- 0.52 | 6.79 +/- 0.74 | 4.95 +/- 0.35 | 0.0625 | 0.0625 | 0.1875 |
| Final DINOv2 eRank | 25.34 +/- 0.62 | 23.49 +/- 0.64 | 20.92 +/- 1.36 | 0.0625 | 0.0625 | 1.0000 |
| Final DINOv2 KoLeo | -0.441 +/- 0.044 | -0.504 +/- 0.049 | -0.692 +/- 0.067 | 0.2500 | 0.0625 | 0.2500 |
| Final DINOv2 CosDist | 0.4485 +/- 0.0208 | 0.4088 +/- 0.0307 | 0.3344 +/- 0.0207 | 0.0625 | 0.0625 | 0.1250 |
| Native Revisit (lag10) | 0.0002 +/- 0.0002 | 0.0044 +/- 0.0016 | 0.0124 +/- 0.0045 | 0.0625 | 0.0625 | 1.0000 |
| Uniform DINOv2 Revisit (lag10) | 0.0002 +/- 0.0002 | 0.0044 +/- 0.0016 | 0.1046 +/- 0.0541 | 0.0625 | 0.0625 | 1.0000 |
| Final 2-View Jitter Var | 0.00515 +/- 0.00130 | 0.00488 +/- 0.00312 | 0.00824 +/- 0.00182 | 0.9375 | 0.0625 | 0.0625 |
| Final Hidden Nodes | 23.33 +/- 2.15 | 22.86 +/- 2.12 | 16.98 +/- 1.97 | 0.7500 | 0.0625 | 0.0625 |
| Final Enabled Conns | 76.44 +/- 7.89 | 73.14 +/- 4.94 | 55.46 +/- 3.15 | 0.4375 | 0.0625 | 0.1250 |
| Wall Time (s) | 85.8 +/- 12.9 | 162.2 +/- 4.7 | 87.7 +/- 1.2 | 0.0625 | 0.6875 | 0.0625 |

## Block 2 (C3 + B1): Fresh Matched-LR (3e-3) & Matched-Horizon (gen_0149.pt) UFR+X + Structural-Only B1

Zero pre-fix cached twins. Both Dense UFR+X and Sparse-DAG UFR forgetting were executed at identical `FORGET_LR = 3e-3` (`150` Adam steps, `right_half` `warm_shift`).

### Dense Layerized UFR+X and Structural-Only B1 Metrics (3 Seeds: 42, 137, 256)

| Metric | Layerized EFE | Layerized Dense SGD | Dense ReLU MLP |
| --- | --- | --- | --- |
| Twin PSNR (dB) | exact (max_diff < 1e-5) | 39.32 +/- 4.65 | 41.56 +/- 0.77 |
| Structural Hidden Neurons (B1) | 15.67 +/- 3.21 | 15.67 +/- 3.21 | 97.67 +/- 35.53 |
| All-Slot Hidden Neurons | 89.67 +/- 31.90 | 89.67 +/- 31.90 | 97.67 +/- 35.53 |
| Structural Novel Neurons | 15.67 +/- 3.21 | 15.67 +/- 3.21 | 97.67 +/- 35.53 |
| Empirical Novel Maps | 11.00 +/- 2.65 | 15.67 +/- 3.21 | 76.00 +/- 36.01 |
| Novel Map Fraction | 0.731 +/- 0.265 | 1.000 +/- 0.000 | 0.758 +/- 0.120 |
| Raw Hidden Sym Energy (B1) | 0.948 +/- 0.526 | 1.111 +/- 0.143 | 1.257 +/- 0.445 |
| All-Slot Raw Hidden Sym Energy | 0.951 +/- 0.264 | 1.142 +/- 0.320 | 1.257 +/- 0.445 |
| Raw Active Hidden Sym Energy (B1) | 1.162 +/- 0.567 | 1.111 +/- 0.143 | 1.556 +/- 0.477 |
| PCA Hidden Sym Energy (B1) | 1.174 +/- 0.418 | 1.264 +/- 0.139 | 1.618 +/- 0.303 |
| PCA PC1 Variance (%) | 86.7 +/- 7.8 | 87.9 +/- 10.3 | 67.7 +/- 6.8 |
| Col Sweep Jitter | 0.00284 +/- 0.00131 | 0.00427 +/- 0.00197 | 0.00934 +/- 0.00223 |
| Col Path Straightness | 0.210 +/- 0.077 | 0.220 +/- 0.073 | 0.142 +/- 0.010 |
| Dense Held-Out Forgetting MSE (lr=3e-3) | 0.02314 +/- 0.01941 | 0.01911 +/- 0.00835 | 0.01639 +/- 0.00278 |
| Dense DINOv2 Cosine Drift (lr=3e-3) | 0.3289 +/- 0.2288 | 0.3605 +/- 0.2692 | 0.2672 +/- 0.1115 |
| Dense In-Mask Final MSE (lr=3e-3) | 0.00058 +/- 0.00049 | 0.00084 +/- 0.00072 | 0.00051 +/- 0.00053 |

Dense UFR/FER Held-Out MSE ratio (EFE / Dense SGD): `1.21x` (paired p=0.7500); EFE / ReLU MLP: `1.41x` (paired p=1.0000).

### Sparse-DAG UFR Forgetting at Matched LR = 3e-3 (3 Seeds: 42, 137, 256)

| Seed | Sparse SGD Twin PSNR (dB) | EFE Held-Out MSE | SGD Held-Out MSE | EFE DINOv2 Drift | SGD DINOv2 Drift | EFE In-Mask MSE | SGD In-Mask MSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 40.00 | 0.00305 | 0.00641 | 0.4360 | 0.1252 | 0.00657 | 0.00574 |
| 137 | 31.09 | 0.00878 | 0.01900 | 0.3184 | 0.4197 | 0.00382 | 0.00309 |
| 256 | 37.81 | 0.01626 | 0.01050 | 0.3908 | 0.3104 | 0.00174 | 0.00097 |
| Mean +/- SD | 36.30 +/- 4.65 | 0.00937 +/- 0.00662 | 0.01197 +/- 0.00642 | 0.3817 +/- 0.0594 | 0.2851 +/- 0.1489 | 0.00404 +/- 0.00242 | 0.00327 +/- 0.00239 |

Sparse-DAG UFR/FER Held-Out MSE ratio (EFE / Sparse SGD at lr=3e-3): `0.78x` (paired p=0.7500).

## Block 3 (H1): Real DINOv2 CPPN Novel-vs-Seen Epistemic Variance Audit

Real 2,400-winner DINOv2 CPPN embedding sequence (Block 1 Seed 42) with held-out novel and near (cos ~ 0.97) real CPPN embeddings from Seeds 137, 256, 512, 1024.

| N | Real eRank | Novel cos | Near cos | RFF Novel Var | RFF Near Var | RFF Seen Var | RFF Nov/Seen | GP Novel Var | GP Near Var | GP Seen Var | GP Nov/Seen | RFF/GP Nov |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 200 | 43.57 | 0.552 | 0.919 | 0.4881 | 0.1833 | 0.0409 | 11.93x | 0.6260 | 0.2399 | 0.0429 | 14.61x | 0.780 |
| 600 | 61.16 | 0.583 | 0.928 | 0.2550 | 0.0878 | 0.0345 | 7.38x | 0.5703 | 0.2104 | 0.0424 | 13.46x | 0.447 |
| 1000 | 71.02 | 0.596 | 0.930 | 0.1515 | 0.0513 | 0.0287 | 5.28x | 0.5381 | 0.1936 | 0.0421 | 12.78x | 0.282 |
| 1600 | 79.05 | 0.612 | 0.935 | 0.0848 | 0.0304 | 0.0218 | 3.89x | 0.5049 | 0.1796 | 0.0417 | 12.11x | 0.168 |
| 2400 | 84.92 | 0.623 | 0.939 | 0.0511 | 0.0197 | 0.0165 | 3.09x | 0.4781 | 0.1676 | 0.0414 | 11.54x | 0.107 |
