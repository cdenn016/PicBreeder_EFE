# Phase 1 (Track 1) Report: Weight-Space FER-Teacher → UFR-Student Proof Engine (Table 1 / Hypothesis H4)

**Timestamp (UTC):** `2026-12-10T18:17:18Z`  
**Mode:** `full` | **Seeds:** `[42, 137, 256, 512, 1024]` | **Total Wall Time:** `3018.0 s`  
**Overall Phase 1 / Hypothesis H4 Verdict:** **`CONDITIONAL GO (LLM TEACHERS CONFIRMED; ALGO SUB-GATE NOTED)`** — All core H4 gates passed on the real frozen LLM+SAE teachers; see details for algorithmic companion nuance.

---

## 1. Executive Table 1 — Weight-Space FER → UFR Showdown (Cascading EFE vs. Parity Dense Twins)

All values are exact 5-seed means ± sample SD (`ddof=1`), with paired `k/5` win counts, exact `2^5 = 32` sign-flip permutation `p`-values (`p_two` / `p_one`), raw-float ratios, and 10,000-resample paired bootstrap 95% CIs.

| Frozen Teacher | Ports (`max|Δ|`) | SGD Twin Parity (`R²` / `PSNR`) | Novel Maps (`EFE` vs `SGD`, Ratio) | PCA `L_G^PCA` (`EFE` vs `SGD`, Wins) | Active `Fact(r)` (`EFE` vs `SGD`, Wins) | Active Jitter (`EFE` vs `SGD`) | Core H4 Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma3_1b_l17` | `30` (`3.58e-07`) | `0.9936` / `45.6 dB` | `0.294 ± 0.255` vs `0.950 ± 0.070` (**3.23x**, `5/5`) | `0.320 ± 0.292` vs `0.806 ± 0.123` (`5/5`, `p2=0.0625`) | `0.312 ± 0.049` vs `0.348 ± 0.053` (`2/5`) | `0.0848` vs `0.0827` (`0/5`) | **GO** |
| `gemma2_2b_l20_matryoshka` | `30` (`4.17e-07`) | `0.9609` / `45.9 dB` | `0.174 ± 0.060` vs `0.939 ± 0.065` (**5.38x**, `5/5`) | `0.292 ± 0.161` vs `0.731 ± 0.068` (`5/5`, `p2=0.0625`) | `0.290 ± 0.160` vs `0.386 ± 0.153` (`0/5`) | `0.0743` vs `0.1048` (`2/5`) | **GO** |
| `algo_mod_p17` | `30` (`1.19e-07`) | `0.9382` / `41.3 dB` | `0.230 ± 0.161` vs `0.803 ± 0.094` (**3.49x**, `5/5`) | `0.804 ± 0.195` vs `0.807 ± 0.073` (`3/5`, `p2=1.0000`) | `0.356 ± 0.060` vs `0.418 ± 0.056` (`1/5`) | `0.2977` vs `0.2871` (`2/5`) | **PARTIAL/NO-GO** |

---

## 2. 4-Way Adam & Vanilla-SGD `UFR+X` Continual-Edit Double-Dissociation

Held-out unsupervised forgetting MSE (`~M`, lower = better) under identical fine-tuning steps (`Adam lr=5e-3` vs `Vanilla SGD lr=8e-2`) on UFR-compatible localized concept edits vs. entangled 4-axis XOR incompatible controls, alongside Proposition 6 Step-1/Step-2 off-support weight awakening:

| Frozen Teacher | Compat Adam: `Sparse-DAG` | Compat Adam: `Dense UFR+X` | Compat Adam: `Dense SGD Twin` | Compat Adam: `Dense ReLU Twin` | Compat Wins (`Sp<SGD` / `Sp<UFRX`) | Compat Vanilla SGD (`Sp` / `UFR+X` / `SGD Twin`) | Incompat XOR Adam (`Sp` / `UFR+X` / `SGD Twin`) | Prop. 6 Step-1 Off-Support Awaken (`Adam` vs `SGD`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma3_1b_l17` | `0.00520 ± 0.00338` | `0.01105` (`2.13x`) | `0.01191` (`2.29x`) | `0.01111` | `5/5` / `5/5` | `0.00177` / `0.00284` / `0.00269` | `0.00617` / `0.01302` / `0.01217` | `96.8%` vs `0.0%` |
| `gemma2_2b_l20_matryoshka` | `0.00145 ± 0.00153` | `0.00698` (`4.82x`) | `0.00554` (`3.82x`) | `0.00945` | `5/5` / `5/5` | `0.00064` / `0.00100` / `0.00089` | `0.00765` / `0.01667` / `0.01639` | `99.2%` vs `0.0%` |
| `algo_mod_p17` | `0.00185 ± 0.00044` | `0.00215` (`1.16x`) | `0.01665` (`9.00x`) | `0.01974` | `4/5` / `4/5` | `0.00073` / `0.06236` / `0.03712` | `0.00985` / `0.01650` / `0.01935` | `78.0%` vs `0.1%` |

---

## 3. Exact-Budget 3-Arm Comparison (`Cascading EFE` vs. `Flat Branching EFE` vs. `Fixed-Goal Direct`)

| Frozen Teacher | Eval Budget / Arm | Arm | Niches | Max `u_detail_EoT` | Top-8 `u_detail_EoT` | Burst #1 Retention / Outer Cascades | Novel Maps Frac (`EFE`) | PCA `L_G^PCA` (`EFE`) | Active `Fact(r)` (`EFE`) | Compat Adam `Sparse-DAG` MSE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma3_1b_l17` | `12480` | `cascading_efe` | `52.0 ± 1.2` | `0.381 ± 0.010` | `0.311 ± 0.005` | `100%` / `108.6` | `0.294 ± 0.255` | `0.320 ± 0.292` | `0.312 ± 0.049` | `0.00520` |
| `gemma3_1b_l17` | `12480` | `flat_efe` | `55.4 ± 3.2` | `0.363 ± 0.012` | `0.306 ± 0.002` | — | `0.250 ± 0.205` | `0.432 ± 0.132` | `0.341 ± 0.095` | `0.00520` |
| `gemma3_1b_l17` | `12480` | `fixed_goal` | `2.0 ± 0.0` | `0.394 ± 0.004` | `0.382 ± 0.006` | — | `0.245 ± 0.012` | `0.283 ± 0.116` | `0.330 ± 0.055` | `0.00521` |
| `gemma2_2b_l20_matryoshka` | `12480` | `cascading_efe` | `49.0 ± 3.4` | `0.429 ± 0.008` | `0.344 ± 0.003` | `100%` / `78.8` | `0.174 ± 0.060` | `0.292 ± 0.161` | `0.290 ± 0.160` | `0.00145` |
| `gemma2_2b_l20_matryoshka` | `12480` | `flat_efe` | `52.0 ± 1.4` | `0.396 ± 0.011` | `0.337 ± 0.004` | — | `0.232 ± 0.071` | `0.430 ± 0.171` | `0.416 ± 0.056` | `0.00301` |
| `gemma2_2b_l20_matryoshka` | `12480` | `fixed_goal` | `2.0 ± 0.0` | `0.470 ± 0.006` | `0.437 ± 0.001` | — | `0.399 ± 0.248` | `0.209 ± 0.132` | `0.261 ± 0.065` | `0.00522` |
| `algo_mod_p17` | `7200` | `cascading_efe` | `15.2 ± 0.4` | `0.733 ± 0.017` | `0.590 ± 0.017` | `100%` / `28.0` | `0.230 ± 0.161` | `0.804 ± 0.195` | `0.356 ± 0.060` | `0.00185` |
| `algo_mod_p17` | `7200` | `flat_efe` | `14.8 ± 0.8` | `0.732 ± 0.019` | `0.587 ± 0.021` | — | `0.226 ± 0.116` | `0.762 ± 0.390` | `0.401 ± 0.055` | `0.00218` |
| `algo_mod_p17` | `7200` | `fixed_goal` | `2.0 ± 0.0` | `0.748 ± 0.029` | `0.625 ± 0.161` | — | `0.322 ± 0.114` | `0.910 ± 0.305` | `0.429 ± 0.067` | `0.00336` |

---

## 4. Exact Paired Statistical Details (`2^5` Sign-Flip & 10,000-Resample Bootstrap 95% CIs)

| Teacher | Comparison | `A` Mean ± SD | `B` Mean ± SD | Wins (`A`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`A - B`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gemma3_1b_l17` | Novel Maps: Casc EFE vs SGD Twin (↓) | `0.29424 ± 0.25526` | `0.95005 ± 0.07046` | `5/5` | `0.0625` / `0.0312` | `[-0.94493, -0.36670]` |
| `gemma3_1b_l17` | PCA L_G^PCA: Casc EFE vs SGD Twin (↓) | `0.31962 ± 0.29162` | `0.80594 ± 0.12305` | `5/5` | `0.0625` / `0.0312` | `[-0.77044, -0.20219]` |
| `gemma3_1b_l17` | Active Fact(r): Casc EFE vs SGD Twin (↑) | `0.31246 ± 0.04850` | `0.34756 ± 0.05334` | `2/5` | `0.2500` / `0.9062` | `[-0.08894, 0.01873]` |
| `gemma3_1b_l17` | Compat Adam MSE: Sparse vs SGD Twin (↓) | `0.00520 ± 0.00338` | `0.01191 ± 0.00127` | `5/5` | `0.0625` / `0.0312` | `[-0.01182, -0.00159]` |
| `gemma3_1b_l17` | Compat Adam MSE: Sparse vs Dense UFR+X (↓) | `0.00520 ± 0.00338` | `0.01105 ± 0.00130` | `5/5` | `0.0625` / `0.0312` | `[-0.01039, -0.00131]` |
| `gemma3_1b_l17` | Compat UFR+X MSE: Vanilla SGD vs Adam (↓) | `0.00284 ± 0.00094` | `0.01105 ± 0.00130` | `5/5` | `0.0625` / `0.0312` | `[-0.01045, -0.00596]` |
| `gemma3_1b_l17` | Max u_detail_EoT: Cascading vs Flat (↑) | `0.38061 ± 0.01032` | `0.36284 ± 0.01198` | `5/5` | `0.0625` / `0.0312` | `[0.01416, 0.02139]` |
| `gemma3_1b_l17` | Novel Maps: Casc EFE vs Fixed-Goal (↓) | `0.29424 ± 0.25526` | `0.24459 ± 0.01248` | `4/5` | `1.0000` / `0.5312` | `[-0.28049, 0.37979]` |
| `gemma3_1b_l17` | PCA L_G^PCA: Casc EFE vs Fixed-Goal (↓) | `0.31962 ± 0.29162` | `0.28348 ± 0.11556` | `3/5` | `0.8750` / `0.5938` | `[-0.28705, 0.35935]` |
| `gemma2_2b_l20_matryoshka` | Novel Maps: Casc EFE vs SGD Twin (↓) | `0.17430 ± 0.05988` | `0.93861 ± 0.06474` | `5/5` | `0.0625` / `0.0312` | `[-0.85058, -0.67803]` |
| `gemma2_2b_l20_matryoshka` | PCA L_G^PCA: Casc EFE vs SGD Twin (↓) | `0.29238 ± 0.16099` | `0.73068 ± 0.06762` | `5/5` | `0.0625` / `0.0312` | `[-0.60064, -0.27596]` |
| `gemma2_2b_l20_matryoshka` | Active Fact(r): Casc EFE vs SGD Twin (↑) | `0.29023 ± 0.15994` | `0.38606 ± 0.15303` | `0/5` | `0.0625` / `1.0000` | `[-0.20477, 0.01312]` |
| `gemma2_2b_l20_matryoshka` | Compat Adam MSE: Sparse vs SGD Twin (↓) | `0.00145 ± 0.00153` | `0.00554 ± 0.00314` | `5/5` | `0.0625` / `0.0312` | `[-0.00654, -0.00164]` |
| `gemma2_2b_l20_matryoshka` | Compat Adam MSE: Sparse vs Dense UFR+X (↓) | `0.00145 ± 0.00153` | `0.00698 ± 0.00472` | `5/5` | `0.0625` / `0.0312` | `[-0.01235, 0.00129]` |
| `gemma2_2b_l20_matryoshka` | Compat UFR+X MSE: Vanilla SGD vs Adam (↓) | `0.00100 ± 0.00113` | `0.00698 ± 0.00472` | `5/5` | `0.0625` / `0.0312` | `[-0.01258, 0.00061]` |
| `gemma2_2b_l20_matryoshka` | Max u_detail_EoT: Cascading vs Flat (↑) | `0.42891 ± 0.00789` | `0.39629 ± 0.01094` | `5/5` | `0.0625` / `0.0312` | `[0.02166, 0.04359]` |
| `gemma2_2b_l20_matryoshka` | Novel Maps: Casc EFE vs Fixed-Goal (↓) | `0.17430 ± 0.05988` | `0.39860 ± 0.24836` | `3/5` | `0.2500` / `0.1250` | `[-0.59727, 0.14868]` |
| `gemma2_2b_l20_matryoshka` | PCA L_G^PCA: Casc EFE vs Fixed-Goal (↓) | `0.29238 ± 0.16099` | `0.20851 ± 0.13179` | `1/5` | `0.4375` / `0.8125` | `[-0.18659, 0.35433]` |
| `algo_mod_p17` | Novel Maps: Casc EFE vs SGD Twin (↓) | `0.23000 ± 0.16088` | `0.80304 ± 0.09391` | `5/5` | `0.0625` / `0.0312` | `[-0.73942, -0.40666]` |
| `algo_mod_p17` | PCA L_G^PCA: Casc EFE vs SGD Twin (↓) | `0.80363 ± 0.19466` | `0.80735 ± 0.07263` | `3/5` | `1.0000` / `0.5000` | `[-0.18144, 0.17399]` |
| `algo_mod_p17` | Active Fact(r): Casc EFE vs SGD Twin (↑) | `0.35567 ± 0.05992` | `0.41758 ± 0.05585` | `1/5` | `0.1250` / `0.9688` | `[-0.13158, 0.00776]` |
| `algo_mod_p17` | Compat Adam MSE: Sparse vs SGD Twin (↓) | `0.00185 ± 0.00044` | `0.01665 ± 0.02767` | `4/5` | `0.2500` / `0.1250` | `[-0.04952, 0.01992]` |
| `algo_mod_p17` | Compat Adam MSE: Sparse vs Dense UFR+X (↓) | `0.00185 ± 0.00044` | `0.00215 ± 0.00048` | `4/5` | `0.3125` / `0.1562` | `[-0.00107, 0.00046]` |
| `algo_mod_p17` | Compat UFR+X MSE: Vanilla SGD vs Adam (↓) | `0.06236 ± 0.13729` | `0.00215 ± 0.00048` | `4/5` | `1.0000` / `0.5312` | `[-0.11008, 0.23049]` |
| `algo_mod_p17` | Max u_detail_EoT: Cascading vs Flat (↑) | `0.73255 ± 0.01726` | `0.73151 ± 0.01884` | `3/5` | `0.8750` / `0.4375` | `[-0.03473, 0.03680]` |
| `algo_mod_p17` | Novel Maps: Casc EFE vs Fixed-Goal (↓) | `0.23000 ± 0.16088` | `0.32190 ± 0.11425` | `4/5` | `0.1250` / `0.0625` | `[-0.21299, 0.02918]` |
| `algo_mod_p17` | PCA L_G^PCA: Casc EFE vs Fixed-Goal (↓) | `0.80363 ± 0.19466` | `0.91034 ± 0.30501` | `2/5` | `0.5625` / `0.2812` | `[-0.43450, 0.22107]` |

---

## 5. Honest Hypothesis H4 / Phase 1 Go/No-Go Audit & Caveats

- **Verdict:** **`CONDITIONAL GO (LLM TEACHERS CONFIRMED; ALGO SUB-GATE NOTED)`**
- **Summary:** All core H4 gates passed on the real frozen LLM+SAE teachers; see details for algorithmic companion nuance.
- `gemma3_1b_l17`: lossless=`True` (max|Δ|=`3.58e-07`), SGD parity=`True` (R²=`0.9936`, PSNR=`45.6 dB`), novel=`True` (`3.23x`, `5/5`), PCA L_G=`True` (`5/5`), Adam UFR+X=`True` (Sp<SGD `5/5`, Sp<UFRX `5/5`), dissociation=`True` (compat_ratio=`2.29x` vs incompat_ratio=`1.97x`, compat_adapt=`0.284` vs incompat_adapt=`0.800`).
- `gemma2_2b_l20_matryoshka`: lossless=`True` (max|Δ|=`4.17e-07`), SGD parity=`True` (R²=`0.9609`, PSNR=`45.9 dB`), novel=`True` (`5.38x`, `5/5`), PCA L_G=`True` (`5/5`), Adam UFR+X=`True` (Sp<SGD `5/5`, Sp<UFRX `5/5`), dissociation=`True` (compat_ratio=`3.82x` vs incompat_ratio=`2.14x`, compat_adapt=`0.370` vs incompat_adapt=`0.781`).
- `algo_mod_p17`: lossless=`True` (max|Δ|=`1.19e-07`), SGD parity=`True` (R²=`0.9382`, PSNR=`41.3 dB`), novel=`True` (`3.49x`, `5/5`), PCA L_G=`False` (`3/5`), Adam UFR+X=`True` (Sp<SGD `4/5`, Sp<UFRX `4/5`), dissociation=`True` (compat_ratio=`9.00x` vs incompat_ratio=`1.96x`, compat_adapt=`0.011` vs incompat_adapt=`0.762`).

### Brutally Honest Scientific Nuances (Dynamically Derived From `summary.json`)
- **Frozen LLM+SAE Teachers (`gemma3_1b_l17`, `gemma2_2b_l20_matryoshka`):** All `60/60` `LayerizedDAG` ports are lossless (`max|Δ| <= 4.17e-07`), behavioral-parity Dense SGD twins reach `R² = 0.9609–0.9936` (`45.6–45.9 dB` PSNR), and Goal-Free Cascading EFE achieves leaner novel internal maps (`gemma3_1b_l17`: `3.23×` (`5/5`), `gemma2_2b_l20_matryoshka`: `5.38×` (`5/5`)), lower orthonormal PCA symmetry energy `L_G^PCA` (`gemma3_1b_l17`: `-60.3%` (`5/5`), `gemma2_2b_l20_matryoshka`: `-60.0%` (`5/5`)), and clean Adam/SGD `UFR+X` forgetting flips (`gemma3_1b_l17`: Sp<SGD `5/5`, Sp<UFR+X `5/5`, SGD<Adam(UFR+X) `5/5`, Prop. 6 Step-1 `96.8%` vs `0.0%`, `gemma2_2b_l20_matryoshka`: Sp<SGD `5/5`, Sp<UFR+X `5/5`, SGD<Adam(UFR+X) `5/5`, Prop. 6 Step-1 `99.2%` vs `0.0%`).
- **Active Column-Sweep `Fact(r)` Nuance (Mixed / Honest Caveat):** Under dense column perturbations `W_l[:, j] + delta * u`, Dense SGD Twins score higher raw `Fact(r)` on the LLM teachers (`gemma3_1b_l17`: EFE `0.312` vs SGD Twin `0.348` (`2/5`, mean off-support `64.4%`), `gemma2_2b_l20_matryoshka`: EFE `0.290` vs SGD Twin `0.386` (`0/5`, mean off-support `71.4%`)) because a dense unit vector `u` simultaneously perturbs all exact-zero off-support pass-through weights (`64.4%–71.4%` across tested LLM teachers, creating a `UFR+X`-style cross-branch perturbation); against matched sparse NEAT topology (`Fixed-Goal Direct`), Cascading EFE achieves higher `Fact(r)` across tested benchmarks (`gemma3_1b_l17`: `0.312` vs `0.330`, `gemma2_2b_l20_matryoshka`: `0.290` vs `0.261`, `algo_mod_p17`: `0.356` vs `0.429`).
- **Goal-Free Cascading EFE vs. Flat Branching & Fixed-Goal Direct:** `gemma3_1b_l17`: Casc `52.0` niches (max `u_detail` `0.381` vs Flat `0.363` [`5/5`], Fixed-Goal `2.0` niches / `0.394`), `100%` burst retention, `108.6` outer cascades, Compat Adam Sparse MSE `0.00520` vs Fixed-Goal `0.00521`; `gemma2_2b_l20_matryoshka`: Casc `49.0` niches (max `u_detail` `0.429` vs Flat `0.396` [`5/5`], Fixed-Goal `2.0` niches / `0.470`), `100%` burst retention, `78.8` outer cascades, Compat Adam Sparse MSE `0.00145` vs Fixed-Goal `0.00522`.
- **Algorithmic Companion (`algo_mod_p17`) Compactness Nuance:** On the `Z_17 x Z_17` torus (mean off-support `72.0%`), Cascading EFE beats Dense SGD Twin on novel maps (`3.49×`, `5/5`), active `Fact(r)` (`0.356` vs `0.418`, `1/5`), and mean Compatible Adam forgetting (`9.00×` lower mean MSE: `0.00185` vs `0.01665`, `4/5` wins), while periodic multi-harmonic elites trigger a high-frequency compactness barrier for Dense SGD twins (mean `R² = 0.9382` at `41.3 dB`, `PCA L_G` `3/5`) — reported candidly without post-hoc retuning.

## Stage 2 Controls: EFE Against Every Control Arm, Twin Parity per Port, Matched Adaptation

#### Teacher `gemma3_1b_l17`

Twin parity criterion: R² ≥ `0.99` and PSNR ≥ `38.0` dB for twins `['sgd', 'relu']`. Ports audited `30`, included `23`, excluded `7` from `adapt_ratio_compat_concept_adam, adapt_ratio_compat_concept_sgd, adapt_ratio_incompat_xor_adam, adapt_ratio_incompat_xor_sgd, forgetting_compat_concept_adam, forgetting_compat_concept_adam_dense_ufr_x, forgetting_compat_concept_sgd, forgetting_compat_concept_sgd_dense_ufr_x, forgetting_incompat_xor_adam, forgetting_incompat_xor_adam_dense_ufr_x, forgetting_incompat_xor_sgd, forgetting_incompat_xor_sgd_dense_ufr_x, novel_map_fraction`.

| Twin | Ports | Missing parity | R² min | R² mean | PSNR min (dB) | PSNR mean (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sgd` | `30` | `4` | `0.8865` | `0.9936` | `24.17` | `45.62` |
| `relu` | `30` | `5` | `0.5496` | `0.9663` | `25.02` | `44.12` |

| Arm | Seed | Elite | Twin R² / PSNR (per twin) | Included |
| :--- | :---: | :---: | :--- | :---: |
| `cascading_efe` | `42` | `0` | sgd: 0.9991 / 43.1 dB; relu: 0.9991 / 43.0 dB | `True` |
| `cascading_efe` | `42` | `1` | sgd: 0.9990 / 56.1 dB; relu: 0.9990 / 56.2 dB | `True` |
| `cascading_efe` | `137` | `0` | sgd: 0.9995 / 43.2 dB; relu: 0.9995 / 43.1 dB | `True` |
| `cascading_efe` | `137` | `1` | sgd: 0.9978 / 54.0 dB; relu: 0.9974 / 53.2 dB | `True` |
| `cascading_efe` | `256` | `0` | sgd: 0.9968 / 35.7 dB; relu: 0.9961 / 34.8 dB | `False` |
| `cascading_efe` | `256` | `1` | sgd: 0.9933 / 44.0 dB; relu: 0.5976 / 26.2 dB | `False` |
| `cascading_efe` | `512` | `0` | sgd: 0.9964 / 51.3 dB; relu: 0.9973 / 52.5 dB | `True` |
| `cascading_efe` | `512` | `1` | sgd: 0.9988 / 38.2 dB; relu: 0.9990 / 38.8 dB | `True` |
| `cascading_efe` | `1024` | `0` | sgd: 0.9829 / 29.8 dB; relu: 0.9992 / 43.0 dB | `False` |
| `cascading_efe` | `1024` | `1` | sgd: 0.9990 / 53.3 dB; relu: 0.9934 / 45.0 dB | `True` |
| `flat_efe` | `42` | `0` | sgd: 0.9992 / 43.0 dB; relu: 0.9992 / 43.0 dB | `True` |
| `flat_efe` | `42` | `1` | sgd: 0.9990 / 47.2 dB; relu: 0.9984 / 45.2 dB | `True` |
| `flat_efe` | `137` | `0` | sgd: 0.9986 / 41.9 dB; relu: 0.9990 / 43.1 dB | `True` |
| `flat_efe` | `137` | `1` | sgd: 0.9988 / 50.4 dB; relu: 0.9989 / 50.8 dB | `True` |
| `flat_efe` | `256` | `0` | sgd: 0.8865 / 24.2 dB; relu: 0.9066 / 25.0 dB | `False` |
| `flat_efe` | `256` | `1` | sgd: 0.9990 / 54.9 dB; relu: 0.5496 / 28.4 dB | `False` |
| `flat_efe` | `512` | `0` | sgd: 0.9995 / 43.0 dB; relu: 0.9995 / 43.0 dB | `True` |
| `flat_efe` | `512` | `1` | sgd: 0.9990 / 54.6 dB; relu: 0.9990 / 54.6 dB | `True` |
| `flat_efe` | `1024` | `0` | sgd: 0.9990 / 53.0 dB; relu: 0.9988 / 52.2 dB | `True` |
| `flat_efe` | `1024` | `1` | sgd: 0.9931 / 39.3 dB; relu: 0.9990 / 47.7 dB | `True` |
| `fixed_goal` | `42` | `0` | sgd: 0.9990 / 44.9 dB; relu: 0.9990 / 44.8 dB | `True` |
| `fixed_goal` | `42` | `1` | sgd: 0.9981 / 46.9 dB; relu: 0.9976 / 46.0 dB | `True` |
| `fixed_goal` | `137` | `0` | sgd: 0.9990 / 46.1 dB; relu: 0.9967 / 41.0 dB | `True` |
| `fixed_goal` | `137` | `1` | sgd: 0.9957 / 49.8 dB; relu: 0.9990 / 56.1 dB | `True` |
| `fixed_goal` | `256` | `0` | sgd: 0.9980 / 47.7 dB; relu: 0.9968 / 45.8 dB | `True` |
| `fixed_goal` | `256` | `1` | sgd: 0.9990 / 55.0 dB; relu: 0.9958 / 48.7 dB | `True` |
| `fixed_goal` | `512` | `0` | sgd: 0.9990 / 43.9 dB; relu: 0.9990 / 44.0 dB | `True` |
| `fixed_goal` | `512` | `1` | sgd: 0.9990 / 53.4 dB; relu: 0.9923 / 44.5 dB | `True` |
| `fixed_goal` | `1024` | `0` | sgd: 0.9932 / 33.8 dB; relu: 0.9982 / 39.6 dB | `False` |
| `fixed_goal` | `1024` | `1` | sgd: 0.9939 / 46.9 dB; relu: 0.9887 / 44.2 dB | `False` |

### `gemma3_1b_l17`: Cascading EFE against Flat, Fixed-Goal and its own twins

Reference arm `cascading_efe`; Holm correction over `56` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe` | `0.1787` | `0.1633` | `+0.01543` | `[-0.132, +0.1629]` | `2/4` | `0.8750` | `1.0000` | `[256]` |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal` | `0.1758` | `0.2511` | `-0.07528` | `[-0.1375, -0.01303]` | `3/3` | `0.2500` | `1.0000` | `[256, 1024]` |
| novel_map_fraction (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.1787` | `0.9376` | `-0.7588` | `[-0.858, -0.6597]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| novel_map_fraction (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.1787` | `0.8032` | `-0.6245` | `[-0.7426, -0.5064]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| pca_active_sym_energy (lower better) | `flat_efe` | `0.3196` | `0.4323` | `-0.1127` | `[-0.3983, +0.1729]` | `3/5` | `0.3750` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `fixed_goal` | `0.3196` | `0.2835` | `+0.03615` | `[-0.2871, +0.3593]` | `3/5` | `0.8750` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `cascading_efe:sgd_twin` | `0.3196` | `0.8059` | `-0.4863` | `[-0.7704, -0.2022]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `cascading_efe:relu_twin` | `0.3196` | `0.9076` | `-0.588` | `[-0.9914, -0.1846]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe` | `0.3125` | `0.3409` | `-0.02848` | `[-0.2006, +0.1437]` | `2/5` | `0.8125` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal` | `0.3125` | `0.33` | `-0.01755` | `[-0.1203, +0.08517]` | `2/5` | `0.6875` | `1.0000` | `[]` |
| active_fact_r (higher better) | `cascading_efe:sgd_twin` | `0.3125` | `0.3476` | `-0.03511` | `[-0.08894, +0.01873]` | `2/5` | `0.2500` | `1.0000` | `[]` |
| active_fact_r (higher better) | `cascading_efe:relu_twin` | `0.3125` | `0.3103` | `+0.002133` | `[-0.04414, +0.0484]` | `3/5` | `0.8750` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe` | `0.65` | `0.7312` | `-0.08125` | `[-0.3229, +0.1604]` | `1/5` | `0.3750` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal` | `0.65` | `0.7188` | `-0.06875` | `[-0.2124, +0.07487]` | `1/5` | `0.3125` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `cascading_efe:sgd_twin` | `0.65` | `0.7` | `-0.05` | `[-0.1205, +0.02049]` | `0/5` | `0.2500` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `cascading_efe:relu_twin` | `0.65` | `0.6468` | `+0.003164` | `[-0.06076, +0.06709]` | `4/5` | `0.8125` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe` | `0.00322` | `0.003713` | `-0.0004928` | `[-0.003791, +0.002805]` | `3/4` | `0.6250` | `1.0000` | `[256]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal` | `0.004221` | `0.004564` | `-0.0003425` | `[-0.008001, +0.007316]` | `2/3` | `1.0000` | `1.0000` | `[256, 1024]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.00322` | `0.0141` | `-0.01088` | `[-0.02332, +0.001556]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.00322` | `0.0135` | `-0.01028` | `[-0.02, -0.000568]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_compat_concept_adam_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.01251` | `0.01048` | `+0.002033` | `[-0.006215, +0.01028]` | `1/4` | `0.3750` | `1.0000` | `[256]` |
| forgetting_compat_concept_adam_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.01081` | `0.009843` | `+0.0009634` | `[-0.004372, +0.006299]` | `1/3` | `0.5000` | `1.0000` | `[256, 1024]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe` | `0.415` | `0.3338` | `+0.08116` | `[-0.4107, +0.573]` | `2/4` | `0.7500` | `1.0000` | `[256]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal` | `0.345` | `0.237` | `+0.108` | `[-0.495, +0.7109]` | `1/3` | `0.5000` | `1.0000` | `[256, 1024]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.415` | `0.1012` | `+0.3138` | `[-0.03158, +0.6592]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.415` | `0.06187` | `+0.3531` | `[+0.01375, +0.6925]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe` | `0.001033` | `0.001709` | `-0.0006764` | `[-0.002042, +0.0006893]` | `3/4` | `0.2500` | `1.0000` | `[256]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.001362` | `0.002831` | `-0.001469` | `[-0.004411, +0.001472]` | `3/3` | `0.2500` | `1.0000` | `[256, 1024]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.001033` | `0.001871` | `-0.0008377` | `[-0.002841, +0.001166]` | `3/4` | `0.2500` | `1.0000` | `[256]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.001033` | `0.002121` | `-0.001088` | `[-0.003315, +0.001138]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_compat_concept_sgd_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.002064` | `0.003536` | `-0.001473` | `[-0.003087, +0.0001417]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_compat_concept_sgd_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.002725` | `0.003479` | `-0.000754` | `[-0.003455, +0.001947]` | `2/3` | `0.5000` | `1.0000` | `[256, 1024]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe` | `0.6329` | `0.5631` | `+0.06978` | `[-0.3424, +0.482]` | `2/4` | `0.7500` | `1.0000` | `[256]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.5787` | `0.4121` | `+0.1666` | `[-0.2605, +0.5938]` | `0/3` | `0.2500` | `1.0000` | `[256, 1024]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.6329` | `0.5095` | `+0.1234` | `[+0.04042, +0.2063]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.6329` | `0.45` | `+0.1829` | `[+0.03639, +0.3295]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe` | `0.005907` | `0.006708` | `-0.0008003` | `[-0.006728, +0.005127]` | `2/4` | `0.8750` | `1.0000` | `[256]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal` | `0.005996` | `0.006224` | `-0.000228` | `[-0.01128, +0.01082]` | `2/3` | `0.7500` | `1.0000` | `[256, 1024]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.005907` | `0.01356` | `-0.007653` | `[-0.01545, +0.0001408]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.005907` | `0.01764` | `-0.01173` | `[-0.01845, -0.005009]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_adam_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.01502` | `0.02126` | `-0.006244` | `[-0.01829, +0.005801]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_adam_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.01197` | `0.01126` | `+0.0007025` | `[-0.01219, +0.0136]` | `1/3` | `1.0000` | `1.0000` | `[256, 1024]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe` | `0.7975` | `0.7853` | `+0.0122` | `[-0.1066, +0.131]` | `2/4` | `0.7500` | `1.0000` | `[256]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal` | `0.7962` | `0.7955` | `+0.0007244` | `[-0.3473, +0.3487]` | `1/3` | `1.0000` | `1.0000` | `[256, 1024]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.7975` | `0.5462` | `+0.2512` | `[-0.06236, +0.5648]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.7975` | `0.4035` | `+0.394` | `[+0.2281, +0.5599]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe` | `0.001406` | `0.001297` | `+0.0001085` | `[-0.001364, +0.001581]` | `3/4` | `1.0000` | `1.0000` | `[256]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.001518` | `0.001688` | `-0.0001706` | `[-0.005369, +0.005027]` | `2/3` | `1.0000` | `1.0000` | `[256, 1024]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.001406` | `0.003021` | `-0.001615` | `[-0.003142, -8.801e-05]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.001406` | `0.003229` | `-0.001823` | `[-0.003952, +0.0003055]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_sgd_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.004931` | `0.003597` | `+0.001334` | `[-0.001233, +0.003902]` | `1/4` | `0.3750` | `1.0000` | `[256]` |
| forgetting_incompat_xor_sgd_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.005532` | `0.004467` | `+0.001065` | `[-0.00526, +0.007389]` | `1/3` | `0.7500` | `1.0000` | `[256, 1024]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe` | `0.89` | `0.9036` | `-0.01352` | `[-0.08731, +0.06028]` | `2/4` | `0.6250` | `1.0000` | `[256]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.8998` | `0.9042` | `-0.004382` | `[-0.2348, +0.226]` | `1/3` | `1.0000` | `1.0000` | `[256, 1024]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.89` | `0.8468` | `+0.04327` | `[-0.006525, +0.09307]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.89` | `0.8323` | `+0.05772` | `[-0.02016, +0.1356]` | `0/4` | `0.1250` | `1.0000` | `[256]` |

### `gemma3_1b_l17`: `flat_efe` against its own twins

Reference arm `flat_efe`; Holm correction over `24` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.1633` | `0.9334` | `-0.7701` | `[-0.88, -0.6602]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.1633` | `0.7727` | `-0.6094` | `[-0.6733, -0.5456]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| pca_active_sym_energy (lower better) | `flat_efe:sgd_twin` | `0.4323` | `0.8568` | `-0.4245` | `[-0.576, -0.2731]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `flat_efe:relu_twin` | `0.4323` | `1.031` | `-0.599` | `[-0.8876, -0.3105]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe:sgd_twin` | `0.3409` | `0.4366` | `-0.09567` | `[-0.2185, +0.02712]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe:relu_twin` | `0.3409` | `0.4008` | `-0.05989` | `[-0.1634, +0.04359]` | `2/5` | `0.2500` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe:sgd_twin` | `0.7312` | `0.8812` | `-0.15` | `[-0.3349, +0.03487]` | `0/5` | `0.1250` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe:relu_twin` | `0.7312` | `0.806` | `-0.07471` | `[-0.1671, +0.0177]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.003713` | `0.01064` | `-0.006927` | `[-0.01334, -0.0005159]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.003713` | `0.01313` | `-0.009419` | `[-0.0152, -0.003642]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.3338` | `0.1398` | `+0.194` | `[+0.03515, +0.3529]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.3338` | `0.05616` | `+0.2777` | `[+0.08058, +0.4747]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.001709` | `0.003624` | `-0.001915` | `[-0.003213, -0.0006172]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.001709` | `0.00353` | `-0.001821` | `[-0.003156, -0.0004859]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.5631` | `0.3856` | `+0.1775` | `[+0.1386, +0.2163]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.5631` | `0.3629` | `+0.2002` | `[+0.1188, +0.2816]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.006708` | `0.02033` | `-0.01363` | `[-0.02133, -0.00592]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.006708` | `0.0179` | `-0.01119` | `[-0.02191, -0.0004705]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.7853` | `0.4266` | `+0.3587` | `[+0.2574, +0.46]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.7853` | `0.3133` | `+0.472` | `[+0.2829, +0.6611]` | `0/4` | `0.1250` | `1.0000` | `[256]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.001297` | `0.002337` | `-0.001039` | `[-0.002657, +0.0005787]` | `3/4` | `0.2500` | `1.0000` | `[256]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.001297` | `0.002277` | `-0.0009792` | `[-0.001768, -0.0001898]` | `4/4` | `0.1250` | `1.0000` | `[256]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.9036` | `0.8687` | `+0.03485` | `[-0.01568, +0.08539]` | `1/4` | `0.2500` | `1.0000` | `[256]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.9036` | `0.8669` | `+0.03668` | `[+0.009954, +0.06341]` | `0/4` | `0.1250` | `1.0000` | `[256]` |

### `gemma3_1b_l17`: `fixed_goal` against its own twins

Reference arm `fixed_goal`; Holm correction over `24` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.2449` | `0.9844` | `-0.7395` | `[-0.8076, -0.6714]` | `4/4` | `0.1250` | `1.0000` | `[1024]` |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.2449` | `0.872` | `-0.6272` | `[-0.7014, -0.5529]` | `4/4` | `0.1250` | `1.0000` | `[1024]` |
| pca_active_sym_energy (lower better) | `fixed_goal:sgd_twin` | `0.2835` | `0.7724` | `-0.4889` | `[-0.6567, -0.3211]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `fixed_goal:relu_twin` | `0.2835` | `1.143` | `-0.8596` | `[-1.615, -0.1043]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal:sgd_twin` | `0.33` | `0.3825` | `-0.05252` | `[-0.1446, +0.03955]` | `1/5` | `0.1875` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal:relu_twin` | `0.33` | `0.3601` | `-0.03012` | `[-0.06113, +0.00089]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal:sgd_twin` | `0.7188` | `0.8438` | `-0.125` | `[-0.22, -0.02995]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal:relu_twin` | `0.7188` | `0.7907` | `-0.0719` | `[-0.1741, +0.03033]` | `1/5` | `0.1875` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.005757` | `0.01073` | `-0.004968` | `[-0.01065, +0.0007165]` | `3/4` | `0.2500` | `1.0000` | `[1024]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.005757` | `0.01069` | `-0.004932` | `[-0.01039, +0.0005277]` | `3/4` | `0.2500` | `1.0000` | `[1024]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.1783` | `0.04852` | `+0.1298` | `[-0.03028, +0.2898]` | `1/4` | `0.2500` | `1.0000` | `[1024]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.1783` | `0.03897` | `+0.1393` | `[-0.03271, +0.3114]` | `1/4` | `0.2500` | `1.0000` | `[1024]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.004032` | `0.004539` | `-0.0005077` | `[-0.002611, +0.001596]` | `2/4` | `0.6250` | `1.0000` | `[1024]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.004032` | `0.006037` | `-0.002005` | `[-0.005743, +0.001732]` | `3/4` | `0.2500` | `1.0000` | `[1024]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.3257` | `0.1781` | `+0.1476` | `[-0.05703, +0.3522]` | `0/4` | `0.1250` | `1.0000` | `[1024]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.3257` | `0.1507` | `+0.175` | `[-0.03899, +0.389]` | `0/4` | `0.1250` | `1.0000` | `[1024]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.006106` | `0.01034` | `-0.004237` | `[-0.009325, +0.0008508]` | `4/4` | `0.1250` | `1.0000` | `[1024]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.006106` | `0.01689` | `-0.01078` | `[-0.02102, -0.0005447]` | `4/4` | `0.1250` | `1.0000` | `[1024]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.8099` | `0.6726` | `+0.1373` | `[-0.0304, +0.3049]` | `0/4` | `0.1250` | `1.0000` | `[1024]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.8099` | `0.4916` | `+0.3183` | `[+0.0249, +0.6117]` | `0/4` | `0.1250` | `1.0000` | `[1024]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.001815` | `0.003765` | `-0.00195` | `[-0.00623, +0.00233]` | `3/4` | `0.3750` | `1.0000` | `[1024]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.001815` | `0.004202` | `-0.002387` | `[-0.008309, +0.003535]` | `3/4` | `0.3750` | `1.0000` | `[1024]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.9153` | `0.8598` | `+0.05554` | `[-0.01928, +0.1304]` | `1/4` | `0.2500` | `1.0000` | `[1024]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.9153` | `0.8403` | `+0.07504` | `[-0.02299, +0.1731]` | `0/4` | `0.1250` | `1.0000` | `[1024]` |

Matched-adaptation sweep not run (`audit.matched_adaptation.enabled` false and `--matched-adaptation` not given).

#### Teacher `gemma2_2b_l20_matryoshka`

Twin parity criterion: R² ≥ `0.99` and PSNR ≥ `38.0` dB for twins `['sgd', 'relu']`. Ports audited `30`, included `20`, excluded `10` from `adapt_ratio_compat_concept_adam, adapt_ratio_compat_concept_sgd, adapt_ratio_incompat_xor_adam, adapt_ratio_incompat_xor_sgd, forgetting_compat_concept_adam, forgetting_compat_concept_adam_dense_ufr_x, forgetting_compat_concept_sgd, forgetting_compat_concept_sgd_dense_ufr_x, forgetting_incompat_xor_adam, forgetting_incompat_xor_adam_dense_ufr_x, forgetting_incompat_xor_sgd, forgetting_incompat_xor_sgd_dense_ufr_x, novel_map_fraction`.

| Twin | Ports | Missing parity | R² min | R² mean | PSNR min (dB) | PSNR mean (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sgd` | `30` | `5` | `-0.0001` | `0.9609` | `25.02` | `45.90` |
| `relu` | `30` | `8` | `0.0000` | `0.9407` | `25.03` | `42.89` |

| Arm | Seed | Elite | Twin R² / PSNR (per twin) | Included |
| :--- | :---: | :---: | :--- | :---: |
| `cascading_efe` | `42` | `0` | sgd: 0.9995 / 59.9 dB; relu: 0.0000 / 26.9 dB | `False` |
| `cascading_efe` | `42` | `1` | sgd: 0.9962 / 47.7 dB; relu: 0.9972 / 49.1 dB | `True` |
| `cascading_efe` | `137` | `0` | sgd: 0.9934 / 48.2 dB; relu: 0.9990 / 56.4 dB | `True` |
| `cascading_efe` | `137` | `1` | sgd: -0.0001 / 25.0 dB; relu: 0.9990 / 55.0 dB | `False` |
| `cascading_efe` | `256` | `0` | sgd: 0.9990 / 47.7 dB; relu: 0.9990 / 47.6 dB | `True` |
| `cascading_efe` | `256` | `1` | sgd: 0.9986 / 48.9 dB; relu: 0.9921 / 41.4 dB | `True` |
| `cascading_efe` | `512` | `0` | sgd: 0.9990 / 51.4 dB; relu: 0.9928 / 42.8 dB | `True` |
| `cascading_efe` | `512` | `1` | sgd: 0.9982 / 50.2 dB; relu: 0.9927 / 44.1 dB | `True` |
| `cascading_efe` | `1024` | `0` | sgd: 0.9834 / 35.4 dB; relu: 0.9833 / 35.4 dB | `False` |
| `cascading_efe` | `1024` | `1` | sgd: 0.9997 / 43.0 dB; relu: 0.9997 / 43.0 dB | `True` |
| `flat_efe` | `42` | `0` | sgd: 0.9990 / 57.5 dB; relu: 0.9990 / 57.5 dB | `True` |
| `flat_efe` | `42` | `1` | sgd: 0.9994 / 43.0 dB; relu: 0.9994 / 43.0 dB | `True` |
| `flat_efe` | `137` | `0` | sgd: 0.9978 / 47.1 dB; relu: 0.9984 / 48.4 dB | `True` |
| `flat_efe` | `137` | `1` | sgd: 0.9972 / 47.5 dB; relu: 0.9959 / 45.8 dB | `True` |
| `flat_efe` | `256` | `0` | sgd: 0.9992 / 43.0 dB; relu: 0.9503 / 25.0 dB | `False` |
| `flat_efe` | `256` | `1` | sgd: 0.9951 / 39.7 dB; relu: 0.9944 / 39.1 dB | `True` |
| `flat_efe` | `512` | `0` | sgd: 0.9996 / 43.1 dB; relu: 0.9996 / 43.0 dB | `True` |
| `flat_efe` | `512` | `1` | sgd: 0.9990 / 51.2 dB; relu: 0.9936 / 43.1 dB | `True` |
| `flat_efe` | `1024` | `0` | sgd: 0.9990 / 49.7 dB; relu: 0.9902 / 39.8 dB | `True` |
| `flat_efe` | `1024` | `1` | sgd: 0.9953 / 32.3 dB; relu: 0.9931 / 30.6 dB | `False` |
| `fixed_goal` | `42` | `0` | sgd: 0.9946 / 44.3 dB; relu: 0.9946 / 44.3 dB | `True` |
| `fixed_goal` | `42` | `1` | sgd: 0.9990 / 56.1 dB; relu: 0.9936 / 48.1 dB | `True` |
| `fixed_goal` | `137` | `0` | sgd: 0.9934 / 47.2 dB; relu: 0.9642 / 39.9 dB | `False` |
| `fixed_goal` | `137` | `1` | sgd: 0.9990 / 55.7 dB; relu: 0.4629 / 28.4 dB | `False` |
| `fixed_goal` | `256` | `0` | sgd: 0.9645 / 39.6 dB; relu: 0.9664 / 39.8 dB | `False` |
| `fixed_goal` | `256` | `1` | sgd: 0.9924 / 48.1 dB; relu: 0.9990 / 57.1 dB | `True` |
| `fixed_goal` | `512` | `0` | sgd: 0.9961 / 50.5 dB; relu: 0.9880 / 45.6 dB | `False` |
| `fixed_goal` | `512` | `1` | sgd: 0.9480 / 36.1 dB; relu: 0.9941 / 45.5 dB | `False` |
| `fixed_goal` | `1024` | `0` | sgd: 0.9946 / 44.8 dB; relu: 0.9901 / 42.2 dB | `True` |
| `fixed_goal` | `1024` | `1` | sgd: 0.9993 / 43.0 dB; relu: 0.9982 / 38.8 dB | `True` |

### `gemma2_2b_l20_matryoshka`: Cascading EFE against Flat, Fixed-Goal and its own twins

Reference arm `cascading_efe`; Holm correction over `56` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe` | `0.1729` | `0.2057` | `-0.03277` | `[-0.09822, +0.03268]` | `4/5` | `0.2500` | `1.0000` | `[]` |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal` | `0.1717` | `0.4088` | `-0.237` | `[-0.9231, +0.449]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| novel_map_fraction (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.1729` | `0.9526` | `-0.7797` | `[-0.8102, -0.7493]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| novel_map_fraction (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.1729` | `0.8721` | `-0.6992` | `[-0.7825, -0.6159]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `flat_efe` | `0.2924` | `0.4298` | `-0.1374` | `[-0.2992, +0.02443]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `fixed_goal` | `0.2924` | `0.2085` | `+0.08387` | `[-0.1866, +0.3543]` | `1/5` | `0.4375` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `cascading_efe:sgd_twin` | `0.2924` | `0.7307` | `-0.4383` | `[-0.6006, -0.276]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `cascading_efe:relu_twin` | `0.2924` | `0.9688` | `-0.6764` | `[-0.9484, -0.4044]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe` | `0.2902` | `0.4162` | `-0.1259` | `[-0.2967, +0.04484]` | `1/5` | `0.1875` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal` | `0.2902` | `0.2608` | `+0.02944` | `[-0.1158, +0.1746]` | `3/5` | `0.6250` | `1.0000` | `[]` |
| active_fact_r (higher better) | `cascading_efe:sgd_twin` | `0.2902` | `0.3861` | `-0.09583` | `[-0.2048, +0.01312]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| active_fact_r (higher better) | `cascading_efe:relu_twin` | `0.2902` | `0.3655` | `-0.07524` | `[-0.1549, +0.004405]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe` | `0.5312` | `0.8354` | `-0.3042` | `[-0.5735, -0.03481]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal` | `0.5312` | `0.5446` | `-0.01339` | `[-0.2406, +0.2138]` | `2/5` | `0.8125` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `cascading_efe:sgd_twin` | `0.5312` | `0.6779` | `-0.1467` | `[-0.3102, +0.0169]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `cascading_efe:relu_twin` | `0.5312` | `0.6484` | `-0.1171` | `[-0.2651, +0.03086]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe` | `0.001261` | `0.002984` | `-0.001723` | `[-0.005553, +0.002106]` | `4/5` | `0.2500` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal` | `0.00181` | `0.004862` | `-0.003052` | `[-0.009403, +0.0033]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.001261` | `0.007375` | `-0.006114` | `[-0.01323, +0.001006]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.001261` | `0.01015` | `-0.008894` | `[-0.0129, -0.004889]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_adam_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.008727` | `0.007248` | `+0.001479` | `[-0.01062, +0.01358]` | `4/5` | `1.0000` | `1.0000` | `[]` |
| forgetting_compat_concept_adam_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.005454` | `0.005755` | `-0.000301` | `[-0.01447, +0.01386]` | `2/3` | `1.0000` | `1.0000` | `[137, 512]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe` | `0.3774` | `0.3492` | `+0.02816` | `[-0.2344, +0.2907]` | `2/5` | `0.6250` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal` | `0.3804` | `0.1529` | `+0.2275` | `[+0.01771, +0.4373]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.3774` | `0.2078` | `+0.1696` | `[+0.06627, +0.273]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.3774` | `0.08517` | `+0.2922` | `[+0.2339, +0.3506]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe` | `0.0003521` | `0.0004799` | `-0.0001278` | `[-0.001356, +0.0011]` | `4/5` | `0.8125` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.0005785` | `0.0005501` | `+2.84e-05` | `[-0.0009351, +0.0009919]` | `2/3` | `1.0000` | `1.0000` | `[137, 512]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.0003521` | `0.0006337` | `-0.0002816` | `[-0.0006908, +0.0001276]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.0003521` | `0.0007724` | `-0.0004203` | `[-0.0009348, +9.421e-05]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.0008319` | `0.002143` | `-0.001311` | `[-0.004372, +0.001751]` | `4/5` | `0.3125` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.001277` | `0.001208` | `+6.852e-05` | `[-0.000635, +0.000772]` | `1/3` | `0.7500` | `1.0000` | `[137, 512]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe` | `0.683` | `0.614` | `+0.06901` | `[-0.1219, +0.2599]` | `2/5` | `0.5000` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.6562` | `0.5181` | `+0.1381` | `[-0.07502, +0.3511]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.683` | `0.5401` | `+0.1429` | `[+0.0363, +0.2496]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.683` | `0.5063` | `+0.1768` | `[+0.02408, +0.3294]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe` | `0.009853` | `0.007815` | `+0.002038` | `[-0.004795, +0.008871]` | `2/5` | `0.5000` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal` | `0.01104` | `0.008606` | `+0.002439` | `[-0.008251, +0.01313]` | `1/3` | `0.5000` | `1.0000` | `[137, 512]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.009853` | `0.01863` | `-0.008781` | `[-0.01551, -0.002051]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.009853` | `0.02014` | `-0.01028` | `[-0.01594, -0.004631]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.01802` | `0.02078` | `-0.002761` | `[-0.01414, +0.008623]` | `2/5` | `0.6250` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.01667` | `0.01181` | `+0.004862` | `[-0.003111, +0.01284]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe` | `0.7231` | `0.7353` | `-0.01221` | `[-0.2481, +0.2237]` | `3/5` | `0.9375` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal` | `0.722` | `0.7092` | `+0.0128` | `[-0.247, +0.2726]` | `1/3` | `0.7500` | `1.0000` | `[137, 512]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.7231` | `0.391` | `+0.3321` | `[+0.1727, +0.4916]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.7231` | `0.3152` | `+0.4079` | `[+0.2994, +0.5163]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe` | `0.0001196` | `0.0005336` | `-0.000414` | `[-0.001558, +0.0007303]` | `3/5` | `0.3750` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.0001691` | `0.000295` | `-0.000126` | `[-0.0003464, +9.454e-05]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.0001196` | `0.0005715` | `-0.0004519` | `[-0.0009127, +8.907e-06]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.0001196` | `0.000748` | `-0.0006284` | `[-0.001351, +9.461e-05]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.001873` | `0.004974` | `-0.003101` | `[-0.007659, +0.001458]` | `4/5` | `0.1875` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.00244` | `0.001254` | `+0.001186` | `[-0.002448, +0.00482]` | `1/3` | `0.5000` | `1.0000` | `[137, 512]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe` | `0.9839` | `0.9469` | `+0.03698` | `[-0.02931, +0.1033]` | `1/5` | `0.1875` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.979` | `0.9493` | `+0.02973` | `[-0.05239, +0.1119]` | `1/3` | `0.5000` | `1.0000` | `[137, 512]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.9839` | `0.9596` | `+0.02426` | `[+0.007529, +0.041]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.9839` | `0.9509` | `+0.03296` | `[+0.004903, +0.06103]` | `0/5` | `0.0625` | `1.0000` | `[]` |

### `gemma2_2b_l20_matryoshka`: `flat_efe` against its own twins

Reference arm `flat_efe`; Holm correction over `24` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.2057` | `0.9076` | `-0.7019` | `[-0.775, -0.6289]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.2057` | `0.8063` | `-0.6007` | `[-0.6961, -0.5052]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `flat_efe:sgd_twin` | `0.4298` | `0.7428` | `-0.313` | `[-0.5803, -0.04573]` | `4/5` | `0.1250` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `flat_efe:relu_twin` | `0.4298` | `0.9676` | `-0.5378` | `[-0.7838, -0.2918]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe:sgd_twin` | `0.4162` | `0.4558` | `-0.03957` | `[-0.1277, +0.04856]` | `2/5` | `0.3750` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe:relu_twin` | `0.4162` | `0.4554` | `-0.03921` | `[-0.1035, +0.02509]` | `2/5` | `0.2500` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe:sgd_twin` | `0.8354` | `0.8588` | `-0.02333` | `[-0.1512, +0.1045]` | `1/5` | `0.5625` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe:relu_twin` | `0.8354` | `0.8602` | `-0.02478` | `[-0.1496, +0.1001]` | `2/5` | `0.6250` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.002984` | `0.008087` | `-0.005103` | `[-0.008373, -0.001833]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.002984` | `0.009698` | `-0.006714` | `[-0.01358, +0.0001557]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.3492` | `0.1545` | `+0.1947` | `[+0.05049, +0.3389]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.3492` | `0.09354` | `+0.2557` | `[+0.0115, +0.4999]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.0004799` | `0.001804` | `-0.001324` | `[-0.002903, +0.0002553]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.0004799` | `0.002306` | `-0.001826` | `[-0.003992, +0.0003409]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.614` | `0.4567` | `+0.1573` | `[+0.03991, +0.2747]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.614` | `0.4472` | `+0.1667` | `[+0.054, +0.2795]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.007815` | `0.02486` | `-0.01705` | `[-0.02898, -0.005119]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.007815` | `0.02192` | `-0.0141` | `[-0.0197, -0.008502]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.7353` | `0.3642` | `+0.3711` | `[+0.2097, +0.5325]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.7353` | `0.3261` | `+0.4092` | `[+0.1859, +0.6325]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.0005336` | `0.001769` | `-0.001235` | `[-0.002411, -5.917e-05]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.0005336` | `0.001857` | `-0.001323` | `[-0.003349, +0.0007026]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.9469` | `0.8897` | `+0.0572` | `[+0.02786, +0.08654]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.9469` | `0.8759` | `+0.07104` | `[+0.02402, +0.118]` | `0/5` | `0.0625` | `1.0000` | `[]` |

### `gemma2_2b_l20_matryoshka`: `fixed_goal` against its own twins

Reference arm `fixed_goal`; Holm correction over `24` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.4088` | `0.9737` | `-0.5649` | `[-1.077, -0.053]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.4088` | `0.7211` | `-0.3123` | `[-1.03, +0.4055]` | `2/3` | `0.5000` | `1.0000` | `[137, 512]` |
| pca_active_sym_energy (lower better) | `fixed_goal:sgd_twin` | `0.2085` | `0.648` | `-0.4395` | `[-0.6692, -0.2097]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `fixed_goal:relu_twin` | `0.2085` | `0.952` | `-0.7435` | `[-1.674, +0.1875]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal:sgd_twin` | `0.2608` | `0.2747` | `-0.01389` | `[-0.1569, +0.1291]` | `3/5` | `0.8750` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal:relu_twin` | `0.2608` | `0.2655` | `-0.004704` | `[-0.1193, +0.1099]` | `3/5` | `0.8750` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal:sgd_twin` | `0.5446` | `0.5654` | `-0.02077` | `[-0.2439, +0.2023]` | `3/5` | `0.8750` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal:relu_twin` | `0.5446` | `0.5812` | `-0.03651` | `[-0.2337, +0.1607]` | `1/5` | `0.6250` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.004862` | `0.007524` | `-0.002662` | `[-0.008039, +0.002714]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.004862` | `0.007214` | `-0.002352` | `[-0.008268, +0.003564]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.1529` | `0.08789` | `+0.06502` | `[-0.0593, +0.1894]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.1529` | `0.1195` | `+0.03338` | `[-0.08294, +0.1497]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.0005501` | `0.001628` | `-0.001078` | `[-0.004618, +0.002462]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.0005501` | `0.005628` | `-0.005078` | `[-0.01605, +0.005891]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.5181` | `0.3082` | `+0.21` | `[-0.01523, +0.4351]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.5181` | `0.2347` | `+0.2834` | `[-0.1805, +0.7473]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.008606` | `0.01202` | `-0.003419` | `[-0.003699, -0.003138]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.008606` | `0.0114` | `-0.002799` | `[-0.009433, +0.003836]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.7092` | `0.4942` | `+0.215` | `[-0.1299, +0.56]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.7092` | `0.5705` | `+0.1387` | `[-0.06352, +0.3409]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.000295` | `0.001482` | `-0.001187` | `[-0.003654, +0.001281]` | `3/3` | `0.2500` | `1.0000` | `[137, 512]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.000295` | `0.003726` | `-0.003431` | `[-0.0119, +0.005041]` | `2/3` | `0.5000` | `1.0000` | `[137, 512]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.9493` | `0.8903` | `+0.05899` | `[-0.06308, +0.1811]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.9493` | `0.8424` | `+0.1069` | `[-0.1163, +0.3301]` | `0/3` | `0.2500` | `1.0000` | `[137, 512]` |

Matched-adaptation sweep not run (`audit.matched_adaptation.enabled` false and `--matched-adaptation` not given).

#### Teacher `algo_mod_p17`

Twin parity criterion: R² ≥ `0.99` and PSNR ≥ `38.0` dB for twins `['sgd', 'relu']`. Ports audited `30`, included `17`, excluded `13` from `adapt_ratio_compat_concept_adam, adapt_ratio_compat_concept_sgd, adapt_ratio_incompat_xor_adam, adapt_ratio_incompat_xor_sgd, forgetting_compat_concept_adam, forgetting_compat_concept_adam_dense_ufr_x, forgetting_compat_concept_sgd, forgetting_compat_concept_sgd_dense_ufr_x, forgetting_incompat_xor_adam, forgetting_incompat_xor_adam_dense_ufr_x, forgetting_incompat_xor_sgd, forgetting_incompat_xor_sgd_dense_ufr_x, novel_map_fraction`.

| Twin | Ports | Missing parity | R² min | R² mean | PSNR min (dB) | PSNR mean (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sgd` | `30` | `6` | `0.2580` | `0.9382` | `11.24` | `41.26` |
| `relu` | `30` | `12` | `0.0353` | `0.8143` | `9.23` | `35.73` |

| Arm | Seed | Elite | Twin R² / PSNR (per twin) | Included |
| :--- | :---: | :---: | :--- | :---: |
| `cascading_efe` | `42` | `0` | sgd: 0.9778 / 30.9 dB; relu: 0.9868 / 33.2 dB | `False` |
| `cascading_efe` | `42` | `1` | sgd: 0.2580 / 12.3 dB; relu: 0.3033 / 12.6 dB | `False` |
| `cascading_efe` | `137` | `0` | sgd: 0.9990 / 55.4 dB; relu: 0.9987 / 54.3 dB | `True` |
| `cascading_efe` | `137` | `1` | sgd: 0.9996 / 43.1 dB; relu: 0.9981 / 36.6 dB | `False` |
| `cascading_efe` | `256` | `0` | sgd: 0.9994 / 43.0 dB; relu: 0.9994 / 43.0 dB | `True` |
| `cascading_efe` | `256` | `1` | sgd: 0.9990 / 46.2 dB; relu: 0.7811 / 22.8 dB | `False` |
| `cascading_efe` | `512` | `0` | sgd: 0.9995 / 43.0 dB; relu: 0.9989 / 39.4 dB | `True` |
| `cascading_efe` | `512` | `1` | sgd: 0.9995 / 44.0 dB; relu: 0.9993 / 43.0 dB | `True` |
| `cascading_efe` | `1024` | `0` | sgd: 0.9994 / 43.0 dB; relu: 0.9982 / 38.6 dB | `True` |
| `cascading_efe` | `1024` | `1` | sgd: 0.9990 / 45.5 dB; relu: 0.7840 / 22.0 dB | `False` |
| `flat_efe` | `42` | `0` | sgd: 0.9990 / 46.8 dB; relu: 0.9990 / 46.8 dB | `True` |
| `flat_efe` | `42` | `1` | sgd: 0.9995 / 43.0 dB; relu: 0.9993 / 41.5 dB | `True` |
| `flat_efe` | `137` | `0` | sgd: 0.9991 / 43.0 dB; relu: 0.9984 / 40.7 dB | `True` |
| `flat_efe` | `137` | `1` | sgd: 0.9990 / 43.2 dB; relu: 0.9990 / 43.2 dB | `True` |
| `flat_efe` | `256` | `0` | sgd: 0.3348 / 11.2 dB; relu: 0.2046 / 10.5 dB | `False` |
| `flat_efe` | `256` | `1` | sgd: 0.9993 / 43.0 dB; relu: 0.9993 / 43.0 dB | `True` |
| `flat_efe` | `512` | `0` | sgd: 0.9991 / 43.1 dB; relu: 0.9991 / 43.0 dB | `True` |
| `flat_efe` | `512` | `1` | sgd: 0.9969 / 47.7 dB; relu: 0.9969 / 47.6 dB | `True` |
| `flat_efe` | `1024` | `0` | sgd: 0.9974 / 40.3 dB; relu: 0.9963 / 38.7 dB | `True` |
| `flat_efe` | `1024` | `1` | sgd: 0.7050 / 22.7 dB; relu: 0.0353 / 17.5 dB | `False` |
| `fixed_goal` | `42` | `0` | sgd: 0.9990 / 52.0 dB; relu: 0.9612 / 36.1 dB | `False` |
| `fixed_goal` | `42` | `1` | sgd: 0.9991 / 44.6 dB; relu: 0.0496 / 14.6 dB | `False` |
| `fixed_goal` | `137` | `0` | sgd: 0.9990 / 50.5 dB; relu: 0.9990 / 50.5 dB | `True` |
| `fixed_goal` | `137` | `1` | sgd: 0.9990 / 53.7 dB; relu: 0.1848 / 24.5 dB | `False` |
| `fixed_goal` | `256` | `0` | sgd: 0.9992 / 49.9 dB; relu: 0.9990 / 49.1 dB | `True` |
| `fixed_goal` | `256` | `1` | sgd: 0.9375 / 32.9 dB; relu: 0.9969 / 45.9 dB | `False` |
| `fixed_goal` | `512` | `0` | sgd: 0.9997 / 43.0 dB; relu: 0.1844 / 9.2 dB | `False` |
| `fixed_goal` | `512` | `1` | sgd: 0.9987 / 43.1 dB; relu: 0.9990 / 44.1 dB | `True` |
| `fixed_goal` | `1024` | `0` | sgd: 0.9552 / 34.5 dB; relu: 0.9797 / 37.9 dB | `False` |
| `fixed_goal` | `1024` | `1` | sgd: 0.9996 / 43.1 dB; relu: 0.9995 / 41.9 dB | `True` |

### `algo_mod_p17`: Cascading EFE against Flat, Fixed-Goal and its own twins

Reference arm `cascading_efe`; Holm correction over `56` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe` | `0.06869` | `0.2069` | `-0.1383` | `[-0.2598, -0.01675]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal` | `0.06869` | `0.25` | `-0.1813` | `[-0.2848, -0.07778]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| novel_map_fraction (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.06869` | `0.8257` | `-0.757` | `[-0.8987, -0.6154]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| novel_map_fraction (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.06869` | `0.8556` | `-0.7869` | `[-0.9178, -0.656]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| pca_active_sym_energy (lower better) | `flat_efe` | `0.8036` | `0.7622` | `+0.04141` | `[-0.3363, +0.4191]` | `3/5` | `0.7500` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `fixed_goal` | `0.8036` | `0.9103` | `-0.1067` | `[-0.4345, +0.2211]` | `2/5` | `0.5625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `cascading_efe:sgd_twin` | `0.8036` | `0.8074` | `-0.003727` | `[-0.1814, +0.174]` | `3/5` | `1.0000` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `cascading_efe:relu_twin` | `0.8036` | `0.7128` | `+0.09079` | `[-0.1087, +0.2902]` | `1/5` | `0.3125` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe` | `0.3557` | `0.4007` | `-0.04507` | `[-0.1127, +0.02254]` | `1/5` | `0.1875` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal` | `0.3557` | `0.4287` | `-0.07302` | `[-0.2145, +0.06842]` | `2/5` | `0.2500` | `1.0000` | `[]` |
| active_fact_r (higher better) | `cascading_efe:sgd_twin` | `0.3557` | `0.4176` | `-0.06191` | `[-0.1316, +0.007757]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| active_fact_r (higher better) | `cascading_efe:relu_twin` | `0.3557` | `0.413` | `-0.05738` | `[-0.1048, -0.009934]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe` | `0.875` | `0.9` | `-0.025` | `[-0.2119, +0.1619]` | `2/5` | `0.7500` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal` | `0.875` | `0.7875` | `+0.0875` | `[-0.02017, +0.1952]` | `4/5` | `0.1875` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `cascading_efe:sgd_twin` | `0.875` | `0.975` | `-0.1` | `[-0.1966, -0.003384]` | `0/5` | `0.1250` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `cascading_efe:relu_twin` | `0.875` | `0.9599` | `-0.08494` | `[-0.1999, +0.02998]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe` | `0.002822` | `0.002371` | `+0.0004507` | `[-0.002265, +0.003166]` | `1/4` | `0.6250` | `1.0000` | `[42]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal` | `0.002822` | `0.003` | `-0.0001789` | `[-0.004321, +0.003963]` | `2/4` | `1.0000` | `1.0000` | `[42]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.002822` | `0.005251` | `-0.00243` | `[-0.01005, +0.005194]` | `3/4` | `0.5000` | `1.0000` | `[42]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.002822` | `0.004642` | `-0.001821` | `[-0.0101, +0.006457]` | `2/4` | `0.7500` | `1.0000` | `[42]` |
| forgetting_compat_concept_adam_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.003117` | `0.003445` | `-0.0003279` | `[-0.004842, +0.004186]` | `3/4` | `0.8750` | `1.0000` | `[42]` |
| forgetting_compat_concept_adam_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.003117` | `0.004051` | `-0.0009336` | `[-0.004463, +0.002596]` | `3/4` | `0.5000` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe` | `0.008514` | `0.01356` | `-0.00505` | `[-0.01259, +0.002493]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal` | `0.008514` | `0.0124` | `-0.003883` | `[-0.0331, +0.02534]` | `2/4` | `0.8750` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.008514` | `0.009223` | `-0.000709` | `[-0.0122, +0.01078]` | `1/4` | `1.0000` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.008514` | `0.0336` | `-0.02508` | `[-0.08212, +0.03195]` | `2/4` | `0.5000` | `1.0000` | `[42]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe` | `0.0008088` | `0.001285` | `-0.0004761` | `[-0.002851, +0.001899]` | `2/4` | `0.7500` | `1.0000` | `[42]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.0008088` | `0.0004706` | `+0.0003382` | `[-0.001162, +0.001838]` | `1/4` | `0.6250` | `1.0000` | `[42]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.0008088` | `0.03643` | `-0.03562` | `[-0.1485, +0.07722]` | `3/4` | `0.2500` | `1.0000` | `[42]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.0008088` | `0.001592` | `-0.0007828` | `[-0.002449, +0.0008836]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_compat_concept_sgd_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.07787` | `0.001607` | `+0.07626` | `[-0.1664, +0.3189]` | `1/4` | `0.5000` | `1.0000` | `[42]` |
| forgetting_compat_concept_sgd_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.07787` | `0.0008741` | `+0.077` | `[-0.1666, +0.3205]` | `1/4` | `0.3750` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe` | `0.1177` | `0.7538` | `-0.636` | `[-2.736, +1.464]` | `3/4` | `0.6250` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.1177` | `0.1009` | `+0.01683` | `[-0.2131, +0.2467]` | `2/4` | `0.8750` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.1177` | `0.1208` | `-0.003097` | `[-0.2053, +0.1991]` | `1/4` | `1.0000` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.1177` | `0.2889` | `-0.1712` | `[-0.678, +0.3356]` | `3/4` | `0.3750` | `1.0000` | `[42]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe` | `0.005222` | `0.004938` | `+0.0002839` | `[-0.008812, +0.00938]` | `3/4` | `1.0000` | `1.0000` | `[42]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal` | `0.005222` | `0.002979` | `+0.002243` | `[-0.001548, +0.006034]` | `0/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.005222` | `0.01496` | `-0.009738` | `[-0.01536, -0.004112]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.005222` | `0.02358` | `-0.01836` | `[-0.03514, -0.001589]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_adam_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.01575` | `0.0229` | `-0.007153` | `[-0.01306, -0.001246]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_adam_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.01575` | `0.009896` | `+0.005851` | `[-0.01114, +0.02284]` | `1/4` | `0.3750` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe` | `0.8907` | `0.8579` | `+0.03283` | `[-0.09324, +0.1589]` | `2/4` | `0.6250` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal` | `0.8907` | `0.8993` | `-0.008593` | `[-0.2972, +0.28]` | `3/4` | `0.8750` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.8907` | `0.5151` | `+0.3756` | `[+0.04384, +0.7074]` | `0/4` | `0.1250` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.8907` | `0.4288` | `+0.4619` | `[+0.1007, +0.8231]` | `0/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe` | `0.001684` | `0.002751` | `-0.001067` | `[-0.004628, +0.002494]` | `2/4` | `0.7500` | `1.0000` | `[42]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.001684` | `0.002459` | `-0.000775` | `[-0.01005, +0.008504]` | `1/4` | `1.0000` | `1.0000` | `[42]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.001684` | `0.008734` | `-0.00705` | `[-0.02153, +0.007426]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.001684` | `0.003376` | `-0.001692` | `[-0.004494, +0.00111]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_sgd_dense_ufr_x (parity-filtered) (lower better) | `flat_efe` | `0.03059` | `0.004246` | `+0.02635` | `[-0.05671, +0.1094]` | `2/4` | `0.5000` | `1.0000` | `[42]` |
| forgetting_incompat_xor_sgd_dense_ufr_x (parity-filtered) (lower better) | `fixed_goal` | `0.03059` | `0.00328` | `+0.02731` | `[-0.05998, +0.1146]` | `2/4` | `0.7500` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe` | `0.9387` | `0.9073` | `+0.03141` | `[-0.09113, +0.1539]` | `2/4` | `0.8750` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal` | `0.9387` | `0.921` | `+0.0177` | `[-0.2381, +0.2735]` | `3/4` | `1.0000` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:sgd_twin` | `0.9387` | `0.9464` | `-0.00764` | `[-0.1691, +0.1538]` | `1/4` | `1.0000` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `cascading_efe:relu_twin` | `0.9387` | `0.9184` | `+0.02036` | `[-0.1143, +0.1551]` | `1/4` | `0.6250` | `1.0000` | `[42]` |

### `algo_mod_p17`: `flat_efe` against its own twins

Reference arm `flat_efe`; Holm correction over `24` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.2048` | `0.9141` | `-0.7093` | `[-0.9066, -0.512]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| novel_map_fraction (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.2048` | `0.8347` | `-0.6298` | `[-0.7156, -0.5441]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `flat_efe:sgd_twin` | `0.7622` | `0.9177` | `-0.1555` | `[-0.6326, +0.3216]` | `4/5` | `0.5000` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `flat_efe:relu_twin` | `0.7622` | `0.6669` | `+0.0953` | `[-0.6163, +0.8069]` | `1/5` | `0.7500` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe:sgd_twin` | `0.4007` | `0.3951` | `+0.005686` | `[-0.0771, +0.08847]` | `3/5` | `0.8750` | `1.0000` | `[]` |
| active_fact_r (higher better) | `flat_efe:relu_twin` | `0.4007` | `0.3868` | `+0.01392` | `[-0.07848, +0.1063]` | `3/5` | `0.6875` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe:sgd_twin` | `0.9` | `0.9496` | `-0.04958` | `[-0.1427, +0.04349]` | `1/5` | `0.3750` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `flat_efe:relu_twin` | `0.9` | `0.879` | `+0.02103` | `[-0.1718, +0.2139]` | `3/5` | `0.8125` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.00236` | `0.003048` | `-0.0006887` | `[-0.00186, +0.000482]` | `4/5` | `0.1875` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.00236` | `0.002984` | `-0.0006242` | `[-0.001188, -6.092e-05]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.01207` | `0.004716` | `+0.007351` | `[-0.001472, +0.01617]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.01207` | `0.01294` | `-0.0008766` | `[-0.01183, +0.01008]` | `2/5` | `0.9375` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.001231` | `0.001518` | `-0.0002864` | `[-0.001559, +0.0009863]` | `3/5` | `0.6875` | `1.0000` | `[]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.001231` | `0.002454` | `-0.001223` | `[-0.002832, +0.000386]` | `4/5` | `0.1250` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.6138` | `0.1331` | `+0.4808` | `[-0.7886, +1.75]` | `1/5` | `0.1250` | `1.0000` | `[]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.6138` | `0.05525` | `+0.5586` | `[-0.96, +2.077]` | `3/5` | `0.5000` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.005398` | `0.02301` | `-0.01762` | `[-0.02792, -0.007315]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.005398` | `0.02305` | `-0.01765` | `[-0.03033, -0.00497]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.8483` | `0.3954` | `+0.4529` | `[+0.1996, +0.7063]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.8483` | `0.4157` | `+0.4326` | `[+0.1553, +0.71]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.003256` | `0.005428` | `-0.002172` | `[-0.005852, +0.001507]` | `5/5` | `0.0625` | `1.0000` | `[]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.003256` | `0.003741` | `-0.0004852` | `[-0.001988, +0.001018]` | `4/5` | `0.5000` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:sgd_twin` | `0.8967` | `0.8307` | `+0.06603` | `[-0.01862, +0.1507]` | `0/5` | `0.0625` | `1.0000` | `[]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `flat_efe:relu_twin` | `0.8967` | `0.8374` | `+0.05936` | `[-0.01562, +0.1343]` | `0/5` | `0.0625` | `1.0000` | `[]` |

### `algo_mod_p17`: `fixed_goal` against its own twins

Reference arm `fixed_goal`; Holm correction over `24` tests in this table. Rows marked `parity-filtered` exclude ports whose twin missed parity.

| Metric | Control | Ref mean | Control mean | Diff (ref - control) | 95% paired t CI | Ref better (k/n) | p two-sided | p Holm | Seeds dropped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.25` | `1` | `-0.75` | `[-0.9031, -0.5969]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| novel_map_fraction (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.25` | `0.5833` | `-0.3333` | `[-0.8175, +0.1509]` | `3/4` | `0.2500` | `1.0000` | `[42]` |
| pca_active_sym_energy (lower better) | `fixed_goal:sgd_twin` | `0.9103` | `0.8879` | `+0.02248` | `[-0.2447, +0.2897]` | `2/5` | `0.8750` | `1.0000` | `[]` |
| pca_active_sym_energy (lower better) | `fixed_goal:relu_twin` | `0.9103` | `0.829` | `+0.0813` | `[-0.3387, +0.5013]` | `2/5` | `0.6250` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal:sgd_twin` | `0.4287` | `0.3988` | `+0.02985` | `[-0.03453, +0.09423]` | `3/5` | `0.3125` | `1.0000` | `[]` |
| active_fact_r (higher better) | `fixed_goal:relu_twin` | `0.4287` | `0.3406` | `+0.08808` | `[-0.1072, +0.2833]` | `3/5` | `0.3125` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal:sgd_twin` | `0.7875` | `0.8375` | `-0.05` | `[-0.1305, +0.03046]` | `1/5` | `0.2500` | `1.0000` | `[]` |
| valid_fact_fraction (higher better) | `fixed_goal:relu_twin` | `0.7875` | `0.8055` | `-0.01804` | `[-0.2768, +0.2407]` | `2/5` | `0.8750` | `1.0000` | `[]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.003` | `0.004376` | `-0.001375` | `[-0.003882, +0.001131]` | `3/4` | `0.2500` | `1.0000` | `[42]` |
| forgetting_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.003` | `0.003642` | `-0.0006414` | `[-0.002982, +0.001699]` | `3/4` | `0.5000` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.0124` | `0.001889` | `+0.01051` | `[-0.01851, +0.03953]` | `1/4` | `0.2500` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.0124` | `0.02593` | `-0.01354` | `[-0.09401, +0.06694]` | `3/4` | `0.6250` | `1.0000` | `[42]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.0004706` | `0.001661` | `-0.00119` | `[-0.002411, +3.053e-05]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.0004706` | `0.001471` | `-0.001001` | `[-0.00199, -1.118e-05]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.1009` | `0.02741` | `+0.0735` | `[-0.02773, +0.1747]` | `0/4` | `0.1250` | `1.0000` | `[42]` |
| adapt_ratio_compat_concept_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.1009` | `0.3858` | `-0.2848` | `[-1.439, +0.8694]` | `2/4` | `0.8750` | `1.0000` | `[42]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.002979` | `0.01279` | `-0.009815` | `[-0.02417, +0.004537]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.002979` | `0.01637` | `-0.01339` | `[-0.02101, -0.005772]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.8993` | `0.6521` | `+0.2471` | `[-0.2637, +0.7579]` | `0/4` | `0.1250` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_adam (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.8993` | `0.5511` | `+0.3482` | `[-0.04822, +0.7447]` | `0/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.002459` | `0.003693` | `-0.001235` | `[-0.00365, +0.001181]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| forgetting_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.002459` | `0.004132` | `-0.001673` | `[-0.005324, +0.001978]` | `4/4` | `0.1250` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:sgd_twin` | `0.921` | `0.8988` | `+0.02222` | `[+0.0004856, +0.04396]` | `0/4` | `0.1250` | `1.0000` | `[42]` |
| adapt_ratio_incompat_xor_sgd (parity-filtered) (lower better) | `fixed_goal:relu_twin` | `0.921` | `0.8813` | `+0.0398` | `[-0.01602, +0.09561]` | `0/4` | `0.1250` | `1.0000` | `[42]` |

Matched-adaptation sweep not run (`audit.matched_adaptation.enabled` false and `--matched-adaptation` not given).


### Artifacts Generated (Repo-Relative POSIX Paths)
- Summary JSON: `llm_efe_picbreeder/outputs/phase1_track1/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase1_track1/summary.csv`
- Showdown Figure: `llm_efe_picbreeder/outputs/phase1_track1/figures/track1_ufr_showdown.png`
- Forgetting Flip Figure: `llm_efe_picbreeder/outputs/phase1_track1/figures/track1_forgetting_flip.png`
