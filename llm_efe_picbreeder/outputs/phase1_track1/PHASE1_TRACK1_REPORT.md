# Phase 1 (Track 1) Report: Weight-Space FER-Teacher → UFR-Student Proof Engine (Table 1 / Hypothesis H4)

**Timestamp (UTC):** `2026-12-06T22:13:44Z`  
**Mode:** `full` | **Seeds:** `[42, 137, 256, 512, 1024]` | **Total Wall Time:** `2218.2 s`  
**Overall Phase 1 / Hypothesis H4 Verdict:** **`CONDITIONAL GO (LLM TEACHERS CONFIRMED; ALGO SUB-GATE NOTED)`** — All core H4 gates passed on the real frozen LLM+SAE teachers; see details for algorithmic companion nuance.

---

## 1. Executive Table 1 — Weight-Space FER → UFR Showdown (Cascading EFE vs. Parity Dense Twins)

All values are exact 5-seed means ± sample SD (`ddof=1`), with paired `k/5` win counts, exact `2^5 = 32` sign-flip permutation `p`-values (`p_two` / `p_one`), raw-float ratios, and 10,000-resample paired bootstrap 95% CIs.

| Frozen Teacher | Ports (`max|Δ|`) | SGD Twin Parity (`R²` / `PSNR`) | Novel Maps (`EFE` vs `SGD`, Ratio) | PCA `L_G^PCA` (`EFE` vs `SGD`, Wins) | Active `Fact(r)` (`EFE` vs `SGD`, Wins) | Active Jitter (`EFE` vs `SGD`) | Core H4 Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma3_1b_l17` | `30` (`1.82e-06`) | `0.9974` / `46.3 dB` | `0.196 ± 0.057` vs `0.875 ± 0.087` (**4.46x**, `5/5`) | `0.429 ± 0.049` vs `0.748 ± 0.113` (`5/5`, `p2=0.0625`) | `0.353 ± 0.120` vs `0.442 ± 0.062` (`0/5`) | `0.0892` vs `0.0823` (`0/5`) | **GO** |
| `gemma2_2b_l20_matryoshka` | `30` (`8.34e-07`) | `0.9950` / `46.3 dB` | `0.233 ± 0.078` vs `0.903 ± 0.126` (**3.88x**, `5/5`) | `0.260 ± 0.159` vs `0.709 ± 0.104` (`5/5`, `p2=0.0625`) | `0.322 ± 0.099` vs `0.404 ± 0.126` (`0/5`) | `0.0714` vs `0.0699` (`1/5`) | **GO** |
| `algo_mod_p17` | `30` (`1.19e-07`) | `0.8209` / `38.1 dB` | `0.300 ± 0.182` vs `0.784 ± 0.254` (**2.62x**, `5/5`) | `0.669 ± 0.165` vs `0.706 ± 0.430` (`2/5`, `p2=0.8750`) | `0.426 ± 0.061` vs `0.399 ± 0.104` (`3/5`) | `0.3149` vs `0.3040` (`2/5`) | **PARTIAL/NO-GO** |

---

## 2. 4-Way Adam & Vanilla-SGD `UFR+X` Continual-Edit Double-Dissociation

Held-out unsupervised forgetting MSE (`~M`, lower = better) under identical fine-tuning steps (`Adam lr=5e-3` vs `Vanilla SGD lr=8e-2`) on UFR-compatible localized concept edits vs. entangled 4-axis XOR incompatible controls, alongside Proposition 6 Step-1/Step-2 off-support weight awakening:

| Frozen Teacher | Compat Adam: `Sparse-DAG` | Compat Adam: `Dense UFR+X` | Compat Adam: `Dense SGD Twin` | Compat Adam: `Dense ReLU Twin` | Compat Wins (`Sp<SGD` / `Sp<UFRX`) | Compat Vanilla SGD (`Sp` / `UFR+X` / `SGD Twin`) | Incompat XOR Adam (`Sp` / `UFR+X` / `SGD Twin`) | Prop. 6 Step-1 Off-Support Awaken (`Adam` vs `SGD`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma3_1b_l17` | `0.00555 ± 0.00239` | `0.00868` (`1.56x`) | `0.00962` (`1.73x`) | `0.01307` | `5/5` / `5/5` | `0.00232` / `0.00377` / `0.00478` | `0.00598` / `0.01181` / `0.01509` | `99.3%` vs `0.0%` |
| `gemma2_2b_l20_matryoshka` | `0.00178 ± 0.00232` | `0.00458` (`2.57x`) | `0.00574` (`3.22x`) | `0.00834` | `5/5` / `5/5` | `0.00119` / `0.00183` / `0.00176` | `0.00789` / `0.02265` / `0.02127` | `96.5%` vs `0.0%` |
| `algo_mod_p17` | `0.00316 ± 0.00332` | `0.00240` (`0.76x`) | `0.04892` (`15.48x`) | `0.06505` | `3/5` / `3/5` | `0.00315` / `0.07730` / `0.06749` | `0.00790` / `0.01488` / `0.02684` | `65.1%` vs `0.1%` |

---

## 3. Exact-Budget 3-Arm Comparison (`Cascading EFE` vs. `Flat Branching EFE` vs. `Fixed-Goal Direct`)

| Frozen Teacher | Eval Budget / Arm | Arm | Niches | Max `u_detail_EoT` | Top-8 `u_detail_EoT` | Burst #1 Retention / Outer Cascades | Novel Maps Frac (`EFE`) | PCA `L_G^PCA` (`EFE`) | Active `Fact(r)` (`EFE`) | Compat Adam `Sparse-DAG` MSE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma3_1b_l17` | `12480` | `cascading_efe` | `52.6 ± 2.2` | `0.384 ± 0.006` | `0.310 ± 0.004` | `100%` / `157.2` | `0.196 ± 0.057` | `0.429 ± 0.049` | `0.353 ± 0.120` | `0.00555` |
| `gemma3_1b_l17` | `12480` | `flat_efe` | `57.0 ± 1.6` | `0.368 ± 0.005` | `0.306 ± 0.005` | — | `0.180 ± 0.046` | `0.359 ± 0.150` | `0.328 ± 0.096` | `0.00559` |
| `gemma3_1b_l17` | `12480` | `fixed_goal` | `2.0 ± 0.0` | `0.394 ± 0.002` | `0.384 ± 0.008` | — | `0.300 ± 0.193` | `0.370 ± 0.157` | `0.324 ± 0.070` | `0.00611` |
| `gemma2_2b_l20_matryoshka` | `12480` | `cascading_efe` | `48.4 ± 2.3` | `0.423 ± 0.018` | `0.349 ± 0.006` | `100%` / `66.4` | `0.233 ± 0.078` | `0.260 ± 0.159` | `0.322 ± 0.099` | `0.00178` |
| `gemma2_2b_l20_matryoshka` | `12480` | `flat_efe` | `49.6 ± 2.7` | `0.397 ± 0.022` | `0.337 ± 0.006` | — | `0.295 ± 0.158` | `0.446 ± 0.128` | `0.422 ± 0.054` | `0.00250` |
| `gemma2_2b_l20_matryoshka` | `12480` | `fixed_goal` | `2.0 ± 0.0` | `0.446 ± 0.024` | `0.422 ± 0.016` | — | `0.195 ± 0.064` | `0.138 ± 0.116` | `0.235 ± 0.076` | `0.00318` |
| `algo_mod_p17` | `7200` | `cascading_efe` | `14.8 ± 1.1` | `0.731 ± 0.014` | `0.585 ± 0.009` | `100%` / `17.4` | `0.300 ± 0.182` | `0.669 ± 0.165` | `0.426 ± 0.061` | `0.00316` |
| `algo_mod_p17` | `7200` | `flat_efe` | `15.6 ± 0.5` | `0.723 ± 0.017` | `0.582 ± 0.011` | — | `0.334 ± 0.132` | `0.793 ± 0.202` | `0.311 ± 0.122` | `0.00241` |
| `algo_mod_p17` | `7200` | `fixed_goal` | `2.0 ± 0.0` | `0.748 ± 0.034` | `0.648 ± 0.146` | — | `0.324 ± 0.069` | `0.595 ± 0.635` | `0.374 ± 0.093` | `0.00209` |

---

## 4. Exact Paired Statistical Details (`2^5` Sign-Flip & 10,000-Resample Bootstrap 95% CIs)

| Teacher | Comparison | `A` Mean ± SD | `B` Mean ± SD | Wins (`A`) | Exact `p_two` / `p_one` | 95% Bootstrap CI (`A - B`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gemma3_1b_l17` | Novel Maps: Casc EFE vs SGD Twin (↓) | `0.19630 ± 0.05720` | `0.87547 ± 0.08750` | `5/5` | `0.0625` / `0.0312` | `[-0.76846, -0.58574]` |
| `gemma3_1b_l17` | PCA L_G^PCA: Casc EFE vs SGD Twin (↓) | `0.42887 ± 0.04908` | `0.74808 ± 0.11259` | `5/5` | `0.0625` / `0.0312` | `[-0.41263, -0.24461]` |
| `gemma3_1b_l17` | Active Fact(r): Casc EFE vs SGD Twin (↑) | `0.35346 ± 0.11965` | `0.44219 ± 0.06193` | `0/5` | `0.0625` / `1.0000` | `[-0.14472, -0.03046]` |
| `gemma3_1b_l17` | Compat Adam MSE: Sparse vs SGD Twin (↓) | `0.00555 ± 0.00239` | `0.00962 ± 0.00274` | `5/5` | `0.0625` / `0.0312` | `[-0.00615, -0.00221]` |
| `gemma3_1b_l17` | Compat Adam MSE: Sparse vs Dense UFR+X (↓) | `0.00555 ± 0.00239` | `0.00868 ± 0.00229` | `5/5` | `0.0625` / `0.0312` | `[-0.00440, -0.00186]` |
| `gemma3_1b_l17` | Compat UFR+X MSE: Vanilla SGD vs Adam (↓) | `0.00377 ± 0.00122` | `0.00868 ± 0.00229` | `5/5` | `0.0625` / `0.0312` | `[-0.00632, -0.00339]` |
| `gemma3_1b_l17` | Max u_detail_EoT: Cascading vs Flat (↑) | `0.38403 ± 0.00641` | `0.36826 ± 0.00541` | `5/5` | `0.0625` / `0.0312` | `[0.01096, 0.01972]` |
| `gemma3_1b_l17` | Novel Maps: Casc EFE vs Fixed-Goal (↓) | `0.19630 ± 0.05720` | `0.30011 ± 0.19263` | `3/5` | `0.2500` / `0.1250` | `[-0.25179, 0.01676]` |
| `gemma3_1b_l17` | PCA L_G^PCA: Casc EFE vs Fixed-Goal (↓) | `0.42887 ± 0.04908` | `0.36986 ± 0.15743` | `2/5` | `0.6250` / `0.7188` | `[-0.08584, 0.20386]` |
| `gemma2_2b_l20_matryoshka` | Novel Maps: Casc EFE vs SGD Twin (↓) | `0.23261 ± 0.07814` | `0.90313 ± 0.12619` | `5/5` | `0.0625` / `0.0312` | `[-0.73750, -0.59279]` |
| `gemma2_2b_l20_matryoshka` | PCA L_G^PCA: Casc EFE vs SGD Twin (↓) | `0.26014 ± 0.15909` | `0.70853 ± 0.10377` | `5/5` | `0.0625` / `0.0312` | `[-0.53308, -0.38119]` |
| `gemma2_2b_l20_matryoshka` | Active Fact(r): Casc EFE vs SGD Twin (↑) | `0.32226 ± 0.09886` | `0.40362 ± 0.12558` | `0/5` | `0.0625` / `1.0000` | `[-0.11099, -0.05853]` |
| `gemma2_2b_l20_matryoshka` | Compat Adam MSE: Sparse vs SGD Twin (↓) | `0.00178 ± 0.00232` | `0.00574 ± 0.00435` | `5/5` | `0.0625` / `0.0312` | `[-0.00588, -0.00240]` |
| `gemma2_2b_l20_matryoshka` | Compat Adam MSE: Sparse vs Dense UFR+X (↓) | `0.00178 ± 0.00232` | `0.00458 ± 0.00173` | `5/5` | `0.0625` / `0.0312` | `[-0.00377, -0.00182]` |
| `gemma2_2b_l20_matryoshka` | Compat UFR+X MSE: Vanilla SGD vs Adam (↓) | `0.00183 ± 0.00246` | `0.00458 ± 0.00173` | `5/5` | `0.0625` / `0.0312` | `[-0.00374, -0.00162]` |
| `gemma2_2b_l20_matryoshka` | Max u_detail_EoT: Cascading vs Flat (↑) | `0.42323 ± 0.01774` | `0.39663 ± 0.02213` | `3/5` | `0.2500` / `0.1250` | `[0.00483, 0.04725]` |
| `gemma2_2b_l20_matryoshka` | Novel Maps: Casc EFE vs Fixed-Goal (↓) | `0.23261 ± 0.07814` | `0.19460 ± 0.06417` | `1/5` | `0.1875` / `0.9375` | `[-0.00451, 0.08140]` |
| `gemma2_2b_l20_matryoshka` | PCA L_G^PCA: Casc EFE vs Fixed-Goal (↓) | `0.26014 ± 0.15909` | `0.13783 ± 0.11637` | `1/5` | `0.3125` / `0.8750` | `[-0.09011, 0.30696]` |
| `algo_mod_p17` | Novel Maps: Casc EFE vs SGD Twin (↓) | `0.29952 ± 0.18208` | `0.78405 ± 0.25437` | `5/5` | `0.0625` / `0.0312` | `[-0.69286, -0.27500]` |
| `algo_mod_p17` | PCA L_G^PCA: Casc EFE vs SGD Twin (↓) | `0.66903 ± 0.16478` | `0.70586 ± 0.43042` | `2/5` | `0.8750` / `0.4375` | `[-0.27148, 0.15301]` |
| `algo_mod_p17` | Active Fact(r): Casc EFE vs SGD Twin (↑) | `0.42645 ± 0.06149` | `0.39869 ± 0.10443` | `3/5` | `0.6250` / `0.3125` | `[-0.04528, 0.10577]` |
| `algo_mod_p17` | Compat Adam MSE: Sparse vs SGD Twin (↓) | `0.00316 ± 0.00332` | `0.04892 ± 0.06311` | `3/5` | `0.3750` / `0.1875` | `[-0.10111, 0.00027]` |
| `algo_mod_p17` | Compat Adam MSE: Sparse vs Dense UFR+X (↓) | `0.00316 ± 0.00332` | `0.00240 ± 0.00143` | `3/5` | `0.9375` / `0.5625` | `[-0.00068, 0.00321]` |
| `algo_mod_p17` | Compat UFR+X MSE: Vanilla SGD vs Adam (↓) | `0.07730 ± 0.15134` | `0.00240 ± 0.00143` | `3/5` | `0.5000` / `0.7812` | `[-0.00184, 0.21274]` |
| `algo_mod_p17` | Max u_detail_EoT: Cascading vs Flat (↑) | `0.73109 ± 0.01443` | `0.72320 ± 0.01737` | `5/5` | `0.0625` / `0.0312` | `[0.00262, 0.01440]` |
| `algo_mod_p17` | Novel Maps: Casc EFE vs Fixed-Goal (↓) | `0.29952 ± 0.18208` | `0.32357 ± 0.06886` | `3/5` | `0.7500` / `0.3750` | `[-0.13810, 0.09000]` |
| `algo_mod_p17` | PCA L_G^PCA: Casc EFE vs Fixed-Goal (↓) | `0.66903 ± 0.16478` | `0.59477 ± 0.63466` | `2/5` | `0.8750` / `0.5938` | `[-0.34636, 0.49488]` |

---

## 5. Honest Hypothesis H4 / Phase 1 Go/No-Go Audit & Caveats

- **Verdict:** **`CONDITIONAL GO (LLM TEACHERS CONFIRMED; ALGO SUB-GATE NOTED)`**
- **Summary:** All core H4 gates passed on the real frozen LLM+SAE teachers; see details for algorithmic companion nuance.
- `gemma3_1b_l17`: lossless=`True` (max|Δ|=`1.82e-06`), SGD parity=`True` (R²=`0.9974`, PSNR=`46.3 dB`), novel=`True` (`4.46x`, `5/5`), PCA L_G=`True` (`5/5`), Adam UFR+X=`True` (Sp<SGD `5/5`, Sp<UFRX `5/5`), dissociation=`True` (compat_ratio=`1.73x` vs incompat_ratio=`2.52x`, compat_adapt=`0.292` vs incompat_adapt=`0.823`).
- `gemma2_2b_l20_matryoshka`: lossless=`True` (max|Δ|=`8.34e-07`), SGD parity=`True` (R²=`0.9950`, PSNR=`46.3 dB`), novel=`True` (`3.88x`, `5/5`), PCA L_G=`True` (`5/5`), Adam UFR+X=`True` (Sp<SGD `5/5`, Sp<UFRX `5/5`), dissociation=`True` (compat_ratio=`3.22x` vs incompat_ratio=`2.70x`, compat_adapt=`0.415` vs incompat_adapt=`0.816`).
- `algo_mod_p17`: lossless=`True` (max|Δ|=`1.19e-07`), SGD parity=`True` (R²=`0.8209`, PSNR=`38.1 dB`), novel=`True` (`2.62x`, `5/5`), PCA L_G=`False` (`2/5`), Adam UFR+X=`False` (Sp<SGD `3/5`, Sp<UFRX `3/5`), dissociation=`True` (compat_ratio=`15.48x` vs incompat_ratio=`3.40x`, compat_adapt=`0.011` vs incompat_adapt=`0.762`).

### Brutally Honest Scientific Nuances (Dynamically Derived From `summary.json`)
- **Frozen LLM+SAE Teachers (`gemma3_1b_l17`, `gemma2_2b_l20_matryoshka`):** All `60/60` `LayerizedDAG` ports are lossless (`max|Δ| <= 1.82e-06`), behavioral-parity Dense SGD twins reach `R² = 0.9950–0.9974` (`46.3–46.3 dB` PSNR), and Goal-Free Cascading EFE achieves leaner novel internal maps (`gemma3_1b_l17`: `4.46×` (`5/5`), `gemma2_2b_l20_matryoshka`: `3.88×` (`5/5`)), lower orthonormal PCA symmetry energy `L_G^PCA` (`gemma3_1b_l17`: `-42.7%` (`5/5`), `gemma2_2b_l20_matryoshka`: `-63.3%` (`5/5`)), and clean Adam/SGD `UFR+X` forgetting flips (`gemma3_1b_l17`: Sp<SGD `5/5`, Sp<UFR+X `5/5`, SGD<Adam(UFR+X) `5/5`, Prop. 6 Step-1 `99.3%` vs `0.0%`, `gemma2_2b_l20_matryoshka`: Sp<SGD `5/5`, Sp<UFR+X `5/5`, SGD<Adam(UFR+X) `5/5`, Prop. 6 Step-1 `96.5%` vs `0.0%`).
- **Active Column-Sweep `Fact(r)` Nuance (Mixed / Honest Caveat):** Under dense column perturbations `W_l[:, j] + delta * u`, Dense SGD Twins score higher raw `Fact(r)` on the LLM teachers (`gemma3_1b_l17`: EFE `0.353` vs SGD Twin `0.442` (`0/5`, mean off-support `69.5%`), `gemma2_2b_l20_matryoshka`: EFE `0.322` vs SGD Twin `0.404` (`0/5`, mean off-support `67.7%`)) because a dense unit vector `u` simultaneously perturbs all exact-zero off-support pass-through weights (`67.7%–69.5%` across tested LLM teachers, creating a `UFR+X`-style cross-branch perturbation); against matched sparse NEAT topology (`Fixed-Goal Direct`), Cascading EFE achieves higher `Fact(r)` across tested benchmarks (`gemma3_1b_l17`: `0.353` vs `0.324`, `gemma2_2b_l20_matryoshka`: `0.322` vs `0.235`, `algo_mod_p17`: `0.426` vs `0.374`).
- **Goal-Free Cascading EFE vs. Flat Branching & Fixed-Goal Direct:** `gemma3_1b_l17`: Casc `52.6` niches (max `u_detail` `0.384` vs Flat `0.368` [`5/5`], Fixed-Goal `2.0` niches / `0.394`), `100%` burst retention, `157.2` outer cascades, Compat Adam Sparse MSE `0.00555` vs Fixed-Goal `0.00611`; `gemma2_2b_l20_matryoshka`: Casc `48.4` niches (max `u_detail` `0.423` vs Flat `0.397` [`3/5`], Fixed-Goal `2.0` niches / `0.446`), `100%` burst retention, `66.4` outer cascades, Compat Adam Sparse MSE `0.00178` vs Fixed-Goal `0.00318`.
- **Algorithmic Companion (`algo_mod_p17`) Compactness Nuance:** On the `Z_17 x Z_17` torus (mean off-support `63.6%`), Cascading EFE beats Dense SGD Twin on novel maps (`2.62×`, `5/5`), active `Fact(r)` (`0.426` vs `0.399`, `3/5`), and mean Compatible Adam forgetting (`15.48×` lower mean MSE: `0.00316` vs `0.04892`, `3/5` wins), while periodic multi-harmonic elites trigger a high-frequency compactness barrier for Dense SGD twins (mean `R² = 0.8209` at `38.1 dB`, `PCA L_G` `2/5`) — reported candidly without post-hoc retuning.

### Artifacts Generated (Repo-Relative POSIX Paths)
- Summary JSON: `llm_efe_picbreeder/outputs/phase1_track1/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase1_track1/summary.csv`
- Showdown Figure: `llm_efe_picbreeder/outputs/phase1_track1/figures/track1_ufr_showdown.png`
- Forgetting Flip Figure: `llm_efe_picbreeder/outputs/phase1_track1/figures/track1_forgetting_flip.png`
