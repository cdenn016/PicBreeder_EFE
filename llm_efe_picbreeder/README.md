# LLM Latent-Space EFE-Picbreeder (`llm_efe_picbreeder`)

**Generalized Active Inference / Expected Free Energy in Frozen LLM + Sparse Autoencoder Concept Space (`FER-Teacher → UFR-Student` Distillation)** — the language-and-concept-space companion to visual [`EFE-Picbreeder`](../README.md) (active branch `feat/llm-latent-picbreeder`).

Evolves modular, interpretable **Unified Factored Representations (UFR)** — both weight-space neural routing DAGs and coherent natural-language / executable AST concept artifacts — inside the whitened residual stream and calibrated **Sparse Autoencoder (SAE)** concept geometry of frozen pretrained language models (`Gemma-3-1B`, `Gemma-2-2B`, `GPT-2 Small`), driven by an exact online **Frozen-Whitened Greedy Submodular BatchBALD** observer with **zero `triton` / `sae_lens` / `transformer_lens` dependencies** and a `<12 GB` RAM Zen 5 CPU BF16 fast path.

> **Paper 3 Extension (`feat/ufr-adapter-grafting`):** See [`GRAFTING_README.md`](GRAFTING_README.md) for the complete 7-module architecture, reproduction commands, and 5-seed empirical results for **Evolutionary UFR Adapter Grafting into Frozen LLMs** (`Gemma-3-1B L17` and `Gemma-2-2B L20`).

> **Paper 4 Extension (`feat/p4-plasticity-frontier`):** See [`PLASTICITY_README.md`](PLASTICITY_README.md) for the `plasticity/` architecture, reproduction commands, and 5-seed results on `Gemma-3-1B` and `Gemma-2-2B` (dynamic SAE grafts versus GRACE, WISE, O-LoRA, LoReFT, and LoRA), including the pre-registered `P4-H1..H5` verdicts, most of which are refuted or partial.

---

## 1. Overview & Motivation

Modern LLMs trained by gradient descent are canonical **Fractured Entangled Representations (FER)** (Kumar et al., 2025; Lehman & Stanley, 2026): they encode rich human-meaningful concepts inside an anisotropic residual cone (`mean_random_cos ≈ 0.990` in `Gemma-3-1B L17`), yet entangle unrelated factors across dense weights so localized continual edits induce catastrophic off-target drift. Meanwhile, prior LLM-driven open-ended evolution systems (`VLM-Picbreeder`, `QDAIF`) rely on context-window **LLM-as-Judge** selectors that collapse into sycophantic limit cycles (`64.0%` lag-10 revisit rate) and high-perplexity template exploits.

**Core Paradigm (`FER-Teacher → UFR-Student` Distillation):** Use a **frozen** pretrained LLM + Sparse Autoencoder strictly as an immutable **perceptual geometry & concept bank**, and evolve compact, factored **UFR students** via closed-loop **Expected Free Energy (EFE)** maximizing:
1. **Epistemic Value:** Exact online **Frozen-Whitened Multi-Scale RFF-BLR Greedy Submodular BatchBALD** in whitened residual space $\mathbb{S}^{127}$ (strictly Loewner-monotone $\Sigma_{t+1} \preceq \Sigma_t$, preventing evolutionary limit cycles and online-whitening forgetting spikes);
2. **Pragmatic Value:** A scrubbed, negative-control-calibrated **Broad SAE Concept Prior** hardened by **Discrete Expectation-over-Transformations (EoT)** and a **WikiText-calibrated bandpass naturalness gate** ($R_{\text{nat}}$).

### Key Engineering & Scientific Pillars
- **Zero Heavy SAE Stack Dependencies:** Pure-PyTorch `PureTorchSAE` ([`src/llm_efe_picbreeder/teacher/pure_sae.py`](src/llm_efe_picbreeder/teacher/pure_sae.py)) runs JumpReLU, ReLU, and TopK checkpoints directly from `safetensors`/`npz` via a ~25-line cached contiguous column-slice `torch.addmm` forward core (`0.497 ms` at `M=128`, `0.00e+00` FP32 parity) with explicit `apply_b_dec_to_input` and `center_input_mean` guards — zero `triton`, `sae_lens`, `transformer_lens`, `sparsify`, or `flash_attn`.
- **Zen 5 AVX-512 CPU BF16 Fast Path (`<12 GB` RAM on 12-Core CPU):** Truncated-layer KV-cached `V=2` EoT encoding (`3.50×` speedup, `1.19e-07` unit FP32 parity) plus **Tail-Continuation Top-16** exact bandpass NLL (`9.54e-07` FP32 parity), pinned to 6 threads per worker (`USE_TF=0`).
- **Brutally Honest, Falsification-First Scorecard:** All multi-seed benchmarks run across **`n = 5` strictly matched seeds `[42, 137, 256, 512, 1024]`** reporting **`mean ± sample SD (ddof = 1)`**, exact $2^5 = 32$ sign-flip permutation `p`-values, `10,000`-resample paired bootstrap 95% CIs, and explicit pre-registered Go / No-Go kill criteria — documenting every refutation (anisotropy archive-breadth kill, `100%` Mad-Libs "Deepity" trap, `BPE Digitization Cliff`, and Clune modularity-accuracy Pareto tradeoff) directly alongside confirmed breakthroughs.

---

## 2. Mathematical Formulation & Architecture

### 2.1 Frozen Residual Whitening on $\mathbb{S}^{d_w - 1}$ (Breaking Anisotropy Without Breaking Loewner Monotonicity)
Raw mid-layer transformer residuals collapse into a narrow cone (`Gemma-3-1B L17` held-out `mean_random_cos = 0.9899`, `IsoScore = 0.036`, RBF Gram `eRank = 1.27`). Removing the top $r = 3$ rogue principal directions on a fixed reference corpus (`N_ref = 1,024` WikiText-2 passages), applying shrunk ZCA whitening ($\eta = 0.1$, $d_w = 128$), and projecting onto $\mathbb{S}^{127}$ lifts held-out RBF Gram `eRank` **`100.95×`** (`1.27 → 128.42`) and brings `mean_random_cos → 0.0008` (`IsoScore = 0.719`). Crucially, the whitening projection is **frozen** before evolution begins: refitting whitening online breaks the RFF feature basis and violates Loewner monotonicity ($\Sigma_{t+1} \not\preceq \Sigma_t$), causing a **`55.70×`** live BALD spike on previously visited concepts ([`src/llm_efe_picbreeder/teacher/whitening.py`](src/llm_efe_picbreeder/teacher/whitening.py)).

### 2.2 Frozen-Whitened Greedy Submodular BatchBALD & Discrete EoT
Mapping $z_i \in \mathbb{S}^{127}$ through calibrated multi-scale Random Fourier Features $\psi(z_i) \in \mathbb{R}^{1024}$ ($\mathcal{L} = \{0.415, 0.851, 1.452\}$ matched to reference chordal quantiles), the online `float64` Bayesian linear observer maintains $\Sigma_t = \Lambda_t^{-1}$ with exact closed-form BALD and rank-$M$ Woodbury updates ([`src/llm_efe_picbreeder/observer/rff_blr_batch.py`](src/llm_efe_picbreeder/observer/rff_blr_batch.py)):

$$I_t(x_i; \theta) = \frac{1}{2}\log\!\left(1 + \frac{\psi(z_i)^\top \Sigma_t \psi(z_i)}{\hat{\sigma}^2_{\text{alea}}(x_i)}\right), \qquad \hat{\sigma}^2_{\text{alea}}(x_i) = \sigma_0^2 + \alpha_{\text{jit}} V_{\text{EoT}}(x_i) + \alpha_{\text{nat}} \left|R_{\text{nat}}(x_i)\right|,$$

where $V_{\text{EoT}}(x_i)$ measures across-wrapper representation variance over $V$ discrete semantic-preserving framing templates and $R_{\text{nat}}(x_i) \le 0$ enforces a WikiText-calibrated NLL bandpass $[\nu_{\text{lo}}, \nu_{\text{hi}}]$, $n$-gram repetition floor $r_0$, and SAE dark-matter cap $\tau_{\text{dm}}$. Greedy submodular **BatchBALD** selects $M$ parents sequentially with tentative rank-1 covariance downdates (`1.371 ms` for `B=48, M=12`), preventing duplicate parent clusters (`12/12` unique clusters vs. `5/12` for naive top-$M$).

### 2.3 Scrubbed Calibrated SAE Concept Prior & Unified `UFR+X` Neural Distillation
Raw uncurated SAE pools fail catastrophically via structural-hub LogSumExp hijacking (`3,216.0` peak) or unconditional z-score rare-feature explosions (`1,441.9σ`). After 7-stage curation + semantic scrubbing ($M = 256 \to M_{\text{clean}} = 127$ non-subword, non-formatting semantic latents) and quantile-calibrated log-odds contrast against negative controls $\mathcal{D}_-$, each candidate receives a discrete-EoT pragmatic detail margin $u_{\text{detail,EoT}}(x_i)$ combining peak concept contrast with within-artifact EoT population SD (`ddof = 0`).

For weight-space UFR verification (**Track 1** and **Track 3**), evolved sparse NEAT routing DAGs are ported **losslessly** (`max|Δ| ≤ 1.82e-06` in Track 1; `≤ 5.07e-07` in Track 3) into dense `LayerizedDAG` networks ([`src/llm_efe_picbreeder/diagnostics/layerize_dag.py`](src/llm_efe_picbreeder/diagnostics/layerize_dag.py)) and benchmarked against behavioral-parity **Dense SGD**, **Dense ReLU**, and **Rank-4 LoRA** twins under both **Adam** and **Vanilla SGD** continual edits to test Proposition 6's `UFR+X` off-support weight-awakening mechanism.

---

## 3. Complete Experimental Scorecard (`n = 5` Matched Seeds `[42, 137, 256, 512, 1024]`, `ddof = 1`)

All numbers below are verified directly from raw `outputs/*/summary.json` files.

| Stage / Track | Frozen Teacher & Substrate | Honest Verdict | Headline Verified Results (`ddof = 1`, `n = 5`) | Report & Raw Summary |
| :--- | :--- | :---: | :--- | :--- |
| **Pre-Flight Sanity Gates** | `GPT-2 L8` (`24k` ReLU) & `Gemma-3-1B L17` (`16k` JumpReLU) | **GO (4/4)** | **`100.95×`** Gemma-3 Gram eRank lift, **`55.70×`** online-whitening BALD jump, **`3.50×`** KV speedup, **`0.497 ms`** sliced `PureTorchSAE` (`0.00e+00` FP32 diff) | [Gemma-3 Report](outputs/phase0_sanity_gemma3_1b/PHASE0_SANITY_REPORT.md) · [GPT-2 Report](outputs/phase0_sanity/PHASE0_SANITY_REPORT.md) · [JSON](outputs/phase0_sanity_gemma3_1b/summary.json) |
| **Track 1: Weight-Space FER→UFR** | `Gemma-3-1B L17`, `Gemma-2-2B L20` Matryoshka, `Z_17 × Z_17` (NEAT Routing DAG) | **CONDITIONAL GO** | **`4.46×` / `3.88×`** leaner novel maps (`5/5`), **`-42.7%` / `-63.3%`** PCA `L_G` (`5/5`), **`5/5`** Adam `UFR+X` forgetting wins, **`99.3%` / `96.5%`** Step-1 awakening vs `0.0%` SGD; `Z_17 × Z_17` harmonic nuance | [Report](outputs/phase1_track1/PHASE1_TRACK1_REPORT.md) · [JSON](outputs/phase1_track1/summary.json) · [CSV](outputs/phase1_track1/summary.csv) |
| **Track 2: Observer Ablation** | `Gemma-3-1B L17` + `ConceptDAG` (`180,000` evals) | **NO-GO / PARTIAL** | **`101.4×`** revisit cut vs LLM-as-Judge (`5/5`), **`5.13×`** vs Online Whitening (`5/5`), `0.00631` revisit (`5/5 < 0.01`); **H1 kill fired** vs Raw Unwhitened on archive niches (`39.0` vs `59.2`) | [Report](outputs/phase2_observer/PHASE2_OBSERVER_REPORT.md) · [JSON](outputs/phase2_observer/summary.json) · [CSV](outputs/phase2_observer/summary.csv) |
| **Track 2: SAE Calibration & EoT** | `Gemma-3-1B L17` + `ConceptDAG` (`252,000` evals) | **NO-GO (Deepity Found)** | Live **`3,216.0`** hub & **`1,441.9σ`** rare-feature traps, **`4.95×`** niches vs Pure Epistemic; **H2 kill fired**: **`100%` (16/16)** Mad-Libs "Deepity" (`NLL = 5.93`) & `1.25×` EoT FP cut | [Report](outputs/phase3_sae_eot/PHASE3_SAE_EOT_REPORT.md) · [JSON](outputs/phase3_sae_eot/summary.json) · [CSV](outputs/phase3_sae_eot/summary.csv) |
| **Track 2A: Deepity Cure & Audits** | `Gemma-3-1B L17` (`M_clean=127`, `nu_hi=4.2`) + `Gemma-3-270M` base mutator | **H2 GO · H3 MIXED · H5 GO** | Deepity **`100% → 12.5%`** (**`87.5%`** coherent, **`NLL = 3.30`**, **`34.0×`** niches vs tight Mad-Libs), **`100%`** ISTA, **`0.00000`** drift (`5/5`), **`AUROC = 0.881`** (`Pythia-160M`) & **`0.894`** (`GPT-2`), `p = 1e-4` | [Report](outputs/phase3b_deepity_cure/PHASE3B_DEEPITY_CURE_REPORT.md) · [JSON](outputs/phase3b_deepity_cure/summary.json) · [CSV](outputs/phase3b_deepity_cure/summary.csv) |
| **Track 3: Shared-Weight Bridge** | Unified 8-output shared neural router over Track-2A `Gemma-3-1B` concepts | **CONDITIONAL GO (11/12)** | `10/10` lossless (`≤ 5.07e-7`), **`6.54×`** leaner novel maps, **`4.52×`** `Q_func`, **`49.5×`** vs Dense UFR+X / **`18.3×`** vs SGD Twin / **`7.09×`** (1-step) & **`4.75×–6.93×`** (3-step) vs Rank-4 LoRA, **`100% vs 0%`** Prop. 6, **`8.48×`** XOR | [Report](outputs/phase7_shared_bridge/PHASE7_SHARED_BRIDGE_REPORT.md) · [JSON](outputs/phase7_shared_bridge/summary.json) · [CSV](outputs/phase7_shared_bridge/summary.csv) |
| **Track 2B: Zero-Template AST-DAG** | `Gemma-3-1B L17` + zero-English executable AST + `Stitch` macros | **NO-GO (4/6 Gates)** | **`0.00%`** archive degenerate, **`0.00%`** V5 FP, **`2.31×`** `Stitch` MDL compression (`975.8` bits/seed), `9.6` V5 niches (`5/5` vs Null); discovered **BPE Digitization Cliff** (`Fact(r) = 0.150` vs Null `0.291`) | [Report](outputs/phase6_track2b_dsl/PHASE6_TRACK2B_DSL_REPORT.md) · [JSON](outputs/phase6_track2b_dsl/summary.json) · [CSV](outputs/phase6_track2b_dsl/summary.csv) |
| **Horizon Scaling & Tier-2 `Gemma-2-2B`** | `3,600`-eval `Gemma-3-1B` + `Gemma-2-2B L20` Matryoshka `32k` vs JumpReLU `16k` | **Exp A MIXED · Exp B GO** | Exp A (`3,600` evals): `80.2` vs `91.4` V5 niches, `Max 0.962`, `100%` ISTA, `87.5%` coherent, `AUROC 0.846–0.910`; Exp B (`Gemma-2-2B`): Matryoshka **`57.4`** vs `44.0` niches (**`1.305×`**, **`5/5`**), **`1.351×`** lower `W_dec \|cos\|` (**`5/5`**), **`1.331×`** lower Max Jaccard (**`5/5`**), **`100%`** ISTA, **`87.5%`** coherent | [Report](outputs/phase5b_tier2_and_horizon/PHASE5B_TIER2_AND_HORIZON_REPORT.md) · [JSON](outputs/phase5b_tier2_and_horizon/summary.json) · [CSV](outputs/phase5b_tier2_and_horizon/summary.csv) |
| **Paper 3: Evolutionary UFR Adapter Grafting** | `Gemma-3-1B L17` (`GS2 16k`) & `Gemma-2-2B L20` (`Matryoshka 32k`), `K = 8` SAE span | **Phase 0 GO · P3-H1..H5 Mixed/Refuted** | Suite B2 cuts forgetting KL **`681x-3,672x`** (up to `4,457x` SGD) and WikiKL **`24.5x-2,145x`** vs `LoReFT`/`O-LoRA`/`LoRA`, **`5.26x-24.8x`** within-span sparse-vs-dense forgetting gains, **`0.00`** intruder dims; honest **`P3-H1..H5`** kill criteria & bounded-span plasticity ceiling (`25.3%-26.1%` Top-1) documented | [Guide](GRAFTING_README.md) · [Phase 0](outputs/p3_phase0_sanity/PHASE0_SANITY_REPORT.md) · [G3 B](outputs/p3_suite_b_gemma3_1b/P3_SUITE_B_GEMMA3_REPORT.md) · [G2 B](outputs/p3_suite_b_gemma2_2b/P3_SUITE_B_GEMMA2_REPORT.md) |

---

## 4. Pre-Flight Sanity Gates & Speed/Parity Benchmarks

Before running any multi-seed evolution, all four mandatory mathematical and systems invariants were verified on live frozen weights (`N_ref = 1,024`, `N_val = 512` WikiText-2, 6 pinned Zen 5 CPU threads, BF16 throughput & FP32 parity) across both ungated **Tier 0A (`GPT-2 Small L8` + `jbloom 24k` ReLU)** ([`outputs/phase0_sanity/summary.json`](outputs/phase0_sanity/summary.json)) and primary **Tier 1 (`Gemma-3-1B L17` + `Gemma Scope 2 16k` JumpReLU)** ([`outputs/phase0_sanity_gemma3_1b/summary.json`](outputs/phase0_sanity_gemma3_1b/summary.json)):

| Sanity Gate & Metric | Tier 0A: `GPT-2 Small L8` (`jbloom 24k` ReLU) | Tier 1: `Gemma-3-1B L17` (`GS2 16k` JumpReLU) | Mandatory Threshold | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Gate 1 — Held-Out `mean_random_cos` (raw → whitened)** | `0.8983 → 0.0009` | `0.9899 → 0.0008` | `[-0.05, +0.05]` | **GO** |
| **Gate 1 — Held-Out `IsoScore` (raw → whitened)** | `0.062 → 0.718` (`ref 0.976`) | `0.036 → 0.719` (`ref 0.969`) | `> 0.50` | **GO** |
| **Gate 1 — Held-Out RBF Gram `eRank` Lift** | `4.86 → 130.79` (**`26.92×`**) | `1.27 → 128.42` (**`100.95×`**) | `> 2.0×` | **GO** |
| **Gate 2 — Structured vs. Trap BALD Ratio (`8/8` Strict)** | **`3.72×`** (`0.780` vs `0.209`) | **`4.26×`** (`0.813` vs `0.191`) | `> 2.0×` (`8/8`) | **GO** |
| **Gate 2 — Trap vs. Struct Aleatoric (Total / Excess / `V_EoT`)** | `5.71×` / `7.48×` / `1.11×` | **`8.88×`** / **`12.20×`** / **`2.32×`** | Total `> 1.5×` | **GO** |
| **Gate 2 — `u_EoT^sd + R_nat` Separation (`R_nat == 0` Struct)** | **`8/8`** (`True`) | **`8/8`** (`True`) | `8/8` & `R_nat == 0` | **GO** |
| **Gate 3 — Repeated Decay (`20` steps) & Novel Repulsion** | **`98.4%`** / **`58.40×`** | **`98.4%`** / **`59.41×`** | `≥ 70%` / `> 2.0×` | **GO** |
| **Gate 3 — Loewner `min eig(Σ_t − Σ_{t+1})` & Retention** | `-1.58e-14` / `1.6%` | `-1.54e-14` / `1.6%` | `≥ -1e-12` / `< 50%` | **GO** |
| **Gate 3 — Live Online-Whitening BALD Spike (Thm. 3B)** | **`56.29×` jump** | **`55.70×` jump** (`0.0243 → 1.3538`) | `> 2.0×` | **GO** |
| **Gate 4 — BatchBALD vs. Naive Top-$M$ (`B=48, M=12`)** | MI `16.26` vs `10.37` · `12` vs `6` clus · `1.247 ms` | MI **`16.35`** vs `9.06` · **`12` vs `5`** clus · **`1.371 ms`** | Beats naive & `< 2 ms` | **GO** |
| **Gate 4 — Truncated KV-Cache Parity & BF16 Speedup** | `2.29e-05` · `403.2 → 127.3 ms` (**`3.17×`**) | unit **`1.19e-07`** · `2430.3 → 694.2 ms` (**`3.50×`**) | `< 1e-4` & `> 1.0×` | **GO** |
| **Gate 4 — Tail-NLL FP32 Parity & Top-16 Overhead** | `4.29e-06` · `49.2 ms` (`19.4%` of `V=2`) | **`9.54e-07`** · `250.9 ms` (`18.2%` of trunc `V=2`) | `< 1e-4` | **GO** |
| **Gate 4 — `PureTorchSAE` Slice Parity, Latency & `b_dec` Guard** | diff `0.00e+00` · `0.407 ms` (`M=256`) · DM `0.318` vs `4.972` | diff **`0.00e+00`** · **`0.497 ms`** (`M=128`) / `0.673 ms` (`M=256`) · DM `0.101` vs `8.545` | `< 1e-5` & `< 0.6 ms` | **GO** |

- **Artifacts:** [Gemma-3-1B Report](outputs/phase0_sanity_gemma3_1b/PHASE0_SANITY_REPORT.md) · [Gemma-3-1B JSON](outputs/phase0_sanity_gemma3_1b/summary.json) · [GPT-2 Report](outputs/phase0_sanity/PHASE0_SANITY_REPORT.md) · [GPT-2 JSON](outputs/phase0_sanity/summary.json)

---

## 5. Track 1 — Weight-Space `FER-Teacher → UFR-Student` Proof Engine

Tests Hypothesis **H4** directly in neural weight space across three frozen teachers: primary **`Gemma-3-1B (L17)`** (`16k` JumpReLU, `12,480` evals/arm/seed), cross-check **`Gemma-2-2B (L20 Matryoshka 32k)`** (`apply_b_dec=True`, `12,480` evals/arm/seed), and algorithmic companion **`Z_17 × Z_17`** (`algo_mod_p17`, `7,200` evals/arm/seed). Full analysis in [`outputs/phase1_track1/PHASE1_TRACK1_REPORT.md`](outputs/phase1_track1/PHASE1_TRACK1_REPORT.md), raw data in [`summary.json`](outputs/phase1_track1/summary.json) and [`summary.csv`](outputs/phase1_track1/summary.csv) (`2,218.2 s` total wall time; verdict **`CONDITIONAL GO`**).

| Frozen Teacher (`n = 5`, `ddof = 1`) | Ports (`max\|Δ\|`) | SGD Twin Parity (`R²` / `PSNR`) | Novel Internal Maps (`EFE` vs `SGD`, Ratio) | Orthonormal PCA `L_G` (`EFE` vs `SGD`, Δ) | Compat Adam MSE (`Sparse` vs `Dense UFR+X` vs `SGD Twin`) | `UFR+X` SGD vs Adam Flip | Prop. 6 Step-1 Awaken (`Adam` / `SGD`) | Core H4 Gates |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gemma-3-1B (L17)`** | `30` (`1.82e-06`) | `0.9974` / `46.3 dB` | `0.196 ± 0.057` vs `0.875 ± 0.087` (**`4.46×`**, **`5/5`**) | `0.429` vs `0.748` (**`-42.7%`**, **`5/5`**) | **`0.00555`** vs `0.00868` (`1.56×`, **`5/5`**) vs `0.00962` (`1.73×`, **`5/5`**) | **`2.30×`** (`5/5`) | **`99.3%`** / **`0.0%`** | **GO** |
| **`Gemma-2-2B (L20 Matryoshka)`** | `30` (`8.34e-07`) | `0.9950` / `46.3 dB` | `0.233 ± 0.078` vs `0.903 ± 0.126` (**`3.88×`**, **`5/5`**) | `0.260` vs `0.709` (**`-63.3%`**, **`5/5`**) | **`0.00178`** vs `0.00458` (`2.57×`, **`5/5`**) vs `0.00574` (`3.22×`, **`5/5`**) | **`2.51×`** (`5/5`) | **`96.5%`** / **`0.0%`** | **GO** |
| **`Z_17 × Z_17` (`algo_mod_p17`)** | `30` (`1.19e-07`) | `0.8209` / `38.1 dB` | `0.300 ± 0.182` vs `0.784 ± 0.254` (**`2.62×`**, **`5/5`**) | `0.669` vs `0.706` (`-5.2%`, `2/5`) | `0.00316` vs `0.00240` (`0.76×`, `3/5`) vs `0.04892` (`15.48×`, `3/5`) | `0.03×` (`3/5`) | `65.1%` / `0.1%` | **PARTIAL** |

**Key Takeaways & Brutally Honest Caveats:**
1. **Unanimous `5/5` Core UFR Confirmation on Both Frozen LLM+SAE Teachers:** Across all `60/60` real-LLM lossless ports (`max|Δ| ≤ 1.82e-06`) matched to `46.3 dB` (`R² ≥ 0.995`) behavioral-parity dense SGD twins, Cascading EFE cuts novel internal maps **`4.46×`** (`Gemma-3-1B`) and **`3.88×`** (`Gemma-2-2B`), cuts orthonormal PCA symmetry energy $L_G^{\text{PCA}}$ by **`-42.7%`** and **`-63.3%`** (`5/5`, $p_{\text{two}}=0.0625$), wins **`5/5`** on compatible Adam continual-edit forgetting against both `Dense UFR+X` and `Dense SGD Twin`, and verifies Proposition 6's Adam-vs-SGD off-support weight awakening (**`99.3%` / `96.5%`** vs **`0.0%`** on Step 1; `94.4%` / `96.4%` vs `0.0%` on Step 2).
2. **Candid Caveats (Reported Without Post-Hoc Retuning):**
   - Under dense column sweeps $W_l[:, j] + \delta u$, `Dense SGD Twin` scores higher raw `Fact(r)` (`0.442` vs `0.353` on `Gemma-3-1B`, `0.404` vs `0.322` on `Gemma-2-2B`, `0/5`) because dense unit perturbations $u$ simultaneously activate `67.7%–69.5%` exact-zero off-support pass-through weights; against matched sparse NEAT topology (`Fixed-Goal Direct`), Cascading EFE leads on all three teachers (`0.353` vs `0.324`, `0.322` vs `0.235`, `0.426` vs `0.374`).
   - On the discrete periodic `Z_17 × Z_17` torus, multi-harmonic elites hit a compactness barrier for Dense SGD twins (`R² = 0.8209` at `38.1 dB`), yielding `2/5` on `PCA L_G` and `3/5` on Adam forgetting despite `15.48×` lower mean MSE (`0.00316` vs `0.04892`).

![Track 1 Weight-Space FER to UFR Showdown](outputs/phase1_track1/figures/track1_ufr_showdown.png)

![Track 1 Adam vs Vanilla SGD UFR+X Forgetting Flip](outputs/phase1_track1/figures/track1_forgetting_flip.png)

---

## 6. Track 2 Diagnostic Ablations — Observer Showdown, Naive SAE Traps & The 100% "Deepity" Discovery

Before arriving at the coherent Track-2A substrate, two large-scale 5-seed diagnostic ablations (`432,000` total evaluations on `Gemma-3-1B L17` over the disjoint-screened `ConceptDAG` realizer, `337/370` primitives with `verify_disjoint == True`) stress-tested our observer and SAE prior hypotheses and surfaced two decisive refutations that drove the Track-2A redesign.

### 6.1 Epistemic Observer & Anisotropy Ablation (`180,000` Evals — Honest `NO-GO / PARTIAL`)
Comparing 5 epistemic selectors across 5 seeds × 150 gens (`outputs/phase2_observer/summary.json`, [`PHASE2_OBSERVER_REPORT.md`](outputs/phase2_observer/PHASE2_OBSERVER_REPORT.md)):

| Epistemic Regime (`5` Seeds × `150` Gens, `ddof = 1`) | Archive Gram `eRank` ↑ | `Vendi (q=1)` ↑ | Archive `KoLeo` ↑ | Winner `KoLeo` ↑ | Lag-10 Revisit ↓ | Mean `V_EoT` ↓ | Valid Niches ↑ | Max / Top-8 `u_detail` ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Full Frozen BatchBALD`** | `13.59 ± 1.44` | `7.04 ± 0.63` | `-1.106 ± 0.103` | **`-2.993 ± 0.429`** | **`0.00631 ± 0.00278`** | `0.0435 ± 0.0027` | `39.0 ± 5.3` | **`0.962` / `0.939`** |
| `Raw Unwhitened RFF` | **`18.35 ± 1.86`** | **`9.17 ± 0.65`** | `-1.084 ± 0.112` | `-8.237 ± 0.270` | `0.02417 ± 0.00785` | `0.0657 ± 0.0056` | **`59.2 ± 7.6`** | `0.948` / `0.921` |
| `Online-Whitened RFF` (`9` refits/run) | `10.90 ± 1.02` | `5.66 ± 0.50` | `-1.129 ± 0.029` | `-2.512 ± 0.050` | `0.03238 ± 0.02396` | **`0.0395 ± 0.0039`** | `32.6 ± 3.3` | `0.960` / `0.943` |
| `Whitened ASAL k-NN` | `13.72 ± 1.94` | `6.74 ± 0.88` | **`-1.075 ± 0.043`** | `-4.252 ± 0.289` | `0.01131 ± 0.00469` | `0.0595 ± 0.0043` | `43.8 ± 8.0` | `0.960` / `0.943` |
| `LLM-as-Judge` (`VLM-Picbreeder` Rubric) | `7.97 ± 1.08` | `4.36 ± 0.54` | `-1.453 ± 0.086` | `-9.495 ± 1.184` | `0.64000 ± 0.14827` | `0.0501 ± 0.0137` | `29.2 ± 5.2` | `0.951` / `0.929` |

- **Confirmed Strengths:** `Full Frozen BatchBALD` is the **only** regime holding lag-10 revisit `< 0.01` on `5/5` seeds — cutting revisit **`101.4×`** vs. `VLM-Picbreeder` LLM-as-Judge (`0.00631` vs `0.64000`, `5/5`, plus `5/5` across every diversity metric), **`5.13×`** vs. Online-Whitened RFF (`0.03238`, `5/5`, plus `5/5` higher Gram `eRank` `1.25×` and `Vendi` `1.24×`, live-confirming Theorem 3B), `3.83×` vs. Raw Unwhitened (`5/5`), and `1.79×` vs. ASAL k-NN (`4/5`), while cutting `V_EoT` `5/5` vs. both Raw (`1.51×`) and ASAL (`1.37×`) and gaining `+5.24` / `+1.26` nats on fixed-sample Winner `KoLeo` (`5/5`).
- **Candid H1 Kill Criterion Refutation:** Despite dominating fixed-sample Winner `KoLeo` and revisit, `Full Frozen BatchBALD` lost `0/5` to `Raw Unwhitened RFF` on Archive Gram `eRank` (`13.59` vs `18.35`) and Occupied Niches (`39.0` vs `59.2`). Anisotropic collapse (`cos ≈ 0.996`) flattens `Raw Unwhitened`'s BALD landscape into high-jitter, duplicate-heavy (`Winner KoLeo = -8.24`) quasi-random drift that scatters shallower sentences across more niche buckets.

![Phase 2 Epistemic Observer Ablation](outputs/phase2_observer/figures/phase2_observer_ablation.png)

### 6.2 SAE Calibration, Live Theorem-1 Traps & The 100% Mad-Libs "Deepity" Trap (`252,000` Evals — Honest `NO-GO`)
Evaluating 8 regimes (7 evolved + matched `Random Mad-Libs Null`, `outputs/phase3_sae_eot/summary.json`, [`PHASE3_SAE_EOT_REPORT.md`](outputs/phase3_sae_eot/PHASE3_SAE_EOT_REPORT.md)):

- **Live Confirmation of Both Theorem-1 Naive SAE Failure Modes:**
  - `naive_all_sae_lse` (uncurated LSE over all `16,384` SAE latents) is hijacked **`78.5%`** of the time by unbounded structural/syntax hubs (`sae_197` / `sae_23`) peaking at **`3,216.0`** (`0.21%` curated overlap), collapsing valid V5 niches **`3.47×`** (`12.0 ± 2.3` vs Full `41.6 ± 6.6`, `5/5`).
  - `naive_zscore_sae` (unconditional z-score normalization) explodes rare-feature misfires (`sae_12397` / `sae_12428`) to **`1,441.9σ`** (range `1,214.5–1,555.4σ`, **`0.00%`** curated overlap), cutting valid V5 niches **`1.86×`** (`22.4 ± 2.1`, `5/5`).
- **Broad Curated SAE + BALD Quantitative Wins:** `Full` discovers **`41.6 ± 6.6`** `V_audit=5` niches — **`4.95×`** Pure Epistemic (`8.4`), **`4.08×`** Random Mad-Libs Null (`10.2`), **`11.56×`** Fixed Single-Concept (`3.6`, `121.0×` lower revisit), and **`1.76×`** No-BALD Pragmatic-Only (`23.6`, `128.5×` lower revisit), all `5/5`.
- **Candid Discovery of the `100%` Mad-Libs "Deepity" Trap (Two H2 Kill Criteria Triggered):** A blind inspection of Seed-42 Top-16 elites revealed **`16/16 (100.0%)` failure**: `0%` gibberish and `0%` keyword spam, yet **`100%` pseudo-profound cross-domain jargon soup** sitting at elevated **`NLL = 5.93 ± 0.10`** (*"Within a glacier, a serrated coil adapts to a branch, rather than a gyroscope yielding to a canister"*), alongside **`31.3%` (5/16)** subword/formatting SAE illusions (`c032` `'ing/ancers'`, `c219` `'Ref/REF'`, `c248` `'Bus/BUS'`) that slipped past regex curation. Moreover, because the grammatical realizer already prevented single-view token-soup exploits, `V=2` EoT reduced V5 FP only **`1.25×`** vs. `No-EoT` (`3.21%` vs `4.03%`, `< 2.0×` kill threshold).

![Phase 3 SAE Calibration and Discrete EoT Ablation](outputs/phase3_sae_eot/figures/phase3_sae_eot_ablation.png)

---

## 7. Track 2A — 3-Part Deepity Cure, ISTA, Compositional UFR & Cross-Family Transfer

Directly addressing every root cause exposed by the Phase 3 blind audit, **Track 2A** ([`outputs/phase3b_deepity_cure/PHASE3B_DEEPITY_CURE_REPORT.md`](outputs/phase3b_deepity_cure/PHASE3B_DEEPITY_CURE_REPORT.md), [`summary.json`](outputs/phase3b_deepity_cure/summary.json), [`summary.csv`](outputs/phase3b_deepity_cure/summary.csv)) applies a **3-part structural cure** at exact `1,200`-eval / `2,400` `V=2` forward-pass parity across 5 seeds:
1. **Automated SAE Concept Scrubber** ([`sae_scrubber.py`](src/llm_efe_picbreeder/substrates/track2_llm_mutator/sae_scrubber.py)): Filters `M = 256 → M_clean = 127` genuinely semantic concepts (stripping `129` subword-continuation, formatting, proper-noun, and single-token-collapse features).
2. **WikiText-Calibrated Tight Bandpass Gate:** Tightens upper perplexity cap `nu_hi: 6.5 → 4.2` (calibrated to `Gemma-3-1B` WikiText-2 `mean NLL = 3.82`).
3. **Zero-RLHF Base-LLM Semantic Mutator** ([`llm_mutator.py`](src/llm_efe_picbreeder/substrates/track2_llm_mutator/llm_mutator.py)): Replaces fixed Mad-Libs templates with frozen **`google/gemma-3-270m`** (pure base model, zero chat-template/RLHF, 4 KV-cached few-shot Picbreeder operators, `0` concept-trigger leakage).

### 7.1 4-Arm 5-Seed Deepity Cure Comparison (`ddof = 1`, Exact `1,200` Evals / `2,400` `V=2` Passes)

| Arm (`Gemma-3-1B L17`, Scrubbed `M_clean = 127`, Tight `nu_hi = 4.2`) | Valid V5 Niches (Tight `4.2`) ↑ | Eval `R_nat==0` (%) ↑ | Mean NLL ↓ | Blind Deepity / Coherent (`S42 Top-16`) | Max / Top-8 `u_det_v5` ↑ | Gram `eRank` ↑ | Lag-10 Revisit ↓ | Bursts / Ret. / Outer Casc. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Mad-Libs Ref (nu_hi=6.5, M=256)` | `0.0 ± 0.0` | `0.0 ± 0.0` | `5.93 ± 0.12` | `100.0%` / `0.0%` | `0.000` / `0.000` | `8.2 ± 1.0` | `0.018 ± 0.012` | `0 / — / 0` |
| `Mad-Libs Tight (nu_hi=4.2, M_clean=127)` | `1.8 ± 2.5` | `21.6 ± 26.4` | `4.87 ± 1.09` | `100.0%` / `0.0%` | `0.354` / `0.303` | `2.4 ± 1.2` | `0.295 ± 0.297` | `0 / — / 0` |
| **`LLM-Mut Flat EFE` (`nu_hi=4.2, M_clean=127`)** | **`68.4 ± 3.0`** (**`38.0×`**) | **`88.3 ± 3.1`** | **`3.23 ± 0.05`** | — | **`0.948` / `0.895`** | **`43.2 ± 1.4`** | **`0.000 ± 0.000`** | `0 / — / 0` |
| **`LLM-Mut Cascading EFE` (`nu_hi=4.2, M_clean=127`)** | **`61.2 ± 2.9`** (**`34.0×`**) | **`87.7 ± 3.9`** | **`3.30 ± 0.07`** | **`12.5%`** / **`87.5%`** | `0.947` / `0.889` | `37.8 ± 1.8` | `0.003 ± 0.006` | `4.0` / **`80%`** / **`46.4`** |

- **H2 Verdict (`GO`):** Cuts Blind Top-16 Deepity **`100.0% → 12.5%`** (`2/16`, passing `<= 15%` gate; **`87.5%` genuinely human-meaningful coherence**, `0%` gibberish, `0%` keyword spam, `0%` subword SAE illusions), cuts mean NLL from `5.93 → 3.30`, and discovers **`34.0×`** (`61.2` vs `1.8`, `5/5`) more verified tight niches than tight Mad-Libs (which collapses onto a single niche and remains `100%` Deepity — proving tight NLL alone cannot cure Mad-Libs!).
- **H3 Verdict (`MIXED / PARTIAL`):** Cascading achieves `80%` burst `#1` retention and `46.4` outer cross-concept cascades/seed at exact `V=2` pass parity, tying Flat on Top-8 `u_det_v5` (`0.889` vs `0.895`, `3/5`) while candidly trading `-7.2` niches (`61.2` vs `68.4`, `0/5`) at 1,200 evals.

### 7.2 Sample Evolved Coherent Propositions (Seed 42 `llm_mut_cascading_efe`, Zero Trigger Leakage)
- **[`c033_weight`]** (`u_v5 = 0.951`, `NLL = 2.60`, *PASS*): *"A jet-powered aircraft that can reach speeds over 2,500 mph can fly in the air at low altitudes."*
- **[`c022_alternatives`]** (`u_v5 = 0.868`, `NLL = 3.57`, *PASS*): *"The railroads are a cheaper way to transport goods than are the larger freights, as the railroads offer shorter distances and easier delivery."*
- **[`c013_intact`]** (`u_v5 = 0.931`, `NLL = 3.38`, *PASS*): *"In the Arctic, dogs are able to keep their coat warm and dry for their job in the cold and snow."*
- **[`c004_timetable`]** (`u_v5 = 0.911`, `NLL = 3.61`, *PASS*): *"Trains and buses can move quickly between large cities, which reduces congestion during rush hour."*
- **[`c085_camping`]** (`u_v5 = 0.853`, `NLL = 3.33`, *PASS*): *"In colder climates, dogs spend most of their time sleeping in a cozy shelter or in an outside living area."*

### 7.3 Decoder-Grounded ISTA, Compositional UFR & Unseen Cross-Family Transfer (H5 — **`GO`**)
1. **5-Step Decoder-Grounded ISTA (`W_dec`, Top-16 × 5 Seeds):** `llm_mut_cascading_efe` achieves **`100.0% ± 0.0%`** verified peak-token rate and **`100.0% ± 0.0%`** Top-1 preservation (`cos = 1.000 ± 0.000`, target retention `0.999`, **`+21.3%`** reconstruction MSE improvement; `llm_mut_flat_efe`: `98.8% ± 2.8%`).
2. **Compositional UFR Continual-Edit Retention (`5` Seeds, `ddof = 1`):**
   - **Track-2A Modular Proposition Library:** Target gain **`+0.8270 ± 0.2192`**, Unrelated SAE drift **`0.00000 ± 0.00000`**, Prev-edited forgetting **`0.00000 ± 0.00000`** (`5/5` wins vs. every baseline: Continual Rank-4 LoRA-SFT `0.00244` / `0.07960`, Discrete GCG `0.03156` / `0.12945`, Direct-Objective Evolution `0.06674` / `0.26530`).
   - *Candid Architectural Bridge Note:* Zero drift in a modular proposition library arises from string-level isolation; **Track 3 (§8)** eliminates separate-string isolation entirely by testing weight-space continual edits inside **one unified shared-weight neural network**.
3. **Held-Out Cross-Family Transfer (`80` Elites / `38` Concepts, DiffMean Probes Trained Strictly on WikiText-2):**
   - **`EleutherAI/pythia-160m` (L8):** **`AUROC = 0.881`** (`z = +1.788 ± 1.229`, `95.0%` positive, `p = 1e-4` [`9.999e-05`]) vs. `0.749` for Mad-Libs (`llm_mut_flat_efe`: `0.859`).
   - **`openai-community/gpt2` (L8):** **`AUROC = 0.894`** (`z = +2.252 ± 1.378`, `95.0%` positive, `p = 1e-4` [`9.999e-05`]) vs. `0.682` for Mad-Libs (`llm_mut_flat_efe`: `0.902`).

![Phase 3B Deepity Cure, ISTA, Compositional UFR and Cross-Family Transfer](outputs/phase3b_deepity_cure/figures/phase3b_deepity_cure.png)

---

## 8. Track 3 — Shared-Weight Modular UFR Neural Concept Router Bridge

Closes the bridge between **Track 1** (weight-space `UFR+X`) and **Track 2A** (autonomously evolved coherent `Gemma-3-1B + Gemma Scope 2` concepts) inside **ONE unified 8-output shared-weight neural network** (`R^8 → (0, 1)^8`, zero per-concept separate models or string-dict tricks; [`src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py`](src/llm_efe_picbreeder/substrates/track3_shared_bridge/shared_concept_router.py), [`outputs/phase7_shared_bridge/PHASE7_SHARED_BRIDGE_REPORT.md`](outputs/phase7_shared_bridge/PHASE7_SHARED_BRIDGE_REPORT.md), [`summary.json`](outputs/phase7_shared_bridge/summary.json), [`summary.csv`](outputs/phase7_shared_bridge/summary.csv)).

Trained on `165` real Track-2A evolved propositions + `1,000` WikiText-2 passages and evaluated on `400` strictly held-out unseen WikiText-2 `val+test` passages (`24,320` exact matched evals/arm/seed across 5 seeds; `507.1 s` total compute + `49.0 s` cached extraction; verdict **`CONDITIONAL GO [11/12 GATES PASSED]`**):

- **Lossless Multi-Output Ports & Behavioral-Parity Twins:** **`10/10`** lossless `LayerizedDAG` ports (**`max|Δ| = 5.07e-07 ≤ 1e-5`**); `Dense UFR+X` exact clone (`R² = 1.0000`); `Dense SGD Twin` parity **`R² = 0.9965 ± 0.0012`** (min-concept `0.9808`); `Rank-4 LoRA Twin` parity **`R² = 0.9882 ± 0.0201`** (`lora_init_max_diff = 0.0`).

| Shared-Weight Architecture (`R^8 → (0,1)^8`, `n = 5`, `ddof = 1`) | Novel Maps (`\|ρ\|≤0.98`) ↓ | Struct `Q_reach` / Func `Q_func` ↑ | Unseen Wiki `R²` ↑ | Single-Step Adam Other-7 MSE ↓ | Single-Step SGD Other-7 MSE ↓ | Seq-3 Adam Untouched-5 MSE ↓ | Seq-3 Adam Prev-Edit MSE ↓ | Incompat XOR Adapt Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`EFE Sparse-DAG` (Arm 1)** | **`0.152 ± 0.099`** | **`0.406`** / **`0.688`** | `0.341 ± 0.101` | **`0.00090 ± 0.00190`** | `0.00141 ± 0.00315` | **`0.00639 ± 0.01051`** | **`0.00305 ± 0.00407`** | **`0.990`** (`8.48×` vs compat) |
| `Dense UFR+X` (Twin A, freed) | `0.152 ± 0.099` | `0.000` / — | `0.341 ± 0.101` | `0.04440 ± 0.02715` (**`49.5×`**) | **`0.00018 ± 0.00038`** (`250.2×` ↓) | `0.15095 ± 0.06469` (**`23.6×`**) | `0.04937 ± 0.03025` | `0.526` |
| `Dense SGD Twin` (Twin B) | `0.996 ± 0.009` (**`6.54×`**) | `0.000` / `0.152` (**`4.52×`**) | `0.343 ± 0.103` | `0.01642 ± 0.01345` (**`18.3×`**) | `0.00154 ± 0.00100` | `0.03889 ± 0.02460` (**`6.09×`**) | `0.00459 ± 0.00171` | `0.551` |
| `Rank-4 LoRA Twin` (Twin C) | `0.996 ± 0.009` | `0.000` / `0.190` | `0.339 ± 0.100` | `0.00636 ± 0.00258` (**`7.09×`**) | `0.00042 ± 0.00041` | `0.03032 ± 0.02024` (**`4.75×`**) | `0.02115 ± 0.01265` (**`6.93×`**) | `0.299` |
| `Direct Multi-Task NEAT` (Arm 2) | `0.141 ± 0.055` | `0.280` / `0.744` | **`0.461 ± 0.047`** | **`6.06e-05 ± 9.68e-05`**\* | **`6.72e-05 ± 1.26e-04`** | **`0.00112 ± 0.00114`** | `0.00631 ± 0.01009` (`2.07×`) | `0.958` |

*\*Single failed gate (`11/12` passed): see candid Clune-Mouret-Lipson Pareto & Seed-512 hub analysis below.*

**Key Takeaways & Brutally Honest Caveats:**
1. **True Shared-Weight `UFR+X` Forgetting Resistance:** Inside ONE unified 8-concept network with zero replay, `EFE Sparse-DAG` builds **`6.54×`** leaner novel internal maps (`5/5`), **`4.52×`** higher functional Jacobian modularity `Q_func` (`5/5`), `83.1%` specialized 1–2 concept hidden nodes (`1.63` concepts/node vs `8.00` dense), and cuts single-step Adam Other-7 forgetting **`49.5×`** vs. `Dense UFR+X` (`5/5`), **`18.3×`** vs. `Dense SGD Twin` (`5/5`), and **`7.09×`** vs. `Rank-4 LoRA Twin` (`4/5`, CI excludes 0; unseen WikiText Other-7 MSE `0.00078`). Under sequential 3-step continual edits ($c_1 \to c_2 \to c_3$), `EFE Sparse-DAG` cuts untouched-5 MSE **`23.6×` / `6.09×` / `4.75×`** (`5/5` each) and cuts previous-edited forgetting **`6.93×`** vs. `Rank-4 LoRA Twin` (`5/5`) and **`2.07×`** vs. `Direct Multi-Task NEAT`.
2. **Exact Proposition 6 Awakening & XOR Double-Dissociation:** On `Dense UFR+X`, Step-1 `W^(L)` row-$c_1$ and active-grad awakening hit **`100.0%` (Adam) vs. `0.0%` (SGD)** (Step-2 upstream cascade **`97.7%` vs. `0.0%`**), and switching `Dense UFR+X` from Adam to Vanilla SGD slashes Other-7 forgetting **`250.2×`** (`5/5`). On the incompatible 4-concept XOR edit control, `EFE Sparse-DAG` target adaptation collapses **`8.48×`** (`0.117 → 0.990`, `5/5`, CI `[+0.732, +0.976]`).
3. **Candid Pareto Tradeoff & Single Failed Gate:** Comparing `EFE Modular Router` against unconstrained `Direct Multi-Task NEAT` directly exposes the **Clune-Mouret-Lipson modularity-accuracy Pareto frontier**: `EFE` achieves `1.45×` higher structural `Q_reach` (`0.406` vs `0.280`, `4/5`) with leaner graphs (`35.6` vs `61.2` edges) and `2.07×` lower 3-step prev-edited forgetting, while `Direct NEAT` achieves higher unseen WikiText `R²` (`0.461` vs `0.341`, `0/5`) and edges single-step Adam MSE (`6.06e-05` vs `0.00090`, `1/5` wins with `2/5` exact `0.000000` ties) due to a Seed-512 EFE shared hub (`0.00429`) combined with Direct's weaker target adaptation (`0.250` vs EFE `0.117`).

![Phase 7 Shared-Weight Modular UFR Neural Concept Router Bridge](outputs/phase7_shared_bridge/figures/phase7_shared_bridge.png)

---

## 9. Track 2B — Zero-Template Executable Program AST-DAG & The BPE Digitization Cliff

Tests an alternative zero-English, zero-template **executable Program AST-DAG** (`src/llm_efe_picbreeder/substrates/track2b_dsl/`, [`outputs/phase6_track2b_dsl/PHASE6_TRACK2B_DSL_REPORT.md`](outputs/phase6_track2b_dsl/PHASE6_TRACK2B_DSL_REPORT.md), [`summary.json`](outputs/phase6_track2b_dsl/summary.json), [`summary.csv`](outputs/phase6_track2b_dsl/summary.csv)) combining deterministic execution traces (`1D` sequence + `8×8` cellular grid), `V_audit=5` AST $\alpha$-renaming + seed-jitter EoT, and lossless `Stitch` sub-AST macro abstraction (`2,176` exact evals / `4,352` `V=2` passes per arm per seed across 5 seeds; `4,856.6 s` total; honest verdict **`NO_GO [4/6 Gates Passed]`**).

| Metric (`n = 5`, `ddof = 1`, Zero English / Zero Literals) | `Cascading AST + Stitch` | `Flat Branching AST` | `Direct-Goal AST` | `Random AST Null` |
| :--- | :---: | :---: | :---: | :---: |
| **Valid Occupied Niches (`V_audit=5` / Trace-Only) ↑** | **`9.60 ± 0.89`** / **`9.60`** | `9.40 ± 0.55` / `9.40` | `1.00 ± 0.00` / `1.00` | `4.60 ± 1.82` / `4.60` |
| **Multi-View `V_audit=5` FP Rate ↓** | **`0.000 ± 0.000`** | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.000 ± 0.000` |
| **Archive / Final Pop Degenerate Loop Rate ↓** | **`0.000`** / **`0.037`** | `0.000` / `0.087` | `0.000` / `0.025` | `0.000` / `0.119` |
| **Verified Max / Top-8 `u_detail_EoT` (`V_audit=5`) ↑** | `0.888` / `0.734` | `0.906` / `0.786` | `0.898` / `0.898` | `0.764` / `0.627` |
| **5-Step ISTA Verified Rate / Code Cosine ↑** | `98.2%` / **`1.000`** | `100.0%` / `1.000` | `100.0%` / `1.000` | `100.0%` / `1.000` |
| **`Stitch` Lossless MDL Compression (Bits Saved)** | **`2.31×`** (`975.8` bits, `11.4` macros) | — | — | — |
| **Continuous $\theta_{\text{const}}$ Sweep `Fact(r)` ↑ *(Falsified)*** | `0.150 ± 0.066` | `0.222 ± 0.062` | `0.271 ± 0.092` | **`0.291 ± 0.067`** |

- **What Worked (`4/6` Gates Passed):** `100%` verified zero English words/string literals, **`0.00%`** archive degenerate loops, **`0.00%`** `V_audit=5` false positives, `9.60 ± 0.89` valid niches (`5/5` over Random Null `4.60` and Direct-Goal `1.00`, `100%` retained when AST expressions are stripped to trace-only), **`2.31×`** lossless `Stitch` MDL compression (`1.92×` live, `2.42` compressed macro calls/elite), and statistically significant GPT-2 cross-family transfer (`AUROC = 0.624`, `p_one = 0.0087`).
- **Candid Discovery — The BPE Digitization Cliff (`2/6` Gates Falsified):** Sweeping a continuous AST constant $\theta_{\text{const}}$ varies the executed numeric sequence smoothly and monotonically (`[-1,-4,-6,-7] → [0,0,0,0]`), **yet** Gemma-3's discrete BPE/SentencePiece tokenization of rendered decimal numbers introduces sharp non-monotonic SAE activation cliffs (`Mono = 0.196`), depressing Cascading `Fact(r) = 0.150` below Direct-Goal (`0.271`) and Random Null (`0.291`). This empirically validates our dual-track architecture: formal smooth-sweep weight-space UFR requires continuous neural circuits (**Tracks 1 & 3**), while AST-DAGs serve best for zero-template structural discovery and lossless `Stitch` macro reuse.

![Phase 6 Track 2B Executable AST-DAG Overview](outputs/phase6_track2b_dsl/figures/phase6_track2b_dsl.png)

---

## 10. Horizon Scaling (`3,600` Evals) & Tier-2 `Gemma-2-2B` Matryoshka vs. JumpReLU

Scales Track 2A to `3×` longer horizon on `Gemma-3-1B` (**Experiment A**, `3,600` exact matched evals / `7,200` `V=2` passes/arm/seed) and tests Tier-2 **`Gemma-2-2B (L20, Trunc 21L)` Matryoshka `32k` (`L0=40`, `apply_b_dec=True`, `M_clean=128`) vs. JumpReLU `16k` (`L0=38`, `apply_b_dec=False`, `M_clean=128`)** feature absorption & niche redundancy (**Experiment B**, `960` exact matched evals / `1,920` `V=2` passes/arm/seed, shared whitening `IsoScore_val = 0.702` / `white_cos = 0.0013`, WikiText-calibrated tight gate `nu_hi = 4.0`; [`configs/phase5b_tier2_and_horizon.yaml`](configs/phase5b_tier2_and_horizon.yaml), [`outputs/phase5b_tier2_and_horizon/PHASE5B_TIER2_AND_HORIZON_REPORT.md`](outputs/phase5b_tier2_and_horizon/PHASE5B_TIER2_AND_HORIZON_REPORT.md), [`summary.json`](outputs/phase5b_tier2_and_horizon/summary.json), [`summary.csv`](outputs/phase5b_tier2_and_horizon/summary.csv)).

### 10.1 Experiment A — `3×` Longer-Horizon Track-2A Scaling (`Gemma-3-1B`, `3,600` Exact Matched Evals)

| Arm (`n = 5`, `ddof = 1`, Scrubbed `M_clean = 127`, `nu_hi = 4.2`) | Valid V5 Niches ↑ | Eval `R_nat==0` (%) ↑ | Mean NLL ↓ | Max / Top-8 / Top-16 `u_det_v5` ↑ | Gram `eRank` ↑ | `Vendi` ↑ | `KoLeo` ↑ | Lag-10 Revisit ↓ | Bursts / Ret. / Outer Casc. (`#1`) / Chains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Gemma-3-1B Cascading (3,600 evals, 6 bursts)`** | `80.2 ± 2.4` | `89.0 ± 2.7` | **`3.24 ± 0.07`** | **`0.962`** / **`0.932`** / `0.906` | `48.6 ± 2.2` | `36.6 ± 2.1` | `-0.678 ± 0.110` | `0.001 ± 0.002` | `6.0` / **`83%`** / **`74.0`** (`54.0`) / **`4.4`** |
| **`Gemma-3-1B Flat Branching (3,600 evals)`** | **`91.4 ± 5.8`** | **`91.0 ± 4.0`** | `3.29 ± 0.10` | `0.958` / `0.931` / **`0.915`** | **`56.2 ± 2.1`** | **`42.2 ± 1.7`** | **`-0.475 ± 0.067`** | **`0.001 ± 0.001`** | `0 / — / 0 (0) / 0` |

- **Honest Horizon Scaling Finding (`H3: MIXED / PARTIAL`):** Tripling the matched budget (`1,200 → 3,600` evals) scales coherent semantic niche coverage smoothly without plateauing or revisit collapse (`Cascading`: `61.2 → 80.2`, `Flat`: `68.4 → 91.4`, lag-10 revisit `0.001`), preserves **`12.5%` Deepity / `87.5%` Coherent** on Seed-42 blind audit (`0%` gibberish/spam/subword), **`100.0% ± 0.0%`** 5-step ISTA on both arms, and strong unseen cross-family transfer (`Pythia-160M`: Cascading **`AUROC = 0.846`** / Flat **`0.881`**; `GPT-2`: Cascading **`0.892`** / Flat **`0.910`**, all `p = 1e-4`). Candidly, the breadth-vs-cascade tradeoff persists at `3,600` evals: Cascading drives `74.0` outer cascades (`54.0` final `#1`), `4.4` multi-hop chains/seed, and slightly edges Flat on `Max` (`0.962` vs `0.958`, `3/5`) and `Top-8` (`0.932` vs `0.931`, `3/5`), while Flat retains a `5/5` breadth lead (`+11.2` niches, `+7.6` Gram `eRank`, `Top-16` `0.915` vs `0.906`) because base-LLM mutation already supplies strong local semantic fluency without spending `36%` of evaluations in single-niche bursts.

### 10.2 Experiment B — Tier-2 `Gemma-2-2B (L20)` Matryoshka `32k` vs. JumpReLU `16k` (**`GO`**)

| Arm (`Gemma-2-2B L20`, `M_clean = 128`, `nu_hi = 4.0`, `960` Evals) | Valid V5 Niches ↑ | Max / Top-8 / Top-16 `u_det_v5` ↑ | Gram `eRank` ↑ | `W_dec` Mean / Max `\|cos\|` ↓ | Evolved Jaccard Max / Mean ↓ | Asym. Absorption `P(b\|a)` ↓ | 5-Step ISTA (`cos`) ↑ | Blind Deepity / Coherent (`S42`) | Unseen `Pythia` / `GPT-2` AUROC (`#C`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Matryoshka 32k` (`L0=40`, `b_dec=True`)** | **`57.4 ± 3.6`** (**`1.305×`**, **`5/5`**) | **`0.769` / `0.651` / `0.603`** (`5/5` Top-16) | **`29.0 ± 2.0`** (`4/5`) | **`0.0215`** (**`1.351×`**, **`5/5`**) / **`0.4452`** (`5/5`) | **`0.4506`** (**`1.331×`**, **`5/5`**) / `0.1009` | **`0.2715`** (**`1.123×`**, **`5/5`**) | **`100.0%`** (`0.998`, `+69.4%`) | **`12.5%`** / **`87.5%`** | `0.817` / `0.802` (**`44`** concepts) |
| **`JumpReLU 16k` (`L0=38`, `b_dec=False`)** | `44.0 ± 4.7` | `0.747` / `0.618` / `0.565` | `26.3 ± 2.1` | `0.0290` / `0.4715` | `0.5996` / **`0.0960`** | `0.3048` | `95.0%` (`0.949`, `+25.7%`) | **`12.5%`** / **`87.5%`** | **`0.853`** / **`0.860`** (`32` concepts) |

- **Tier-2 `2B` Scale-Up & Matryoshka Redundancy Reduction (`GO`):** On frozen `Gemma-2-2B L20`, both SAEs pass the blind anti-Deepity gate identically (**`12.5%` Deepity / `87.5%` Coherent**, `0%` gibberish/spam/subword, `90%–95%` burst retention, `0.000–0.002` revisit) and transfer significantly to unseen `Pythia-160M` and `GPT-2` (`p = 1e-4` all). **Matryoshka `32k`** beats **JumpReLU `16k`** on **`5/5` seeds** (`p_one = 0.0312`) across valid V5 niches (**`57.4` vs `44.0`, `1.305×`**, CI `[+8.80, +18.00]`), Top-16 `u_detail_v5` (`0.603` vs `0.565`), discovered `W_dec` mean `|cos|` (**`1.351×` lower**, `0.0215` vs `0.0290`, CI `[-0.0080, -0.0071]`), `W_dec` max `|cos|` (`0.4452` vs `0.4715`), worst-case co-firing Jaccard Max (**`1.331×` lower**, `0.4506` vs `0.5996`), asymmetric parent-child containment $P(b \mid a)$ (**`1.123×` lower**, `0.2715` vs `0.3048`), and 5-step ISTA (**`100.0%`** vs `95.0%`, `+69.4%` vs `+25.7%` recon improvement).
- **Candid Nuances:** Mean co-firing Jaccard is tied/slightly higher on Matryoshka (`0.1009` vs `0.0960`, `1/5`; WikiText-2 val `0.1053` vs `0.0846`) because multi-scale Matryoshka co-activates more nested features per elite (`11.57` vs `9.35`) while suppressing worst-case feature splitting and asymmetric absorption; similarly, JumpReLU exhibits sharper per-elite cross-family AUROC (`0.853 / 0.860` over `32` concepts) whereas Matryoshka transfers across **`1.38×`** broader concept coverage (`44` concepts, `0.817 / 0.802`).

![Phase 5B Horizon Scaling and Tier-2 Gemma-2-2B Matryoshka vs JumpReLU](outputs/phase5b_tier2_and_horizon/figures/phase5b_tier2_and_horizon.png)

---

## 10B. Paper 3: Evolutionary UFR Adapter Grafting into Frozen LLMs

Branch `feat/ufr-adapter-grafting` extends `llm_efe_picbreeder` with a 7-module grafting stack under [`src/llm_efe_picbreeder/grafting/`](src/llm_efe_picbreeder/grafting/) (`__init__.py`, `tail_runner.py`, `atom_curator.py`, `sae_span_graft.py`, `null_anchor_efe.py`, `baselines_graft.py`, `benchmark_suites.py`) that grafts a `37-51` parameter evolved sparse UFR routing DAG directly into the mid-layer residual stream of frozen `google/gemma-3-1b-pt` (`L17`, `Gemma Scope 2 16k`) and `google/gemma-2-2b` (`L20`, `Matryoshka 32k`), strictly confined to a curated `K = 8` causal SAE decoder span `span(D)` with a `C^1` odd deadzone gate and smooth radial cap. Full architecture details, 5-seed tables, figures, and artifact links are in [`GRAFTING_README.md`](GRAFTING_README.md).

- **Verified 5-Seed Continual Retention & Safety Gains (`outputs/p3_*/summary.json`, `n = 5`, `ddof = 1`):**
  - **Phase 0 Pre-Flight (`GO` on both models):** `0.000e+00` FP32 tail and autograd parity, `24/24` KV-cache exact match, curated `K = 8` mutual coherence `mu(D) = 0.2429` (`Gemma-3-1B`) and `0.1595` (`Gemma-2-2B`), bitwise `0.0e+00` dormant off-topic KL, and `100.0%` vs `0.0%` live Step-1 Adam-vs-SGD off-support awakening.
  - **Suite B2 6-Task Continual Stream (`T1 -> T6`):** Relative to unrestricted `LoReFT-r4`, `O-LoRA-qv`, and `LoRA-qv`, `ufr_efe_graft_adam` cuts prior-task forgetting KL **`681x-870x`** on `Gemma-2-2B` and **`1,390x-3,672x`** on `Gemma-3-1B` (up to **`4,457x`** for `ufr_efe_graft_sgd`), cuts Step-`T6` off-topic `WikiText-2` collateral KL **`24.5x-78.5x`** on `Gemma-2-2B` and **`327x-972x`** (`ufr_efe_graft_adam`) / **`721x-2,145x`** (`ufr_efe_graft_sgd`) on `Gemma-3-1B`, produces **`0.00`** Shuttleworth intruder dimensions and **`0.000`** SAE-span orthogonal leak, and holds max WikiText-2 PPL ratio `<= 1.009x` (`Gemma-3-1B`) / `<= 1.005x` (`Gemma-2-2B`).
  - **Within-Span Sparse-vs-Dense Isolation:** Inside the identical bounded `K = 8` SAE span, `ufr_efe_graft_adam` cuts sequential forgetting KL **`5.26x-7.28x`** on `Gemma-2-2B` and **`17.8x-24.8x`** on `Gemma-3-1B` (`5/5` seeds) vs `Dense UFR+X Adam`, `Dense MLP 1216`, and `Dense MLP 9220`.
- **Honest Pre-Registered Refutations & Bounded-Span Plasticity Ceiling:**
  - Strict pre-registered verdicts without threshold retuning: `Gemma-3-1B` records `P3-H1: NO-GO`, `P3-H2: PARTIAL`, `P3-H3: PARTIAL`, `P3-H4: NO-GO`, `P3-H5: NO-GO`; `Gemma-2-2B` records `P3-H1: GO`, `P3-H2: NO-GO`, `P3-H3: PARTIAL / CONDITIONAL GO`, `P3-H4: NO-GO`, `P3-H5: NO-GO`.
  - In Suite B1 (`P3-H4`), live Step-1/Step-2 Adam-vs-SGD off-support awakening replicates on both frozen models (`97.1%-100.0%` row-0 and `89.9%-95.2%` upstream under Adam vs `0.0%` / `0.1%-1.4%` SGD), but bounded `rho` compresses forgetting magnitudes to `0.001-0.006` nats where `Random Sparse` achieves parity (`0.84x` / `0.92x`).
  - In Suite B2 (`P3-H5`), every bounded `K = 8` SAE-span arm (including `9,230`-parameter `Dense MLP 9220` and `CAST`) hits a plasticity ceiling near `25.3%-26.1%` current-task Top-1 (`30%-48%` of `LoReFT-r4` / `O-LoRA-qv`), mapping a sharp safety-plasticity Pareto frontier between bounded on-manifold grafting and unrestricted adapter updates.

---

## 11. Quickstart, Installation & Reproduction CLI Commands

### 11.1 Installation & HuggingFace Access
`llm_efe_picbreeder` builds on the root `efe-picbreeder` package (no `triton`, `sae_lens`, or `transformer_lens` required):

```bash
# From the repository root (EFE_Picbreeder/):
pip install -e ".[dev]"
pip install -e "llm_efe_picbreeder[dev]"
```

Set `USE_TF=0` to skip unnecessary TensorFlow/oneDNN imports during pure-PyTorch runs (and if running without editable installs, set `PYTHONPATH=src:llm_efe_picbreeder/src` on POSIX or `$env:PYTHONPATH='src;llm_efe_picbreeder/src'` in PowerShell).

- **Ungated (Works Out-of-the-Box):** `openai-community/gpt2`, `EleutherAI/pythia-160m`, `jbloom/GPT2-Small-SAEs-Reformatted`, `google/gemma-scope-2-1b-pt`, `google/gemma-scope-2-270m-pt`, `google/gemma-scope-2b-pt-res`, and `chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40`.
- **Gated Base LLMs (Free License Acceptance Required via `huggingface-cli login`):** `google/gemma-3-270m`, `google/gemma-3-1b-pt`, and `google/gemma-2-2b`.

### 11.2 Hardware, RAM & Zen 5 CPU BF16 Benchmarks
Measured on a 12-core **AMD Ryzen 9 9900X** (AVX-512 BF16, pinned to **`6` physical threads / `1` interop thread per worker**, peak RSS **`< 12 GB`** RAM, `USE_TF=0`):

| Workload / Benchmark Suite | Configuration / Scale | Wall Time / Latency | Fidelity / Speedup |
| :--- | :--- | :---: | :--- |
| **Truncated 18L `Gemma-3-1B` KV-Cached BF16 (`B=48`)** | `L17 resid_post`, cached wrapper prefix | **`694.2 ms`** (vs `2,430.3 ms`) | **`3.50×`** speedup (`unit diff = 1.19e-07`) |
| **`PureTorchSAE` Column-Slice (`B=48, S=32`, BF16)** | `Gemma Scope 2 16k` (`M=128` / `M=256` vs full) | **`0.497 ms`** / **`0.673 ms`** (vs `30.1 ms`) | **`60.5×`** / **`44.7×`** (`FP32 diff = 0.00e+00`) |
| **Greedy Submodular `BatchBALD` (`B=48, M=12`)** | `float64` `1024`-RFF Woodbury downdates | **`1.371 ms`** | `12/12` unique clusters (vs `5/12` naive) |
| **Pre-Flight Sanity Gates** (`GPT-2` / `Gemma-3-1B`) | 4 gates + corpus whitening + SAE curation | `37.1 s` / `128.8 s` | `4/4` **GO** |
| **Track 1 Weight-Space UFR Showdown (5 Seeds)** | 3 teachers × 3 arms + 90 twins + forgetting | `2,218.2 s` (`37.0 min`) | `90/90` lossless ports (`≤ 1.82e-06`) |
| **Track 2 Observer Ablation (5 Seeds)** | 5 regimes × 150 gens (`180,000` evals) | `16,384.9 s` (`273.1 min`) | `582 s` / run (`Full Frozen BatchBALD`) |
| **Track 2 SAE Calibration & EoT Ablation (5 Seeds)** | 8 regimes × 150 gens (`252,000` evals) | `14,884.0 s` (`248.1 min`) | Live `3,216` hub & `1,442σ` traps verified |
| **Track 2A Deepity Cure + Phase 5 Audits (5 Seeds)** | 4 arms × `1,200` evals + ISTA/UFR/Cross-Family | `6,548.2 s` (`109.1 min`) | `91.2 min` evolution + `17.9 min` audits |
| **Track 3 Shared-Weight Neural Bridge (5 Seeds)** | `24,320` evals/arm/seed + 3 dense/LoRA twins | `507.1 s` (`8.5 min`) + `49.0 s` cache | `10/10` lossless ports (`≤ 5.07e-07`) |
| **Track 2B Executable AST-DAG + `Stitch` (5 Seeds)** | 4 arms × `2,176` evals + ISTA + Cross-Family | `4,856.6 s` (`80.9 min`) | Exact `4,352` `V=2` pass parity |
| **Horizon Scaling & Tier-2 `Gemma-2-2B` (5 Seeds)** | Exp A `3,600` evals + Exp B `2B` Matryoshka/JumpReLU | `7,268.4 s` (`121.1 min`) + `62.9 s` XF | Exact `V=2` parity on both Exp A & Exp B |

### 11.3 Reproduction CLI Commands (All Resumable)

```bash
# 1. Pre-Flight Sanity Gates (Tier 0A GPT-2 ungated, or Tier 1 Gemma-3-1B + save whitening_and_concepts.pt)
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase0_sanity.py --tier gpt2 --threads 6
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase0_sanity.py --tier gemma3_1b --save-artifacts --threads 6

# 2. Track 1 — Weight-Space FER->UFR Showdown (Gemma-3-1B + Gemma-2-2B Matryoshka + Z_17 x Z_17)
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase1_track1_ufr.py --config llm_efe_picbreeder/configs/tier1_gemma3_1b_track1.yaml

# 3. Track 2 Diagnostic Ablations — Epistemic Observer & SAE Calibration / Discrete EoT
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase2_observer_ablation.py --config llm_efe_picbreeder/configs/phase2_observer_ablation.yaml --resume
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase3_sae_eot_ablation.py --config llm_efe_picbreeder/configs/phase3_sae_eot_ablation.yaml --resume

# 4. Track 2A — 3-Part Deepity Cure, 5-Step ISTA, Compositional UFR & Cross-Family Transfer
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase3b_deepity_cure.py --config llm_efe_picbreeder/configs/phase3b_deepity_cure.yaml --resume

# 5. Track 3 — Shared-Weight Modular UFR Neural Concept Router Bridge
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase7_shared_bridge.py --config llm_efe_picbreeder/configs/phase7_shared_bridge.yaml --resume

# 6. Track 2B — Zero-Template Executable Program AST-DAG + Stitch Macros
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase6_track2b_dsl.py --config llm_efe_picbreeder/configs/phase6_track2b_dsl.yaml --resume

# 7. Horizon Scaling (3,600 Evals) & Tier-2 Gemma-2-2B Matryoshka vs. JumpReLU
USE_TF=0 python llm_efe_picbreeder/scripts/run_phase5b_tier2_and_horizon.py --config llm_efe_picbreeder/configs/phase5b_tier2_and_horizon.yaml --resume

# 8. Paper 3: Evolutionary UFR Adapter Grafting (Phase 0, Suite A, Suite B1/B2 on Gemma-3-1B & Gemma-2-2B)
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_phase0_sanity.py --num-threads 6 --seed 42
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_suite_a_gemma3.py --num-threads 6 --resume
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_suite_a_gemma2.py --outer-gens 16 --inner-gens 12 --inner-pop 44 --m-live 6 --baseline-steps 45 --rho-cap 0.10 --resume
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py --num-threads 6 --resume
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py --b1-steps 40 --b2-steps 24 --t0-lora-steps 120 --num-threads 6 --resume
```

### 11.4 Pytest Suite (`94` LLM Tests + `140` Visual Tests = `234` Tests)

```bash
# Run the complete 94-test LLM Latent-Space Picbreeder & Paper 3 Grafting suite (from repository root):
USE_TF=0 PYTHONPATH="src:llm_efe_picbreeder/src" pytest llm_efe_picbreeder/tests -v

# Run the combined 234-test repository suite (94 LLM + 140 visual EFE-Picbreeder tests):
USE_TF=0 PYTHONPATH="src:llm_efe_picbreeder/src" pytest tests llm_efe_picbreeder/tests
```

| Test Module | Tests | Coverage |
| :--- | :---: | :--- |
| [`tests/test_phase0.py`](tests/test_phase0.py) | `17` | `PureTorchSAE` guards/slicing, `FrozenWhiteningProjection`, `WhitenedBatchRffBlrObserver`, `DiscreteEoT`, `CuratedConceptBank` |
| [`tests/test_phase1_track1.py`](tests/test_phase1_track1.py) | `11` | `ConceptRoutingDAG`, lossless `LayerizedDAG`, behavioral-parity twins, `UFR+X` Adam/SGD awakening, `Z_17 × Z_17` |
| [`tests/test_track2_substrate.py`](tests/test_track2_substrate.py) | `17` | Disjoint `AtomicLexicon`, `ConceptDAG` invariants, deterministic realizer, `Stitch` lossless macros, random null |
| [`tests/test_track2_engine.py`](tests/test_track2_engine.py) | `17` | `SymmetricConceptArchive`, `CascadingExaptation`, exact `V=2` pass parity, ISTA, compositional UFR, cross-family probes |
| [`tests/test_track2a_deepity_cure.py`](tests/test_track2a_deepity_cure.py) | `7` | `SAEScrubber`, zero-leak `BaseLLMMutator`, tight `nu_hi=4.2` bandpass gate, unified 4-operator KV-cache parity |
| [`tests/test_track2b_dsl.py`](tests/test_track2b_dsl.py) | `9` | Zero-English `ProgramAST`, deterministic trace+grid executor, AST $\alpha$-renaming EoT, `Stitch` AST macros |
| [`tests/test_track3_shared_bridge.py`](tests/test_track3_shared_bridge.py) | `5` | Unified 8-output `LayerizedDAG`/`DifferentiableDAG`, `Q_reach`/`Q_func`, Rank-4 `LoRAAdapterLayer`, Prop. 6 & XOR |
| [`tests/test_p3_grafting.py`](tests/test_p3_grafting.py) | `11` | Paper 3 `CachedTailRunner` FP32 parity, `SmoothDeadzoneCap`, `NullAnchorGraftObserver`, causal atom curation, 6 baseline families, Suite A/B1/B2 zero-leakage & YAML checks |
| **Visual Companion (`../tests/`)** | **`140`** | Vectorized CPPN-NEAT, DINOv2/CLIP RFF-BLR, Kumar exact alignment, Phase 10–12C branching & cascading |
| **Combined Total** | **`234`** | Full end-to-end invariant & numerical parity verification |

---

## 12. Repository Layout

```text
llm_efe_picbreeder/
├── README.md                                 # Project overview, math, 5-seed scorecard, quickstart & CLI
├── GRAFTING_README.md                        # Paper 3 Evolutionary UFR Adapter Grafting guide, commands & 5-seed results
├── pyproject.toml                            # Package metadata & zero-triton dependencies
├── configs/                                  # Reproducible YAML configs for all experiments
│   ├── tier1_gemma3_1b_track1.yaml           # Track 1 weight-space FER->UFR showdown
│   ├── phase2_observer_ablation.yaml         # Track 2 5-regime epistemic observer ablation
│   ├── phase3_sae_eot_ablation.yaml          # Track 2 8-regime SAE calibration & discrete EoT ablation
│   ├── phase3b_deepity_cure.yaml             # Track 2A 3-part Deepity cure, ISTA, UFR & cross-family audits
│   ├── phase5b_tier2_and_horizon.yaml        # 3,600-eval horizon scaling & Tier-2 Gemma-2-2B Matryoshka vs JumpReLU
│   ├── phase6_track2b_dsl.yaml               # Track 2B zero-template executable Program AST-DAG
│   ├── phase7_shared_bridge.yaml             # Track 3 unified 8-output shared-weight neural router bridge
│   ├── p3_phase0_sanity.yaml                 # Paper 3 Phase 0 pre-flight parity & K=8 causal atom curation
│   ├── p3_gemma3_1b_full.yaml                # Paper 3 Tier-1 Gemma-3-1B (L17) Suite A & B1/B2 specification
│   └── p3_gemma2_2b_full.yaml                # Paper 3 Tier-2 Gemma-2-2B (L20) Suite A & B1/B2 specification
├── src/llm_efe_picbreeder/
│   ├── teacher/                              # PureTorchSAE, truncated KV LLM encoder, whitening, curator, discrete EoT
│   ├── observer/                             # Frozen-whitened greedy submodular BatchBALD & baseline observers
│   ├── engine/                               # Symmetric multi-niche branching archive & closed-loop cascading exaptation
│   ├── diagnostics/                          # Lossless LayerizedDAG, UFR+X suite, compositional UFR, diversity metrics
│   ├── grafting/                             # Paper 3 (7 modules): tail_runner, atom_curator, sae_span_graft, null_anchor_efe, baselines_graft, benchmark_suites
│   └── substrates/
│       ├── track1_circuit/                   # Track 1 weight-space concept-routing DAG & Z_17 x Z_17 companion
│       ├── track2_concept_dag/               # Track 2 disjoint lexicon, ConceptDAG, realizer & Stitch macros
│       ├── track2_llm_mutator/               # Track 2A SAE scrubber & zero-RLHF Gemma-3-270M semantic mutator
│       ├── track2b_dsl/                      # Track 2B zero-English executable ProgramAST, executor & alpha-EoT
│       └── track3_shared_bridge/             # Track 3 unified 8-output shared-weight concept router & Rank-4 LoRA
├── scripts/                                  # Resumable CLI runners (Paper 2 Phases 0-7 & Paper 3 Phase 0 / Suite A / Suite B)
├── tests/                                    # 94 unit & parity tests across all modules (including 11 Paper 3 grafting tests)
└── outputs/                                  # Raw summary.json, summary.csv, blind_gen_audit.json, reports & figures
```

---

## 13. Citation & License

If you build on `llm_efe_picbreeder` or the companion visual [`EFE-Picbreeder`](../README.md) framework, please cite [`CITATION.cff`](../CITATION.cff):

```bibtex
@software{efe_picbreeder_2026,
  author  = {Dennis, Robert C.},
  title   = {EFE-Picbreeder: Expected Free Energy (BALD)-Driven Automated Picbreeder},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/cdenn016/PicBreeder_EFE},
  license = {MIT}
}
```

Released under the **MIT License** — see [`LICENSE`](../LICENSE) for details.
