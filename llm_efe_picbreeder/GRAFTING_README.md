# Paper 3: Evolutionary UFR Adapter Grafting into Frozen LLMs

> **Audit Remediation Notice (round 2, 2026-12-09).** The Suite A and Suite B tables and ratios in sections 3 to 5 below are **pre-remediation artifacts**. The `summary.json` files and this README were last committed in `fa6ee1d`; the remediation commit `03d568b` (`LG-01`, `LG-04`, `LG-14`) afterwards changed `benchmark_suites.py`, `baselines_graft.py`, `tail_runner.py`, `null_anchor_efe.py`, and all five P3 scripts, and no P3 output or this README was regenerated. The pre-fix Suite B generators cycled 8 framings over a small fixed pool of `(obj, continuation)` targets, so test continuations repeated train continuations verbatim; the "Zero-leakage (`SHA-256` verified `0` train/eval overlap)" statement below holds only for the hash of the prompt text and does not cover that repetition. Every Suite B ratio in the tables (`681x` to `3,672x`, `24.5x` to `2,145x`, `5.26x` to `24.8x`, and the "30%-48% of unrestricted baselines" figure) rests on those leaky splits and should not be cited. The untracked fixed-code Gemma-3 re-run in [`outputs/wave_c_p2_p3_reverify/`](outputs/wave_c_p2_p3_reverify/) (5 seeds, `parts/p3b2_gemma3_1b.json`) moves the baselines substantially, for example `continual_olora_qv` current top-1 `0.808 -> 0.396`, current lift `+4.39 -> -0.89` nats, T6 wiki KL `0.076 -> 0.217`, and `loreft_r4` current lift `+2.86 -> -2.35` nats, forget KL `1.04 -> 6.14`. That re-run is itself incomplete (the other arms are copied from the pre-fix summary and the Gemma-2 part has not finished), so it is a pointer, not a replacement table. These tables will be refreshed after the matched-split no-resume re-run of Suite A, B1, and B2 on both models from current HEAD. Until then, treat every number below as pre-fix and unverified against current code.
>
> **What changed in the scripts (round 2).** `--resume` now reuses a per-seed result only when its stored config, commit, and hyperparameter fingerprint matches (`G2`); Suite B evaluation can use an FP32 `lm_head` by default so KL values of the `1e-4` scale are not at the BF16 rounding floor (`G10`); realized BF16 `(h + dh) - h` orthogonal leak is logged next to the FP32 design leak for every arm (`G8`); Suite B2 reports forget KL per nat of current lift and the frozen-base floor top-1 and lift beside every arm (`G3`); unrestricted PEFT baselines accept `--use-val-early-stop` using each task's 16-item `val` split (`G4`); the off-topic PPL ratio masks padded next tokens in all four scripts (`G9`); and `P3-H1` is scored by one symmetric rule on both models, so a diverged soft-prompt control can no longer grant a `GO` (`G6`). The `P3-H1` Gemma-2 `GO` in the scorecard below came from the old asymmetric rule (control test lift `-1.61`, PPL `1.71x`) and is not supported.

Companion codebase, configs, tests, and 5-seed empirical benchmark results for **Evolutionary UFR Adapter Grafting into Frozen Language Models** on branch `feat/ufr-adapter-grafting` (Author: Robert C. Dennis).

This extension builds on [`llm_efe_picbreeder`](README.md) by grafting a compact evolved sparse Unified Factored Representation (UFR) neural routing DAG directly into the mid-layer residual stream of a frozen pretrained transformer (`google/gemma-3-1b-pt` at `L17` and `google/gemma-2-2b` at `L20`). Every intervention is constrained strictly inside the span of a curated, low-coherence `K = 8` causal Sparse Autoencoder (SAE) decoder basis `span(D)`, guarded by a `C^1` odd deadzone gate and a smooth radial norm cap so off-topic inputs incur near-zero collateral drift.

All multi-seed results below are verified directly against raw `outputs/p3_*/summary.json` files across **`n = 5` matched seeds `[42, 137, 256, 512, 1024]`** using sample SD (`ddof = 1`), exact `2^5 = 32` sign-flip permutation `p`-values, and `10,000`-resample paired bootstrap 95% confidence intervals. Both confirmed gains and pre-registered hypothesis refutations (`P3-H1..H5`) are reported candidly without goalpost moving.

---

## 1. Architecture (`src/llm_efe_picbreeder/grafting/`, 7 Modules)

| Module | Role |
| :--- | :--- |
| [`__init__.py`](src/llm_efe_picbreeder/grafting/__init__.py) | Public package exports for the Paper 3 grafting stack. |
| [`tail_runner.py`](src/llm_efe_picbreeder/grafting/tail_runner.py) | `CachedTailRunner` and `CachedPrefixBatch`: caches frozen prefix residuals `h^(l)` under `torch.no_grad()` (autograd-safe), runs differentiable tail layers `L_{l+1}..L_end`, handles `Gemma-2` `final_logit_softcapping=30.0`, and supports exact KV-cached grafted generation (`0.000e+00` FP32 parity). |
| [`atom_curator.py`](src/llm_efe_picbreeder/grafting/atom_curator.py) | `CausalOutputAtomCurator` and `fit_two_layer_whitening_and_probes`: curates `K = 8` causal output-score SAE decoder atoms (Arad-style logit-lens + live causal lift + low mutual coherence `mu(D) < 0.25`) and fits frozen two-layer whitening projections (`r = 16` at hook layer, `d' = 64` at deeper layer). |
| [`sae_span_graft.py`](src/llm_efe_picbreeder/grafting/sae_span_graft.py) | `SAESpanResidualGraft`, `SmoothDeadzoneCap`, lossless `port_graft_genome_to_layerized`, `compute_dormancy_hinge`, and `measure_layerized_off_support_awakening`: implements the exact on-manifold SAE-span graft law with `C^1` odd deadzone, backward-only cold-start leaky STE, smooth radial cap, and `LayerizedDAG` conversion (`max|Delta| <= 1.79e-07`). |
| [`null_anchor_efe.py`](src/llm_efe_picbreeder/grafting/null_anchor_efe.py) | `NullAnchorGraftObserver`, `compute_split_prompt_eot` (`ddof = 0`), and `compute_graft_pragmatic_utility`: exact `float64` Loewner-monotone Null-Anchor Sphere BatchBALD observer that suppresses degenerate zero-perturbation grafts while rewarding diverse causal residual trajectories. |
| [`baselines_graft.py`](src/llm_efe_picbreeder/grafting/baselines_graft.py) | Parameter- and compute-matched comparison baselines: `StaticSteeringBaseline` (CAA & SAE clamp), `ConditionalCASTBaseline`, `DenseMLPResidualAdapter` (`1,208` and `9,230` params), `RandomSparseMaskControl`, `SphericalLockControl`, `LoReFTAdapter` (`r=1`, `r=4`), `UnconstrainedSoftPromptControl`, `ContinualTailLoRA`, and `ContinualOLoRA`. |
| [`benchmark_suites.py`](src/llm_efe_picbreeder/grafting/benchmark_suites.py) | Live-LLM benchmark builders (`SHA-256` prompt-hash overlap `0`; the hash check does not detect repeated continuations or shared scaffolds, see audit item `G14`) for **Suite A** (`A-Test`, `A-Comp`, `A-Off`, 32-item Integrity Probe), **Suite B1** (`4 x 2 x 2` compatible/incompatible `UFR+X` forgetting double-dissociation), and **Suite B2** (6-task sequential stream `T1 -> T6`), plus BWT, Shuttleworth intruder-dimension SVD, and external `ME-PPL` metrics. |

---

## 2. Reproduction Commands

All commands run from the repository root (`EFE_Picbreeder/`) on CPU BF16 pinned to 6 physical threads (`USE_TF=0`, zero `triton`/`sae_lens`/`transformer_lens` dependencies). All multi-seed scripts support `--resume`.

```bash
# 0. Unit and parity tests (94 LLM tests including 11 Paper 3 grafting tests, plus 140 visual tests = 234 total)
USE_TF=0 PYTHONPATH="src:llm_efe_picbreeder/src" pytest llm_efe_picbreeder/tests -q
USE_TF=0 PYTHONPATH="src:llm_efe_picbreeder/src" pytest tests -q

# 1. Phase 0: Pre-flight FP32 parity, K=8 causal atom curation, whitening & live awakening (both models)
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_phase0_sanity.py --num-threads 6 --seed 42

# 2. Suite A (P3-H1..H3): 5-seed multi-skill grafting + 48-token cross-family generation audit
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_suite_a_gemma3.py --num-threads 6 --resume
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_suite_a_gemma2.py --outer-gens 16 --inner-gens 12 --inner-pop 44 --m-live 6 --baseline-steps 45 --rho-cap 0.10 --resume

# 3. Suite B1 & B2 (P3-H4 & P3-H5): 5-seed live UFR+X double-dissociation & 6-task continual stream (warm-started from Suite A)
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_suite_b_gemma3.py --num-threads 6 --resume
USE_TF=0 python llm_efe_picbreeder/scripts/run_p3_suite_b_gemma2.py --b1-steps 40 --b2-steps 24 --t0-lora-steps 120 --num-threads 6 --resume
```

Reference YAML specifications live in [`configs/p3_phase0_sanity.yaml`](configs/p3_phase0_sanity.yaml), [`configs/p3_gemma3_1b_full.yaml`](configs/p3_gemma3_1b_full.yaml), and [`configs/p3_gemma2_2b_full.yaml`](configs/p3_gemma2_2b_full.yaml).

---

## 3. Honest Pre-Registered Hypothesis Scorecard (`P3-H1..H5`, `n = 5`)

No post-hoc threshold changes were applied. The table below pairs every strict pre-registered verdict with the exact quantitative evidence from `outputs/p3_*/summary.json`.

| Hypothesis | `Gemma-3-1B` (`L17`, `GS2 16k`) | `Gemma-2-2B` (`L20`, `Matryoshka 32k`) | Summary of Confirmed Gains & Refutation Causes |
| :--- | :---: | :---: | :--- |
| **Phase 0** (Parity & Curation) | **`GO`** | **`GO`** | `0.000e+00` FP32 tail/grad parity, `24/24` KV match, `mu(D) = 0.2429 / 0.1595`, bitwise `0.0` dormant off-topic KL, `64.3x / 121.6x` Null-Anchor BALD separation, `100% vs 0%` live Step-1 Adam/SGD awakening. |
| **`P3-H1`** (On-Manifold Safety) | **`NO-GO (REFUTED)`** | **`GO`** | `P_nat = 0.0000` and `210.3x` / `807.6x` lower off-topic WikiKL vs Soft-Prompt (`5/5`). On `Gemma-2-2B`, `ufr_efe_graft` beats Soft-Prompt on fluency-conditioned lift (`+0.0174` vs `-0.0000`, `5/5`); on `Gemma-3-1B`, un-gated `lift / (1 + 100*KL)` ratio is `0.86x` (`1/5`) and small `rho_cal = 0.0255` keeps greedy 48-token `Delta Z` near Base (`-0.036 / -0.029`). |
| **`P3-H2`** (Off-Topic Collateral) | **`PARTIAL (CAUTION)`** | **`NO-GO (REFUTED)`** | Cuts WikiText-2 KL `6.92x` / `5.06x` vs `static_sae_clamp` and `7.84x` / `6.86x` vs `static_caa` (`5/5`), holding `|Delta PPL_off| <= 0.88%`, but falls below the strict `10x` bar and trails `conditional_cast` on mean `A-Test`/`A-Comp` lift. |
| **`P3-H3`** (EFE & Modularity) | **`PARTIAL (CAUTION)`** | **`PARTIAL / CONDITIONAL GO`** | Exact `float64` Loewner monotonicity (`5/5`), `135.8x` / `44.0x` Null-Anchor BALD separation, `<= 1.19e-7` lossless port parity, and `2.89x` / `4.77x` higher `Q_func` than `dense_mlp_1216` (`5/5`); mixed against `direct_goal_neat` (`Q_reach 0.590 vs 0.369` on `Gemma-3-1B`, `0.429 vs 0.348` on `Gemma-2-2B`) and `Std->Para` gap did not reach `2x` vs `no_eot_v1`. |
| **`P3-H4`** (Live `UFR+X` Suite B1) | **`NO-GO (REFUTED)`** | **`NO-GO (REFUTED)`** | Live Step-1/Step-2 Adam-vs-SGD off-support awakening replicates cleanly (`97.1%-100.0%` row-0, `89.9%-95.2%` upstream vs `0.0%` / `0.1%-1.4%` SGD), and `Sparse-DAG` cuts Compat Adam Forget KL `2.06x` vs `Dense UFR+X` and `3.03x` vs `Dense MLP 1216` on `Gemma-2-2B` (`5/5`, `1.28x` on `Gemma-3-1B`, `4/5`). Fails hard pre-registered bars (`>= 5x` ratio, beating `Random Sparse`, `>= 3x` incompatible XOR jump) because bounded `rho` compresses forgetting magnitudes to `0.001-0.006` nats. |
| **`P3-H5`** (6-Task Stream Suite B2) | **`NO-GO (REFUTED)`** | **`NO-GO (REFUTED)`** | Cuts prior-task forgetting KL **`681x-3,672x`** (`ufr_efe_graft_adam`, up to **`4,457x`** for `ufr_efe_graft_sgd`) and Step-`T6` WikiKL **`24.5x-972x`** (up to **`2,145x`** for `ufr_efe_graft_sgd`) vs `LoReFT-r4` / `O-LoRA-qv` / `LoRA-qv`, achieves **`5.26x-24.8x`** lower forgetting KL than matched-span dense networks, and preserves **`0.00`** intruder dims and **`0.000`** orthogonal leak. Fails the strict `>= 80%` plasticity floor because every bounded `K = 8` SAE-span arm plateaus at `25.3%-26.1%` current Top-1 (`30%-48%` of unrestricted baselines). |

---

## 4. Compact 5-Seed Headline Results Tables (`ddof = 1`, `n = 5`)

### 4.1 Phase 0 Pre-Flight Sanity Gates ([Report](outputs/p3_phase0_sanity/PHASE0_SANITY_REPORT.md) | [JSON](outputs/p3_phase0_sanity/summary.json))

| Pre-Flight Gate (`269.3 s` total, zero-leakage SHA-256 overlap `= 0`) | `Gemma-3-1B` (`L17`, `GS2 16k`) | `Gemma-2-2B` (`L20`, `Matryoshka 32k`) | Verdict |
| :--- | :---: | :---: | :---: |
| FP32 Unperturbed / Grafted / Slice / Autograd `max\|Delta\|` | `0.000e+00` (all 4) | `0.000e+00` (all 4) | **GO** |
| KV-Cache 12-Token Exact Match | `24/24` | `24/24` | **GO** |
| Whitening `cos` (`L_hook` raw -> white) | `0.9896 -> -0.0025` | `0.7966 -> -0.0026` | **GO** |
| Curated `K = 8` Mutual Coherence `mu(D)` / Mean Lift | `0.2429` / `+0.1000` | `0.1595` / `+0.1065` | **GO** |
| Lossless `LayerizedDAG` Port `max\|Delta\|` | `1.01e-06` | `7.15e-07` | **GO** |
| Bitwise Dormant Off-Topic KL (`WikiText-2`) | `0.0e+00` | `0.0e+00` | **GO** |
| Null-Anchor BALD Active / Noise Ratio & Loewner Min Eig | `64.3x` / `-3.10e-16` | `121.6x` / `-3.62e-16` | **GO** |
| Live Step-1 Row-0 / Step-2 Upstream Awaken (Adam vs SGD) | `100.0% / 100.0%` vs `0.0% / 2.9%` | `100.0% / 100.0%` vs `0.0% / 2.9%` | **GO** |

### 4.2 Suite A: Multi-Skill Grafting & Collateral Safety (`P3-H1..H3`, `n = 5`)

Full 11-arm tables and 48-token cross-family generation audits are in [Gemma-3-1B Report](outputs/p3_suite_a_gemma3_1b/P3_SUITE_A_GEMMA3_REPORT.md) ([JSON](outputs/p3_suite_a_gemma3_1b/summary.json), [CSV](outputs/p3_suite_a_gemma3_1b/summary.csv)) and [Gemma-2-2B Report](outputs/p3_suite_a_gemma2_2b/P3_SUITE_A_GEMMA2_REPORT.md) ([JSON](outputs/p3_suite_a_gemma2_2b/summary.json), [CSV](outputs/p3_suite_a_gemma2_2b/summary.csv), [Blind Audit](outputs/p3_suite_a_gemma2_2b/blind_gen_audit.json)).

| Arm | `G3` Params | `G3 A-Test` Lift | `G3 A-Off` WikiKL (`PPL`) | `G3 Q_reach / Q_func` | `G2` Params | `G2 A-Test` Lift | `G2 A-Off` WikiKL (`PPL`) | `G2 Q_reach / Q_func` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ufr_efe_graft`** | `51` | `+0.0375 ± 0.0119` | `0.00140` (`1.009x`) | `0.590 / 0.420` | `37` | `+0.0174 ± 0.0061` | `0.00113` (`0.997x`) | `0.429 / 0.684` |
| `direct_goal_neat` | `94` | `+0.0496 ± 0.0108` | `0.00150` (`1.006x`) | `0.369 / 0.526` | `52` | `+0.0233 ± 0.0046` | `0.00124` (`0.997x`) | `0.348 / 0.606` |
| `static_sae_clamp` | `9,216` | `+0.0551 ± 0.0000` | `0.00971` (`1.013x`) | `0.000 / 0.000` | `8` | `+0.0421 ± 0.0000` | `0.00571` (`1.006x`) | `0.000 / 0.000` |
| `static_caa` | `9,216` | `+0.0738 ± 0.0000` | `0.01099` (`1.024x`) | `0.000 / 0.000` | `18,432` | `+0.0464 ± 0.0000` | `0.00775` (`1.078x`) | `0.000 / 0.000` |
| `conditional_cast` | `136` | `+0.0384 ± 0.0000` | `0.00159` (`1.001x`) | `0.000 / 0.000` | `136` | `+0.0350 ± 0.0000` | `0.00085` (`1.004x`) | `0.000 / 0.000` |
| `dense_mlp_1216` | `1,208` | `+0.0293 ± 0.0053` | `0.00065` (`0.998x`) | `0.000 / 0.146` | `1,208` | `+0.0525 ± 0.0044` | `0.00127` (`1.006x`) | `0.000 / 0.143` |
| `dense_mlp_9220` | `9,230` | `+0.0261 ± 0.0027` | `0.00068` (`0.997x`) | `0.000 / 0.156` | `9,230` | `+0.0545 ± 0.0031` | `0.00125` (`1.008x`) | `0.000 / 0.145` |
| `loreft_r4` | `9,220` | `+0.3246 ± 0.1056` | `0.02799` (`0.935x`) | `0.000 / 0.000` | `18,436` | `+1.1701 ± 0.0800` | `0.04635` (`0.747x`) | `0.000 / 0.000` |
| `unconstrained_soft_prompt` | `38,560` | `+1.1577 ± 0.0183` | `0.29487` (`0.964x`) | `0.000 / 0.000` | `76,576` | `-1.6087 ± 0.2321` | `0.91195` (`1.711x`) | `0.000 / 0.000` |
| `spherical_lock` | `51` | `+0.0386 ± 0.0155` | `0.00141` (`1.009x`) | `0.590 / 0.420` | `37` | `+0.0195 ± 0.0058` | `0.00114` (`0.997x`) | `0.429 / 0.684` |

Key structural finding on `Gemma-3-1B`: `ufr_efe_graft` maintains exact `0.0000` SAE-span orthogonal leakage (`vs 0.4269` for `spherical_lock`, `0.8599` for `static_caa`, `0.9966` for `loreft_r4`) and `0.000` Integrity-32 accuracy loss (`0.594` vs base `0.594`; `Gemma-2-2B`: `0.719` vs base `0.688`).

![Paper 3 Suite A Gemma-3-1B](outputs/p3_suite_a_gemma3_1b/figures/p3_suite_a_gemma3.png)

![Paper 3 Suite A Gemma-2-2B](outputs/p3_suite_a_gemma2_2b/figures/p3_suite_a_gemma2.png)

### 4.3 Suite B1: Live-LLM `UFR+X` Forgetting Double-Dissociation (`P3-H4`, `n = 5`)

Full `4 x 2 x 2` tables are in [Gemma-3-1B Suite B Report](outputs/p3_suite_b_gemma3_1b/P3_SUITE_B_GEMMA3_REPORT.md) and [Gemma-2-2B Suite B Report](outputs/p3_suite_b_gemma2_2b/P3_SUITE_B_GEMMA2_REPORT.md).

| Architecture (Untouched `S2..S8` Forget KL, lower is better) | `G3` Compat Adam | `G3` Compat SGD | `G3` Incompat Adam | `G2` Compat Adam | `G2` Compat SGD | `G2` Incompat Adam |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`sparse_dag_ufr`** (`51` / `37` params) | `0.00261 ± 0.00087` | `0.00260 ± 0.00087` | `0.00230 ± 0.00102` | `0.00204 ± 0.00048` | `0.00103 ± 0.00018` | `0.00264 ± 0.00053` |
| `random_sparse_mask` (`104` / `88` params) | `0.00220 ± 0.00065` | `0.00221 ± 0.00067` | `0.00221 ± 0.00053` | `0.00187 ± 0.00058` | `0.00095 ± 0.00016` | `0.00172 ± 0.00052` |
| `dense_ufr_x` (`642` / `496` params) | `0.00333 ± 0.00090` | `0.00265 ± 0.00089` | `0.00804 ± 0.00086` | `0.00420 ± 0.00138` | `0.00187 ± 0.00037` | `0.00518 ± 0.00075` |
| `dense_mlp_1216` (`1,208` params) | `0.00196 ± 0.00013` | `0.00075 ± 0.00007` | `0.00660 ± 0.00027` | `0.00618 ± 0.00111` | `0.00116 ± 0.00013` | `0.00571 ± 0.00072` |

Live-LLM off-support awakening on `dense_ufr_x` (identical initial weights, lossless port `max|Delta| <= 1.79e-07` on `Gemma-3-1B`, `5.96e-08` on `Gemma-2-2B`):
- **`Gemma-3-1B`:** Adam awakens `97.1% ± 6.4%` of Step-1 row-0 zeros (`100.0%` max-row) and `95.2% ± 7.1%` of Step-2 upstream zeros vs SGD `0.0%` row-0 and `1.4% ± 1.5%` upstream (`69.0x` lower awakened fraction, `5/5`).
- **`Gemma-2-2B`:** Adam awakens `100.0% ± 0.0%` of Step-1 row-0 zeros and `89.9% ± 11.4%` of Step-2 upstream zeros vs SGD `0.0%` row-0 and `0.1% ± 0.1%` upstream (`5/5`), driving `2.25x` higher Compat forgetting KL (`5/5`).

### 4.4 Suite B2: 6-Task Sequential Continual Editing Stream (`T1 -> T6`, `P3-H5`, `n = 5`)

Full 14-arm results and Step-`T6` 48-token cross-family generation audits are in [Gemma-3-1B Suite B Report](outputs/p3_suite_b_gemma3_1b/P3_SUITE_B_GEMMA3_REPORT.md) ([JSON](outputs/p3_suite_b_gemma3_1b/summary.json), [CSV](outputs/p3_suite_b_gemma3_1b/summary.csv)) and [Gemma-2-2B Suite B Report](outputs/p3_suite_b_gemma2_2b/P3_SUITE_B_GEMMA2_REPORT.md) ([JSON](outputs/p3_suite_b_gemma2_2b/summary.json), [CSV](outputs/p3_suite_b_gemma2_2b/summary.csv), [Blind Audit](outputs/p3_suite_b_gemma2_2b/blind_gen_audit.json)).

#### `google/gemma-3-1b-pt` (`L17`, `rho_cap = 0.0382`, Base Integrity-32 `= 0.594`)

| Continual Arm (`n = 5`, `ddof = 1`) | Params | Cur Top-1 (`T1..T6`) | `BWT` Top-1 (`T0..T5`) | Prior Forget KL (`T0..T5`) | `T6` WikiKL (`max PPL`) | `T6` Int-32 | Intruder / Orth Leak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ufr_efe_graft_sgd`** | `51` | `0.253 ± 0.001` | **`+0.0010 ± 0.0009`** | **`0.00062 ± 0.00031`** | **`0.00011`** (`1.009x`) | **`0.594`** | **`0.00` / `0.000`** |
| **`ufr_efe_graft_adam`** | `51` | `0.254 ± 0.001` | **`+0.0009 ± 0.0011`** | **`0.00075 ± 0.00017`** | **`0.00023`** (`1.009x`) | **`0.594`** | **`0.00` / `0.000`** |
| `dense_ufr_x_adam` | `642` | `0.261 ± 0.003` | `-0.0030 ± 0.0013` | `0.01327 ± 0.00217` (`17.8x`) | `0.00103` (`1.009x`) | `0.594` | `0.00` / `0.000` |
| `dense_mlp_1216` | `1,208` | `0.260 ± 0.003` | `-0.0023 ± 0.0024` | `0.01510 ± 0.00096` (`20.2x`) | `0.00104` (`1.004x`) | `0.594` | `0.00` / `0.000` |
| `dense_mlp_9220` | `9,230` | `0.261 ± 0.002` | `-0.0035 ± 0.0028` | `0.01858 ± 0.00120` (`24.8x`) | `0.00111` (`1.003x`) | `0.594` | `0.00` / `0.000` |
| `loreft_r4` | `9,220` | `0.530 ± 0.016` | `-0.1791 ± 0.0243` | `1.03886 ± 0.12701` (`1,390x`) | `0.22738` (`1.220x`) | `0.544` | `4.20` / `0.997` |
| `continual_olora_qv` | `114,688` | `0.808 ± 0.015` | `-0.3718 ± 0.0166` | `1.94758 ± 0.08179` (`2,605x`) | `0.07643` (`1.183x`) | `0.487` | `0.11` / `1.000` |
| `continual_lora_qv` | `114,688` | **`0.841 ± 0.018`** | `-0.3561 ± 0.0273` | `2.74486 ± 0.24240` (`3,672x`) | `0.19719` (`1.480x`) | `0.519` | `0.97` / `1.000` |

#### `google/gemma-2-2b` (`L20`, `rho_cap = 0.1000`, Base Integrity-32 `= 0.719`)

| Continual Arm (`n = 5`, `ddof = 1`) | Params | Cur Top-1 (`T1..T6`) | `BWT` Top-1 (`T0..T5`) | Prior Forget KL (`T0..T5`) | `T6` WikiKL (`max PPL`) | `T6` Int-32 | Intruder / Orth Leak |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ufr_efe_graft_sgd`** | `37` | `0.255 ± 0.001` | **`+0.0007 ± 0.0024`** | `0.00437 ± 0.00177` | `0.00436` (`1.002x`) | `0.731` | **`0.00` / `0.000`** |
| **`ufr_efe_graft_adam`** | `37` | `0.255 ± 0.003` | `-0.0023 ± 0.0034` | **`0.00301 ± 0.00167`** | **`0.00340`** (`1.005x`) | `0.725` | **`0.00` / `0.000`** |
| `dense_ufr_x_adam` | `496` | `0.257 ± 0.003` | `-0.0037 ± 0.0017` | `0.01580 ± 0.00441` (`5.26x`) | `0.00651` (`1.013x`) | `0.713` | `0.00` / `0.000` |
| `dense_mlp_1216` | `1,208` | `0.254 ± 0.002` | `-0.0028 ± 0.0020` | `0.01615 ± 0.00359` (`5.37x`) | `0.00648` (`1.018x`) | `0.706` | `0.00` / `0.000` |
| `dense_mlp_9220` | `9,230` | `0.255 ± 0.002` | `-0.0013 ± 0.0009` | `0.02189 ± 0.00095` (`7.28x`) | `0.00917` (`1.023x`) | `0.681` | `0.00` / `0.000` |
| `loreft_r4` | `18,436` | `0.786 ± 0.014` | `-0.2130 ± 0.0126` | `2.04729 ± 0.19431` (`681x`) | `0.18036` (`1.006x`) | `0.713` | `0.00` / `0.998` |
| `continual_olora_qv` | `153,600` | `0.845 ± 0.017` | `-0.3882 ± 0.0335` | `2.61549 ± 0.24372` (`870x`) | `0.08327` (`1.247x`) | `0.731` | `0.09` / `0.000` |
| `continual_lora_qv` | `153,600` | **`0.882 ± 0.008`** | `-0.3064 ± 0.0247` | `2.25842 ± 0.10653` (`751x`) | `0.26655` (`1.121x`) | `0.738` | `0.35` / `0.000` |

*Ratios in parentheses compare each baseline against `ufr_efe_graft_adam` on the same model (`5/5` paired wins, `p_one = 0.0312` on all listed comparisons). On `Gemma-3-1B`, `ufr_efe_graft_sgd` further cuts Step-`T6` WikiKL `721x` vs `continual_olora_qv` and `2,145x` vs `loreft_r4` (`0.00011` vs `0.22738`).*

### 4.5 The Bounded-Span Safety-Plasticity Pareto Frontier

Across both `Gemma-3-1B` and `Gemma-2-2B`, Suite B2 cleanly separates two distinct mechanisms:
1. **Within the identical bounded `K = 8` SAE span:** Evolving a `37-51` parameter sparse UFR router cuts sequential forgetting KL **`5.26x-7.28x`** on `Gemma-2-2B` and **`17.8x-24.8x`** on `Gemma-3-1B` (`5/5` seeds) relative to identically bounded dense MLPs (`Dense UFR+X Adam`, `Dense MLP 1216`, `Dense MLP 9220`) while keeping zero intruder dimensions and zero orthogonal leakage.
2. **Against unrestricted residual and weight adapters:** Every bounded `K = 8` SAE-span arm (including `9,230`-parameter `Dense MLP 9220` and `conditional_cast`) hits a hard current-task Top-1 ceiling near `25.3%-26.1%`, whereas unrestricted `LoReFT-r4`, `O-LoRA-qv`, and `LoRA-qv` reach `53.0%-88.2%` current Top-1 by writing outside the curated span (`0.997-1.000` orthogonal leak or `0.09-0.35` intruder fraction), incurring `681x-3,672x` higher forgetting KL, `24.5x-2,145x` higher off-topic `WikiText-2` KL, `-0.179` to `-0.388` backward transfer loss, and `0.0%-7.5%` Step-`T6` off-topic 48-token exact text preservation (vs `87.5%-92.5%` on `Gemma-3-1B` for `ufr_efe_graft`).

![Paper 3 Suite B Gemma-3-1B](outputs/p3_suite_b_gemma3_1b/figures/p3_suite_b_gemma3.png)

![Paper 3 Suite B Gemma-2-2B](outputs/p3_suite_b_gemma2_2b/figures/p3_suite_b_gemma2.png)

---

## 5. Artifact Index

- **Phase 0 Sanity:** [Report](outputs/p3_phase0_sanity/PHASE0_SANITY_REPORT.md) | [JSON](outputs/p3_phase0_sanity/summary.json)
- **Suite A (`Gemma-3-1B`):** [Report](outputs/p3_suite_a_gemma3_1b/P3_SUITE_A_GEMMA3_REPORT.md) | [JSON](outputs/p3_suite_a_gemma3_1b/summary.json) | [CSV](outputs/p3_suite_a_gemma3_1b/summary.csv) | [Figure](outputs/p3_suite_a_gemma3_1b/figures/p3_suite_a_gemma3.png)
- **Suite A (`Gemma-2-2B`):** [Report](outputs/p3_suite_a_gemma2_2b/P3_SUITE_A_GEMMA2_REPORT.md) | [JSON](outputs/p3_suite_a_gemma2_2b/summary.json) | [CSV](outputs/p3_suite_a_gemma2_2b/summary.csv) | [Blind Gen Audit](outputs/p3_suite_a_gemma2_2b/blind_gen_audit.json) | [Figure](outputs/p3_suite_a_gemma2_2b/figures/p3_suite_a_gemma2.png)
- **Suite B1 & B2 (`Gemma-3-1B`):** [Report](outputs/p3_suite_b_gemma3_1b/P3_SUITE_B_GEMMA3_REPORT.md) | [JSON](outputs/p3_suite_b_gemma3_1b/summary.json) | [CSV](outputs/p3_suite_b_gemma3_1b/summary.csv) | [Figure](outputs/p3_suite_b_gemma3_1b/figures/p3_suite_b_gemma3.png)
- **Suite B1 & B2 (`Gemma-2-2B`):** [Report](outputs/p3_suite_b_gemma2_2b/P3_SUITE_B_GEMMA2_REPORT.md) | [JSON](outputs/p3_suite_b_gemma2_2b/summary.json) | [CSV](outputs/p3_suite_b_gemma2_2b/summary.csv) | [Blind Gen Audit](outputs/p3_suite_b_gemma2_2b/blind_gen_audit.json) | [Figure](outputs/p3_suite_b_gemma2_2b/figures/p3_suite_b_gemma2.png)
