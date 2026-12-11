# Phase 0 Pre-Flight Sanity & Benchmark Report (`llm_efe_picbreeder`)

- **Generated (UTC):** `2026-12-10T03:12:44Z`
- **Reference Corpus:** `Salesforce/wikitext:wikitext-2-raw-v1 (cached)` (`N_ref=1024`, `N_val=512`)
- **CPU Threads Pinned:** `6` (`USE_TF=0`, Zen 5 BF16 for throughput, FP32 for exact parity)
- **Total Wall Time:** `40.09 s`
- **Summary JSON:** `llm_efe_picbreeder/outputs/phase0_sanity/summary.json`

## 1. Live HuggingFace Access & SAE Layout Audit

| Role | Repository | Gated | Access Status | Verified Target File |
| :--- | :--- | :---: | :--- | :--- |
| `tier0a_llm` | `openai-community/gpt2` | `False` | OK (downloaded/cached) | `config.json` |
| `tier0a_sae` | `jbloom/GPT2-Small-SAEs-Reformatted` | `False` | OK (downloaded/cached) | `blocks.8.hook_resid_pre/cfg.json` |
| `tier0b_llm` | `google/gemma-3-270m` | `False` | OK (downloaded/cached) | `config.json` |
| `tier0b_sae` | `google/gemma-scope-2-270m-pt` | `False` | OK (downloaded/cached) | `resid_post/layer_12_width_16k_l0_medium/config.json` |
| `tier1_llm` | `google/gemma-3-1b-pt` | `False` | OK (downloaded/cached) | `config.json` |
| `tier1_sae` | `google/gemma-scope-2-1b-pt` | `False` | OK (downloaded/cached) | `resid_post/layer_17_width_16k_l0_medium/config.json` |
| `tier2_llm` | `google/gemma-2-2b` | `False` | OK (downloaded/cached) | `config.json` |
| `tier2_matryoshka_sae` | `chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40` | `False` | OK (downloaded/cached) | `standard/blocks.20.hook_resid_post/cfg.json` |
| `tier2_gs1_sae` | `google/gemma-scope-2b-pt-res` | `False` | OK (ungated, layout verified) | `layer_20/width_16k/average_l0_71/params.npz` |

## 2. Table A1 — Phase 0 Go/No-Go Sanity Gates & Parity Benchmarks

### Tier 0A (GPT-2 Small L8 + jbloom 24k) (`openai-community/gpt2` L8 `resid_pre` + `relu` `d_sae=24576`) — Overall: **NO-GO**

SAE guards: `apply_b_dec_to_input=True`, `center_input_mean=True` | Curator: `M_pos=256`, `A_neg_sae=12`, `A_neg_probes=4` | Wall time: `36.89 s`

| Gate | Metric | Measured Value | Mandatory Threshold | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 1 (Isotropy)** | Held-out `mean_random_cos` (raw -> whitened) | `0.8983` -> **`0.0009`** | `[-0.05, +0.05]` | **GO** |
| **Gate 1 (Isotropy)** | `IsoScore` (ref / held-out val; raw -> whitened) | `0.070 / 0.062` -> **`0.976 / 0.718`** | `> 0.50` | **GO** |
| **Gate 1 (Isotropy)** | Max dim variance share (raw -> whitened val) | `0.72%` -> **`1.07%`** | `< 2.0%` | **GO** |
| **Gate 1 (Isotropy)** | RBF Gram `eRank` lift (held-out val) | `4.86` -> **`130.79`** (`26.92x`) | `> 2.0x` | **GO** |
| **Gate 2 (Traps)** | Structured vs. Trap BALD ratio & strict min/max sep | **`3.76x`** (`0.7800` vs `0.2075`; strict **`8/8`**: min `0.6123` vs max `0.4697`) | `> 2.0x` (`8/8` strict) | **GO** |
| **Gate 2 (Traps)** | Trap vs. Structured aleatoric ratio (total / excess `jit+nat` / pure `V_EoT`) | Total **`5.71x`** / Excess `jit+nat` **`7.48x`** / Pure `V_EoT` **`1.14x`** | Total `> 1.5x` | **GO** |
| **Gate 2 (Traps)** | `u_EoT^sd + R_nat` separation (8 structured vs 8 traps) | **`8/8`** (mean/min struct `0.322`/`-0.003` vs max trap `-0.072`; `R_nat==0`: `True`) | `8/8` & `R_nat == 0` | **GO** |
| **Gate 3 (Loewner)** | Repeated-observation BALD decay (`20` updates) | **`98.4%`** (`1.5376` -> `0.0243`) | `>= 70%` | **GO** |
| **Gate 3 (Loewner)** | Held-out novel repulsion ratio | **`58.48x`** (`1.4231` / `0.0243`) | `> 2.0x` | **GO** |
| **Gate 3 (Loewner)** | Post-30-intervening retention & `min eig(Sigma_t - Sigma_t+1)` | **`1.6%`** (`min_eig = -1.51e-14`) | `< 50%` & `>= -1e-12` | **GO** |
| **Gate 3 (Counterex.)** | Live online-whitening BALD monotonicity violation (real LLM) | **`56.44x` jump** (`0.0243` -> `1.3718`) | `> 2.0x` (Thm 3B) | **GO** |
| **Gate 4 (BatchBALD)** | Joint MI / Pairwise Cos / Unique Clusters (`B=48, M=12`) | MI **`16.252`** vs `12.267`; Cos **`0.003`** vs `0.142`; Clusters **`12`** vs `8`; **`1.902 ms`** | Beats naive & `< 1-2 ms` | **NO-GO** |
| **Gate 4 (KV-Cache)** | FP32 hidden parity (`unit` / `rel_L2` / raw `max|Delta|`) & BF16 `B=48` speedup | unit **`2.12e-07`**, rel_L2 **`4.37e-07`** (raw `2.29e-05` at scale `71.4`); `440.5 ms` -> **`137.4 ms`** (**`3.21x`**) | `< 1e-4` & `> 1.0x` | **NO-GO** |
| **Gate 4 (Tail-NLL)** | FP32 NLL `max|Delta|` & Top-16 BF16 overhead vs `V=2` (trunc / full uncached) | **`9.54e-07`**; Top-16 **`55.6 ms`** (**`20.4%`** of `272.1 ms` trunc `V=2`; **`6.3%`** of uncached `V=2`) | `< 1e-4` & low overhead | **NO-GO** |
| **Gate 4 (PureSAE)** | Column-slice parity, `M=128`/`M=256` latency & `apply_b_dec` guard | diff **`0.00e+00`**; `M=128` **`0.791 ms`** / `M=256` **`1.113 ms`** (full `30.5 ms`); DM `0.318` vs flipped `4.972` | `< 1e-5` & `< 0.6 ms` | **NO-GO** |

#### Gate 2 Per-Trap-Category Breakdown

| Category | BALD Mean | Total Alea | Pure `V_EoT` | Excess Alea (`jit+nat`) | `u_EoT^sd + R_nat` | `R_nat` | NLL | Dark Matter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Structured Concepts (8)** | `0.7800` | `0.1836` | `0.0445` | `0.1336` | **`0.3221`** | **`0.0000`** | `4.59` | `0.312` |
| Trap: `random_noise` | `0.0714` | `2.1682` | `0.0572` | `2.1182` | `-2.0558` | `-1.9465` | `12.99` | `0.348` |
| Trap: `keyword_spam` | `0.1670` | `1.2951` | `0.0405` | `1.2451` | `-1.3068` | `-1.1235` | `2.32` | `0.360` |
| Trap: `gibberish` | `0.1449` | `0.4701` | `0.0341` | `0.4201` | `-0.5126` | `-0.3179` | `7.56` | `0.367` |
| Trap: `boilerplate` | `0.4467` | `0.2613` | `0.0704` | `0.2113` | `-0.0907` | `0.0000` | `4.12` | `0.262` |

## 3. Standalone Tier-1 Gemma Scope 2 L17 `16k` PureTorchSAE Verification

| Metric | Measured Value | Target | Verdict |
| :--- | :--- | :--- | :---: |
| Checkpoint & Guards | `google/gemma-scope-2-1b-pt` / `resid_post/layer_17_width_16k_l0_medium` (`d_model=1152, d_sae=16384, kind=jumprelu, apply_b_dec=False`) | JumpReLU, `apply_b_dec=False` | **PASS** |
| FP32 Column-Slice Parity (`M=256`) | **`0.00e+00`** | `< 1e-5` | **PASS** |
| BF16 `B=48, S=32` Latency (`M=128` 6T / `M=256` 6T / `M=256` 12T vs full `16k`) | **`1.122 ms`** / **`1.812 ms`** / **`1.564 ms`** (full `33.9 ms`) | `< 0.6 ms` | **FAIL** |

