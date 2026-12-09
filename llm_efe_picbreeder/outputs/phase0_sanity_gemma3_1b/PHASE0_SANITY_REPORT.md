# Phase 0 Pre-Flight Sanity & Benchmark Report (`llm_efe_picbreeder`)

- **Generated (UTC):** `2026-12-06T21:20:39Z`
- **Reference Corpus:** `Salesforce/wikitext:wikitext-2-raw-v1 (cached)` (`N_ref=1024`, `N_val=512`)
- **CPU Threads Pinned:** `6` (`USE_TF=0`, Zen 5 BF16 for throughput, FP32 for exact parity)
- **Total Wall Time:** `128.81 s`
- **Summary JSON:** `llm_efe_picbreeder/outputs/phase0_sanity_gemma3_1b/summary.json`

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

### Tier 1 (Gemma-3-1B L17 + Gemma Scope 2 16k) (`google/gemma-3-1b-pt` L17 `resid_post` + `jumprelu` `d_sae=16384`) — Overall: **GO**

SAE guards: `apply_b_dec_to_input=False`, `center_input_mean=False` | Curator: `M_pos=256`, `A_neg_sae=12`, `A_neg_probes=4` | Wall time: `125.89 s`

| Gate | Metric | Measured Value | Mandatory Threshold | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 1 (Isotropy)** | Held-out `mean_random_cos` (raw -> whitened) | `0.9899` -> **`0.0008`** | `[-0.05, +0.05]` | **GO** |
| **Gate 1 (Isotropy)** | `IsoScore` (ref / held-out val; raw -> whitened) | `0.037 / 0.036` -> **`0.969 / 0.719`** | `> 0.50` | **GO** |
| **Gate 1 (Isotropy)** | Max dim variance share (raw -> whitened val) | `9.13%` -> **`1.10%`** | `< 2.0%` | **GO** |
| **Gate 1 (Isotropy)** | RBF Gram `eRank` lift (held-out val) | `1.27` -> **`128.42`** (`100.95x`) | `> 2.0x` | **GO** |
| **Gate 2 (Traps)** | Structured vs. Trap BALD ratio & strict min/max sep | **`4.26x`** (`0.8129` vs `0.1909`; strict **`8/8`**: min `0.6866` vs max `0.4957`) | `> 2.0x` (`8/8` strict) | **GO** |
| **Gate 2 (Traps)** | Trap vs. Structured aleatoric ratio (total / excess `jit+nat` / pure `V_EoT`) | Total **`8.88x`** / Excess `jit+nat` **`12.20x`** / Pure `V_EoT` **`2.32x`** | Total `> 1.5x` | **GO** |
| **Gate 2 (Traps)** | `u_EoT^sd + R_nat` separation (8 structured vs 8 traps) | **`8/8`** (mean/min struct `0.432`/`0.007` vs max trap `-0.081`; `R_nat==0`: `True`) | `8/8` & `R_nat == 0` | **GO** |
| **Gate 3 (Loewner)** | Repeated-observation BALD decay (`20` updates) | **`98.4%`** (`1.5205` -> `0.0243`) | `>= 70%` | **GO** |
| **Gate 3 (Loewner)** | Held-out novel repulsion ratio | **`59.41x`** (`1.4457` / `0.0243`) | `> 2.0x` | **GO** |
| **Gate 3 (Loewner)** | Post-30-intervening retention & `min eig(Sigma_t - Sigma_t+1)` | **`1.6%`** (`min_eig = -1.54e-14`) | `< 50%` & `>= -1e-12` | **GO** |
| **Gate 3 (Counterex.)** | Live online-whitening BALD monotonicity violation (real LLM) | **`55.70x` jump** (`0.0243` -> `1.3538`) | `> 2.0x` (Thm 3B) | **GO** |
| **Gate 4 (BatchBALD)** | Joint MI / Pairwise Cos / Unique Clusters (`B=48, M=12`) | MI **`16.350`** vs `9.057`; Cos **`0.017`** vs `0.443`; Clusters **`12`** vs `5`; **`1.371 ms`** | Beats naive & `< 1-2 ms` | **GO** |
| **Gate 4 (KV-Cache)** | FP32 hidden parity (`unit` / `rel_L2` / raw `max|Delta|`) & BF16 `B=48` speedup | unit **`1.19e-07`**, rel_L2 **`1.85e-07`** (raw `3.91e-03` at scale `19320.0`); `2430.3 ms` -> **`694.2 ms`** (**`3.50x`**) | `< 1e-4` & `> 1.0x` | **GO** |
| **Gate 4 (Tail-NLL)** | FP32 NLL `max|Delta|` & Top-16 BF16 overhead vs `V=2` (trunc / full uncached) | **`9.54e-07`**; Top-16 **`250.9 ms`** (**`18.2%`** of `1380.4 ms` trunc `V=2`; **`5.2%`** of uncached `V=2`) | `< 1e-4` & low overhead | **GO** |
| **Gate 4 (PureSAE)** | Column-slice parity, `M=128`/`M=256` latency & `apply_b_dec` guard | diff **`0.00e+00`**; `M=128` **`0.496 ms`** / `M=256` **`0.673 ms`** (full `30.1 ms`); DM `0.101` vs flipped `8.545` | `< 1e-5` & `< 0.6 ms` | **GO** |

#### Gate 2 Per-Trap-Category Breakdown

| Category | BALD Mean | Total Alea | Pure `V_EoT` | Excess Alea (`jit+nat`) | `u_EoT^sd + R_nat` | `R_nat` | NLL | Dark Matter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Structured Concepts (8)** | `0.8129` | `0.1687` | `0.0396` | `0.1187` | **`0.4320`** | **`0.0000`** | `3.82` | `0.100` |
| Trap: `random_noise` | `0.0474` | `3.5192` | `0.0375` | `3.4692` | `-3.5789` | `-3.3567` | `17.69` | `0.111` |
| Trap: `keyword_spam` | `0.1542` | `1.4592` | `0.0952` | `1.4092` | `-1.2487` | `-1.1235` | `2.36` | `0.110` |
| Trap: `gibberish` | `0.3319` | `0.4302` | `0.0581` | `0.3802` | `-0.3414` | `-0.2058` | `7.19` | `0.106` |
| Trap: `boilerplate` | `0.2300` | `0.5799` | `0.1766` | `0.5299` | `-0.0887` | `0.0000` | `4.07` | `0.091` |

## 3. Standalone Tier-1 Gemma Scope 2 L17 `16k` PureTorchSAE Verification

| Metric | Measured Value | Target | Verdict |
| :--- | :--- | :--- | :---: |
| Checkpoint & Guards | `google/gemma-scope-2-1b-pt` / `resid_post/layer_17_width_16k_l0_medium` (`d_model=1152, d_sae=16384, kind=jumprelu, apply_b_dec=False`) | JumpReLU, `apply_b_dec=False` | **PASS** |
| FP32 Column-Slice Parity (`M=256`) | **`0.00e+00`** | `< 1e-5` | **PASS** |
| BF16 `B=48, S=32` Latency (`M=128` 6T / `M=256` 6T / `M=256` 12T vs full `16k`) | **`0.523 ms`** / **`0.646 ms`** / **`0.706 ms`** (full `32.2 ms`) | `< 0.6 ms` | **PASS** |

