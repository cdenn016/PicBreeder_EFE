# Phase 0 Pre-Flight Sanity & Benchmark Report (`llm_efe_picbreeder`)

- **Generated (UTC):** `2026-12-06T20:49:45Z`
- **Reference Corpus:** `Salesforce/wikitext:wikitext-2-raw-v1 (cached)` (`N_ref=1024`, `N_val=512`)
- **CPU Threads Pinned:** `6` (`USE_TF=0`, Zen 5 BF16 for throughput, FP32 for exact parity)
- **Total Wall Time:** `37.14 s`
- **Summary JSON:** `llm_efe_picbreeder/outputs/phase0_sanity/summary.json`

## 1. Live HuggingFace Access & SAE Layout Audit

| Role | Repository | Gated | Access Status | Verified Target File |
| :--- | :--- | :---: | :--- | :--- |
| `tier0a_llm` | `openai-community/gpt2` | `False` | OK (downloaded/cached) | `config.json` |
| `tier0a_sae` | `jbloom/GPT2-Small-SAEs-Reformatted` | `False` | OK (downloaded/cached) | `blocks.8.hook_resid_pre/cfg.json` |
| `tier0b_llm` | `google/gemma-3-270m` | `True` | HTTP 403 GatedRepoError (license acceptance required) | `config.json` |
| `tier0b_sae` | `google/gemma-scope-2-270m-pt` | `False` | OK (downloaded/cached) | `resid_post/layer_12_width_16k_l0_medium/config.json` |
| `tier1_llm` | `google/gemma-3-1b-pt` | `True` | HTTP 403 GatedRepoError (license acceptance required) | `config.json` |
| `tier1_sae` | `google/gemma-scope-2-1b-pt` | `False` | OK (downloaded/cached) | `resid_post/layer_17_width_16k_l0_medium/config.json` |
| `tier2_llm` | `google/gemma-2-2b` | `True` | HTTP 403 GatedRepoError (license acceptance required) | `config.json` |
| `tier2_matryoshka_sae` | `chanind/gemma-2-2b-batch-topk-matryoshka-saes-w-32k-l0-40` | `False` | OK (downloaded/cached) | `standard/blocks.20.hook_resid_post/cfg.json` |
| `tier2_gs1_sae` | `google/gemma-scope-2b-pt-res` | `False` | OK (ungated, layout verified) | `layer_20/width_16k/average_l0_71/params.npz` |

> **Gated Model Action Required for Tier 0B / Tier 1 / Tier 2 Base LLMs:**
> The cached HuggingFace token returned HTTP 403 (`GatedRepoError`) for the gated Gemma base model repositories below. All Gemma Scope 1/2 and `chanind` Matryoshka SAE repositories are ungated and verified on disk. Accepting the Gemma license at these URLs immediately unlocks Tier 0B / Tier 1 / Tier 2 with zero code changes:
> - https://huggingface.co/google/gemma-3-270m
> - https://huggingface.co/google/gemma-3-1b-pt
> - https://huggingface.co/google/gemma-2-2b

## 2. Table A1 — Phase 0 Go/No-Go Sanity Gates & Parity Benchmarks

### Tier 0A (GPT-2 Small L8 + jbloom 24k) (`openai-community/gpt2` L8 `resid_pre` + `relu` `d_sae=24576`) — Overall: **GO**

SAE guards: `apply_b_dec_to_input=True`, `center_input_mean=True` | Curator: `M_pos=256`, `A_neg_sae=0`, `A_neg_probes=4` | Wall time: `34.21 s`

| Gate | Metric | Measured Value | Mandatory Threshold | Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 1 (Isotropy)** | Held-out `mean_random_cos` (raw -> whitened) | `0.8983` -> **`0.0009`** | `[-0.05, +0.05]` | **GO** |
| **Gate 1 (Isotropy)** | `IsoScore` (ref / held-out val; raw -> whitened) | `0.070 / 0.062` -> **`0.976 / 0.718`** | `> 0.50` | **GO** |
| **Gate 1 (Isotropy)** | Max dim variance share (raw -> whitened val) | `0.72%` -> **`1.07%`** | `< 2.0%` | **GO** |
| **Gate 1 (Isotropy)** | RBF Gram `eRank` lift (held-out val) | `4.86` -> **`130.79`** (`26.92x`) | `> 2.0x` | **GO** |
| **Gate 2 (Traps)** | Structured vs. Trap BALD ratio & strict min/max sep | **`3.72x`** (`0.7796` vs `0.2094`; strict **`8/8`**: min `0.6214` vs max `0.4815`) | `> 2.0x` (`8/8` strict) | **GO** |
| **Gate 2 (Traps)** | Trap vs. Structured aleatoric ratio (total / excess `jit+nat` / pure `V_EoT`) | Total **`5.71x`** / Excess `jit+nat` **`7.48x`** / Pure `V_EoT` **`1.11x`** | Total `> 1.5x` | **GO** |
| **Gate 2 (Traps)** | `u_EoT^sd + R_nat` separation (8 structured vs 8 traps) | **`8/8`** (mean/min struct `0.231`/`-0.095` vs max trap `-0.154`; `R_nat==0`: `True`) | `8/8` & `R_nat == 0` | **GO** |
| **Gate 3 (Loewner)** | Repeated-observation BALD decay (`20` updates) | **`98.4%`** (`1.5423` -> `0.0243`) | `>= 70%` | **GO** |
| **Gate 3 (Loewner)** | Held-out novel repulsion ratio | **`58.40x`** (`1.4213` / `0.0243`) | `> 2.0x` | **GO** |
| **Gate 3 (Loewner)** | Post-30-intervening retention & `min eig(Sigma_t - Sigma_t+1)` | **`1.6%`** (`min_eig = -1.58e-14`) | `< 50%` & `>= -1e-12` | **GO** |
| **Gate 3 (Counterex.)** | Live online-whitening BALD monotonicity violation (real LLM) | **`56.29x` jump** (`0.0243` -> `1.3682`) | `> 2.0x` (Thm 3B) | **GO** |
| **Gate 4 (BatchBALD)** | Joint MI / Pairwise Cos / Unique Clusters (`B=48, M=12`) | MI **`16.263`** vs `10.369`; Cos **`-0.002`** vs `0.316`; Clusters **`12`** vs `6`; **`1.247 ms`** | Beats naive & `< 1-2 ms` | **GO** |
| **Gate 4 (KV-Cache)** | FP32 hidden `max|Delta|` & BF16 `B=48` speedup | **`2.29e-05`**; `403.2 ms` -> **`127.3 ms`** (**`3.17x`**) | `< 1e-4` & `> 1.0x` | **GO** |
| **Gate 4 (Tail-NLL)** | FP32 NLL `max|Delta|` & Top-16 BF16 overhead vs `V=2` | **`4.29e-06`**; Top-16 **`49.2 ms`** (**`19.4%`** of `253.2 ms`) | `< 1e-4` & low overhead | **GO** |
| **Gate 4 (PureSAE)** | Column-slice `M=256` parity, latency & `apply_b_dec` guard | diff **`0.00e+00`**; **`0.407 ms`** (full `32.4 ms`); DM `0.318` vs flipped `4.972` | `< 1e-5` & `< 0.6 ms` | **GO** |

#### Gate 2 Per-Trap-Category Breakdown

| Category | BALD Mean | Total Alea | Pure `V_EoT` | Excess Alea (`jit+nat`) | `u_EoT^sd + R_nat` | `R_nat` | NLL | Dark Matter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Structured Concepts (8)** | `0.7796` | `0.1830` | `0.0443` | `0.1330` | **`0.2311`** | **`0.0000`** | `4.59` | `0.312` |
| Trap: `random_noise` | `0.0709` | `2.1661` | `0.0565` | `2.1161` | `-2.1440` | `-1.9465` | `12.99` | `0.348` |
| Trap: `keyword_spam` | `0.1672` | `1.2935` | `0.0400` | `1.2435` | `-1.3851` | `-1.1235` | `2.32` | `0.360` |
| Trap: `gibberish` | `0.1458` | `0.4637` | `0.0319` | `0.4137` | `-0.6039` | `-0.3179` | `7.56` | `0.367` |
| Trap: `boilerplate` | `0.4537` | `0.2550` | `0.0683` | `0.2050` | `-0.1777` | `0.0000` | `4.12` | `0.262` |

## 3. Standalone Tier-1 Gemma Scope 2 L17 `16k` PureTorchSAE Verification

| Metric | Measured Value | Target | Verdict |
| :--- | :--- | :--- | :---: |
| Checkpoint & Guards | `google/gemma-scope-2-1b-pt` / `resid_post/layer_17_width_16k_l0_medium` (`d_model=1152, d_sae=16384, kind=jumprelu, apply_b_dec=False`) | JumpReLU, `apply_b_dec=False` | **PASS** |
| FP32 Column-Slice Parity (`M=256`) | **`0.00e+00`** | `< 1e-5` | **PASS** |
| BF16 `B=48, S=32` Latency (`M=128` 6T / `M=256` 6T / `M=256` 12T vs full `16k`) | **`0.529 ms`** / **`0.665 ms`** / **`0.707 ms`** (full `38.2 ms`) | `< 0.6 ms` | **PASS** |

