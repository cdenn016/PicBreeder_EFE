# Paper 4 Phase 0 Pre-Flight Verification Report

**Timestamp (UTC):** `2026-12-11T00:35:16Z`  
**Overall Verdict:** **`GO`**  
**Total Wall Time:** `21.3 s` (`0` uncached downloads, `local_files_only=True`)

## 1. Go / No-Go Pre-Flight Gate Table (Both Frozen LLMs)

| Pre-Flight Gate | `google/gemma-3-1b-pt` (`L13/L17/L22`) | `google/gemma-2-2b` (`L20`, softcap `30.0`) | Target | Status |
| :--- | :---: | :---: | :---: | :---: |
| Cached Model + SAEs Load (`0` downloads) | `GS2 16k L13/17/22` (`b_dec=False`) | `Matryoshka 32k` (`b_dec=True`) + `GS1 16k L0=38` (`b_dec=False`) | Exact flags | `PASS` |
| Mean Hook Residual Norm `||h||_2` | `15773.1` | `345.7` (`45.6x` span) | Scale-invariant | `PASS` |
| Single-Layer BF16 Tail Parity (`max|Delta|`) | `0.000e+00` | `0.000e+00` | `0.000e+00` | `PASS` |
| Multi-Layer Piecewise Parity (`L13->L17->L22`) | `0.000e+00` | `N/A (L20 single-layer)` | `0.000e+00` | `PASS` |
| Token-Decay 4-Token Target Parity (`s0=3, lam=0.5`) | `0.000e+00` (`||dh||=95.0`) | `0.000e+00` (`||dh||=4.5`) | `0.000e+00` | `PASS` |
| Conditional Dormancy on Off-Topic WikiText-2 (calibrated taus, no forcing; Theorem 3 part 3): edit on inactive tokens, KL max on trigger-free passages | `edit=0.0e+00`, `KL=0.0e+00` (8/8 passages) | `edit=0.0e+00`, `KL=0.0e+00` (7/8 passages) | `0` bitwise | `PASS` |
| Off-Topic False Triggers (reported, not gated): active/content tokens, gate max, mean KL, exact-zero passages | `active=0/224`, `gate=0.0e+00`, `KL=0.000e+00`, `100.0%` | `active=2/222`, `gate=1.7e-01`, `KL=3.709e-05`, `87.5%` | registered benchmark tolerances 0.005 / 0.01 nats (random graft here) | `REPORT` |
| Multi-Layer Benchmark Eval Path (`forward_tail_safe(layer_grafts=...)`, forced consensus) | `0.000e+00` | `N/A` | `0.000e+00` | `PASS` |
| Natural Calibrated Hybrid WikiText-2 KL | `0.00000` (`100.0%` zero) | `0.00004` (`87.5%` zero) | `<= 0.01` | `PASS` |
| SHA-256 Zero-Leakage (A + C1 + C2 + C3 + Para + NM + WT2) | `0` overlaps (`Salesforce/wikitext:wikitext-2-raw-v1 (strict train vs val+test)`) | Shared across both models | `0` overlaps | `PASS` |

## 2. Dataset Inventory and SHA-256 Zero-Leakage Summary

Verified across `19` strictly disjoint prompt buckets (total overlap = `0`, intra-split duplicates = `0`):

| Bucket | Unique Prompts |
| :--- | :---: |
| `A_all_skills` | `416` |
| `A_comp` | `40` |
| `C1_test` | `192` |
| `C1_train` | `192` |
| `C1_val` | `96` |
| `C2_near_miss` | `96` |
| `C2_para` | `192` |
| `C2_probe_t13_t16_para` | `48` |
| `C2_probe_t13_t16_test` | `64` |
| `C2_probe_t13_t16_train` | `64` |
| `C2_test` | `288` |
| `C2_train` | `288` |
| `C3_test` | `192` |
| `C3_train` | `192` |
| `C3_val` | `96` |
| `Int32` | `32` |
| `Off_unrelated` | `32` |
| `Wiki_train` | `336` |
| `Wiki_valtest` | `96` |

## 3. Cross-SAE Baseline Coherence and Coverage Check at Identical `Gemma-2-2B L20`

Evaluated on identical 6-task `C1` layer-20 activations comparing `chanind 32k Matryoshka` (`apply_b_dec=True`) against `Gemma Scope 1 16k L0=38` (`apply_b_dec=False`):

| Dictionary (`Gemma-2-2B L20`) | `m=64` Mean `sigma_min` | Mean Cross-Block Op Norm | Max Cross-Coherence `mu` | Probe `cos_psi_64` | Probe `cos_psi_256` | Base Engels DM Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`chanind 32k Matryoshka`** (`b_dec=True`) | `0.6544` | `1.1594` | `1.0000` | `0.7108` | `0.8191` | `0.3526` |
| **`Gemma Scope 1 16k L0=38`** (`b_dec=False`) | `0.6449` | `1.5489` | `1.0000` | `0.7738` | `0.8485` | `0.3806` |

## 4. SafeTailEvaluator Guard Summary

- `Gemma-3-1B`: `5` calls, `0` anomalies triggered, `0` FP32 fallbacks.
- `Gemma-2-2B`: `4` calls, `0` anomalies triggered, `0` FP32 fallbacks.
