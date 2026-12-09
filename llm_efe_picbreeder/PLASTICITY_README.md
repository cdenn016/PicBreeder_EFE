# Paper 4: Plasticity Frontier and SAE Dark Matter (`plasticity/`)

Code, configs, tests, and 5-seed results for the Paper 4 continual-editing study on frozen `google/gemma-3-1b-pt` (hook layer 17, Gemma Scope 2 16k SAE) and `google/gemma-2-2b` (hook layer 20, Matryoshka 32k SAE). Branch: `feat/p4-plasticity-frontier`. Author: Robert C. Dennis.

The study asks whether grafts built on SAE atoms (dynamic modular SAE grafts) give a better plasticity-versus-forgetting trade-off than free residual grafts and than published continual-editing baselines (GRACE, WISE, cumulative O-LoRA, LoReFT, LoRA), and whether the part of a residual edit that a sparse SAE cannot express ("dark matter") matters in practice.

Short summary of the outcome:

- The SAE graft arms are the best of the arms on the final-task retention metric in Suite C1 on both models (`dyn_sae_m64` on Gemma-3-1B, `dyn_sae_m256` on Gemma-2-2B), with roughly 25x to 130x less forgetting KL than LoRA, LoReFT, and O-LoRA, and near-zero WikiText-2 KL.
- Exponential token decay removes the repetition problem of persistent residual writes on both models (5/5 seeds).
- Under strict disjoint train/val/test/paraphrase splits (audit item LG-04), the absolute pre-registered thresholds were not met. `P4-H1`, `P4-H3` (both models) and `P4-H5` (Gemma-2-2B) are refuted, `P4-H2` and `P4-H4` are partial. Thresholds were not changed after seeing results.
- All plasticity numbers are low in absolute terms (final Top-1 about 0.25 to 0.41). These are small synthetic edit tasks on small models, not a claim of competitive model editing.

## 1. Architecture (`src/llm_efe_picbreeder/plasticity/`)

| Module | Role |
|:--|:--|
| `trigger_routing.py` | Background statistics fit on a fit split only (`fit_layer_background_stats`), the four trigger/key routing families (GRACE cosine ball, LDA key, soft SAE key, hybrid SAE key), and `TokenDecayGate` (exponential token decay of a persistent write). |
| `dynamic_sae_graft.py` | `load_cached_sae` (Gemma Scope 2, Gemma Scope 1, Matryoshka), task-adaptive SAE atom recruitment, `DynamicModularSAEGraft` (`m` atoms per task), and the shared-bank UFR graft used in Suite C3. |
| `kv_residual_graft.py` | `KVFreeResidualGraft` (rank 1 and 4 free residual write that shares routing, radius cap, and decay with the SAE graft, so write space is the only difference), and `MultiLayerGraftEnsemble` (L13 + L17 + L22 on Gemma-3-1B). |
| `baselines_p4.py` | Continual-editing baselines: `GRACEAdapter` (nearest-active-key routing, `tau <= 1`), `WISEAdapter` (common-origin masked shards, merged), `ContinualPEFTController` with true cumulative O-LoRA (completed task deltas are frozen and kept, new orthogonal `lora_A`), LoRA, and LoReFT. |
| `stress_tasks_p4.py` | Deterministic leak-free task suites C1 (6 tasks), C2 (12 tasks with paraphrase and near-miss probes), C3 (shared-bank stress), and the SHA-256 zero-leakage check `verify_p4_zero_leakage` across train, val, test, paraphrase, near-miss, and WikiText-2. |
| `dark_matter_audit.py` | Orthogonal dark-matter decomposition (`cos`, `sin^2`, projected-norm deficit), lift-normalized edit norm, BF16 sanity guard (`SafeTailEvaluator`: consensus recheck and FP32 `lm_head` fallback on spikes), paired sign-flip and Wilcoxon tests, blind fluency auditors (Pythia-160M and GPT-2). |
| `p4_runner_core.py` | The single shared config-driven runner, evaluator, and pre-registered hypothesis scorer (`P4-H1..H5`). `scripts/run_p4_all_gemma3.py` and `scripts/run_p4_all_gemma2.py` are thin wrappers, so metrics are identical on both models. |

Metric conventions: `CurT1` is mean Top-1 on each task right after it is learned, `FinT1` is mean Top-1 on all tasks after the last task, `Lift` is the current-task lift over the frozen base as computed by the runner, `BWT` is backward transfer, `FgtKL` is final forgetting KL on earlier tasks (nats), `WikiKL` and `max PPL ratio` measure off-topic WikiText-2 damage. Forgetting magnitude in the hypothesis scorer is `max(0, -BWT)` per seed, so positive backward transfer is never counted as forgetting. All SDs are sample SDs (`ddof=1`) over seeds `[42, 137, 256, 512, 1024]`.

## 2. Reproduction

Run from the repository root (`EFE_Picbreeder/`). The runs use CPU BF16 with 6 threads and `local_files_only=True`, so the models, SAEs, and Paper 3 Phase 0 artifacts and Suite B runs (paths in `configs/p4_*.yaml`; these are not tracked) must already be in the local cache.

```bash
export USE_TF=0

# Phase 0 Pre-Flight (both models, ~20 s): parity, dormancy, SHA-256 zero leakage
python llm_efe_picbreeder/scripts/run_p4_phase0_preflight.py

# Gemma-3-1B (config: llm_efe_picbreeder/configs/p4_gemma3_1b.yaml)
python llm_efe_picbreeder/scripts/run_p4_all_gemma3.py --suite c1 --num-threads 6 --resume
python llm_efe_picbreeder/scripts/run_p4_all_gemma3.py --suite c2 --num-threads 6 --resume
python llm_efe_picbreeder/scripts/run_p4_all_gemma3.py --suite c3 --num-threads 6 --resume
python llm_efe_picbreeder/scripts/run_p4_all_gemma3.py --suite aggregate

# Gemma-2-2B (config: llm_efe_picbreeder/configs/p4_gemma2_2b.yaml)
python llm_efe_picbreeder/scripts/run_p4_all_gemma2.py --suite c1 --num-threads 6 --resume
python llm_efe_picbreeder/scripts/run_p4_all_gemma2.py --suite c2 --num-threads 6 --resume
python llm_efe_picbreeder/scripts/run_p4_all_gemma2.py --suite c3 --num-threads 6 --resume
python llm_efe_picbreeder/scripts/run_p4_all_gemma2.py --suite aggregate

# Tests (root suite + llm_efe_picbreeder suite)
python -m pytest tests llm_efe_picbreeder/tests -q
```

Use `--dry-run` to check configs, datasets, and SHA-256 overlap without training, and `--seeds 1024` to re-run a single seed. Per-seed raw JSONs go to `outputs/p4_*/runs/` (git-ignored). Tracked outputs per model: `summary.json`, `summary.csv`, `c1_blind_audit.json`, `c2_blind_audit.json`, `P4_*_REPORT.md`, `figures/*.png`.

Approximate wall time on a 12-core CPU, per model: about 3 h (C1), 2.5 to 3 h (C2), about 1 h (C3).

Run-integrity notes. `SafeTailEvaluator` repaired 252 of 7,160 evaluation calls on Gemma-3-1B and 200 of 7,160 on Gemma-2-2B (BF16 consensus recheck or FP32 `lm_head` fallback). Two single-step BF16 bit-flip outliers that the guard did not catch (Gemma-3-1B `c1_seed_1024` GRACE, Gemma-2-2B `c3_seed_1024` bridge5) were found by a post-run scan and fixed by re-running only that seed. The final scan found 0 remaining spikes and 0 NaN or Inf values. SHA-256 overlap across 19 prompt buckets is 0.

## 3. Results (5 seeds, mean ± SD, `ddof=1`)

Source: `outputs/p4_gemma3_1b/summary.json` and `outputs/p4_gemma2_2b/summary.json`. Rows are sorted by `FinT1`. The `_decay` variants share training with their non-decay arms (decay only changes the generation-time fluency evaluation), so they are omitted from the tables. `p3_ufr_adam` and `l1_radius_only_k8_rho100` are Paper 3 bounded-span controls that barely move the model (near-chance Top-1, near-zero lift).

### 3.1 Suite C1: 6-task continual stream

Gemma-3-1B (`dyn_sae_m64` is the main SAE arm here):

| Arm | CurT1 | FinT1 | Lift | BWT | FgtKL | T6 WikiKL | max PPL ratio |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `dyn_sae_m64` | 0.374 ± 0.005 | 0.373 ± 0.005 | +1.06 ± 0.02 | -0.0005 ± 0.0008 | 0.028 ± 0.004 | 0.0021 ± 0.0005 | 1.001 ± 0.000 |
| `multilayer_sae_m64` | 0.382 ± 0.006 | 0.373 ± 0.004 | +0.74 ± 0.06 | -0.0093 ± 0.0073 | 0.188 ± 0.010 | 0.0077 ± 0.0052 | 1.000 ± 0.001 |
| `dyn_sae_m256` | 0.359 ± 0.008 | 0.361 ± 0.007 | -0.56 ± 0.19 | +0.0012 ± 0.0017 | 0.124 ± 0.018 | 0.0039 ± 0.0011 | 1.001 ± 0.000 |
| `kv_free_r1_l17` | 0.361 ± 0.012 | 0.360 ± 0.013 | -1.62 ± 0.47 | -0.0011 ± 0.0015 | 0.126 ± 0.015 | 0.0018 ± 0.0009 | 1.001 ± 0.001 |
| `kv_free_r4_l17` | 0.354 ± 0.009 | 0.354 ± 0.009 | -2.55 ± 0.43 | -0.0014 ± 0.0016 | 0.137 ± 0.026 | 0.0035 ± 0.0012 | 1.000 ± 0.000 |
| `dyn_sae_m16` | 0.345 ± 0.008 | 0.345 ± 0.008 | +0.82 ± 0.02 | +0.0001 ± 0.0003 | 0.011 ± 0.001 | 0.0010 ± 0.0001 | 1.000 ± 0.000 |
| `grace_codebook` | 0.344 ± 0.013 | 0.345 ± 0.013 | -0.01 ± 0.11 | +0.0008 ± 0.0031 | 0.303 ± 0.022 | 0.0000 ± 0.0000 | 1.000 ± 0.000 |
| `p3_continual_olora_qv` | 0.389 ± 0.009 | 0.343 ± 0.008 | +0.65 ± 0.10 | -0.0465 ± 0.0087 | 0.778 ± 0.021 | 0.1809 ± 0.0066 | 1.303 ± 0.063 |
| `p3_continual_lora_qv` | 0.383 ± 0.004 | 0.251 ± 0.023 | +0.17 ± 0.08 | -0.1350 ± 0.0208 | 2.259 ± 0.174 | 0.1838 ± 0.0118 | 1.348 ± 0.043 |
| `wise_dual_memory` | 0.312 ± 0.017 | 0.242 ± 0.030 | -2.13 ± 0.91 | -0.0697 ± 0.0306 | 2.015 ± 0.375 | 0.0000 ± 0.0000 | 1.000 ± 0.000 |
| `p3_ufr_adam` | 0.224 ± 0.001 | 0.225 ± 0.001 | +0.00 ± 0.01 | +0.0007 ± 0.0010 | 0.001 ± 0.000 | 0.0002 ± 0.0003 | 1.002 ± 0.002 |
| `l1_radius_only_k8_rho100` | 0.225 ± 0.000 | 0.225 ± 0.001 | +0.00 ± 0.00 | -0.0003 ± 0.0006 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 1.000 ± 0.000 |
| `p3_loreft_r4` | 0.384 ± 0.015 | 0.223 ± 0.034 | -0.10 ± 0.19 | -0.1660 ± 0.0311 | 3.705 ± 0.638 | 0.2280 ± 0.0245 | 1.295 ± 0.036 |

Gemma-2-2B:

| Arm | CurT1 | FinT1 | Lift | BWT | FgtKL | T6 WikiKL | max PPL ratio |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `dyn_sae_m256` | 0.414 ± 0.005 | 0.414 ± 0.004 | +1.16 ± 0.04 | +0.0000 ± 0.0014 | 0.047 ± 0.002 | 0.0164 ± 0.0031 | 1.002 ± 0.001 |
| `dyn_sae_m64` | 0.403 ± 0.010 | 0.403 ± 0.010 | +1.30 ± 0.03 | -0.0003 ± 0.0005 | 0.021 ± 0.001 | 0.0047 ± 0.0007 | 1.001 ± 0.001 |
| `kv_free_r4_l20` | 0.390 ± 0.010 | 0.390 ± 0.010 | -0.96 ± 0.26 | -0.0016 ± 0.0010 | 0.113 ± 0.012 | 0.0083 ± 0.0023 | 1.004 ± 0.002 |
| `kv_free_r1_l20` | 0.388 ± 0.015 | 0.389 ± 0.015 | -0.43 ± 0.07 | -0.0005 ± 0.0006 | 0.077 ± 0.011 | 0.0051 ± 0.0018 | 1.003 ± 0.001 |
| `dyn_sae_m256_gs1_16k_l0_38` | 0.386 ± 0.005 | 0.386 ± 0.005 | +1.02 ± 0.05 | -0.0011 ± 0.0008 | 0.083 ± 0.004 | 0.0168 ± 0.0050 | 1.001 ± 0.000 |
| `grace_codebook` | 0.402 ± 0.009 | 0.386 ± 0.006 | +0.37 ± 0.11 | -0.0159 ± 0.0062 | 0.432 ± 0.055 | 0.0000 ± 0.0000 | 1.000 ± 0.000 |
| `wise_dual_memory` | 0.367 ± 0.016 | 0.349 ± 0.028 | +0.45 ± 0.15 | -0.0167 ± 0.0206 | 0.954 ± 0.136 | 0.0013 ± 0.0024 | 1.001 ± 0.000 |
| `p3_continual_olora_qv` | 0.405 ± 0.006 | 0.297 ± 0.019 | +0.13 ± 0.11 | -0.1113 ± 0.0198 | 1.492 ± 0.375 | 0.2329 ± 0.0298 | 1.119 ± 0.040 |
| `dyn_sae_m16` | 0.289 ± 0.002 | 0.289 ± 0.003 | +0.80 ± 0.02 | +0.0002 ± 0.0007 | 0.010 ± 0.001 | 0.0016 ± 0.0003 | 1.003 ± 0.001 |
| `p3_ufr_adam` | 0.238 ± 0.001 | 0.238 ± 0.000 | +0.00 ± 0.00 | +0.0001 ± 0.0007 | 0.000 ± 0.000 | 0.0000 ± 0.0001 | 1.001 ± 0.001 |
| `l1_radius_only_k8_rho100` | 0.238 ± 0.000 | 0.238 ± 0.000 | +0.00 ± 0.00 | +0.0001 ± 0.0001 | 0.000 ± 0.000 | 0.0000 ± 0.0000 | 1.000 ± 0.000 |
| `p3_loreft_r4` | 0.410 ± 0.009 | 0.203 ± 0.038 | +0.20 ± 0.14 | -0.2077 ± 0.0473 | 4.018 ± 0.654 | 0.1631 ± 0.0231 | 1.046 ± 0.017 |
| `p3_continual_lora_qv` | 0.401 ± 0.007 | 0.169 ± 0.015 | -0.17 ± 0.03 | -0.2385 ± 0.0099 | 3.639 ± 0.288 | 0.2629 ± 0.0578 | 1.216 ± 0.053 |

What the C1 tables support:

- Gemma-3-1B: `dyn_sae_m64` ties `multilayer_sae_m64` for the best `FinT1` (0.373) and is above GRACE (0.345), cumulative O-LoRA (0.343), WISE (0.242), LoRA (0.251), LoReFT (0.223), and `kv_free_r4_l17` (0.354). Its `FgtKL` (0.028) is 27x below O-LoRA (0.778), 80x below LoRA, and 130x below LoReFT, and its WikiText-2 KL is 0.002 versus 0.18 to 0.23 for the adapters.
- Gemma-2-2B: `dyn_sae_m256` has the best `FinT1` (0.414), above `kv_free_r4_l20` (0.390), the cross-SAE control `dyn_sae_m256_gs1_16k_l0_38` (0.386), GRACE (0.386), WISE (0.349), O-LoRA (0.297), LoReFT (0.203), and LoRA (0.169), with `FgtKL` 0.047 and zero BWT.
- The free-residual `kv_free_r4` arms have negative `Lift` on both models (Gemma-3-1B -2.55, Gemma-2-2B -0.96) even though their `CurT1` is close to the SAE arms, and their `FinT1` is below the best SAE arm on both models.
- Caveats. On Gemma-3-1B, `dyn_sae_m256` is worse than `dyn_sae_m64` (`FinT1` 0.361 vs 0.373, `Lift` -0.56 vs +1.06), so the pre-registered monotone `m16 < m64 < m256` claim failed. GRACE has exactly zero WikiText-2 KL (dormant outside its balls) and WISE is near zero, so on the off-topic column the SAE graft does not win. O-LoRA and LoRA reach a higher `CurT1` than the SAE arms but lose it by the end of the stream.

### 3.2 Suite C2: 12-task scaling, paraphrase, and near-miss probes

Gemma-3-1B:

| Arm | FinT1 (12 tasks) | ParaT1 | Near-miss KL | FgtKL | T12 WikiKL | max PPL ratio |
|:--|--:|--:|--:|--:|--:|--:|
| `dyn_sae_m256_hybrid` | 0.255 ± 0.006 | 0.203 ± 0.006 | 0.0774 ± 0.0068 | 1.113 ± 0.054 | 0.0023 ± 0.0005 | 1.002 ± 0.002 |
| `pure_lda_key` | 0.254 ± 0.006 | 0.205 ± 0.002 | 0.0276 ± 0.0033 | 1.685 ± 0.086 | 0.0002 ± 0.0000 | 1.006 ± 0.001 |
| `kv_free_r4_hybrid` | 0.251 ± 0.005 | 0.184 ± 0.009 | 0.0684 ± 0.0104 | 1.425 ± 0.217 | 0.0030 ± 0.0014 | 1.002 ± 0.003 |
| `grace_codebook` | 0.246 ± 0.003 | 0.177 ± 0.002 | 0.0000 ± 0.0000 | 1.094 ± 0.008 | 0.0000 ± 0.0000 | 1.000 ± 0.000 |
| `continual_olora_qv` | 0.245 ± 0.004 | 0.206 ± 0.004 | 0.6829 ± 0.0639 | 0.951 ± 0.039 | 0.1818 ± 0.0126 | 1.290 ± 0.056 |
| `grace_loose_key` | 0.245 ± 0.005 | 0.191 ± 0.002 | 0.8515 ± 0.0550 | 2.268 ± 0.112 | 0.1452 ± 0.0146 | 1.253 ± 0.021 |
| `grace_tight_key` | 0.236 ± 0.006 | 0.183 ± 0.002 | 0.9183 ± 0.0642 | 2.290 ± 0.124 | 0.1451 ± 0.0147 | 1.252 ± 0.021 |
| `grace_codebook_loose` | 0.225 ± 0.009 | 0.178 ± 0.006 | 0.2491 ± 0.0088 | 3.670 ± 0.049 | 0.1770 ± 0.0102 | 1.287 ± 0.023 |
| `pure_sae_soft_key` | 0.224 ± 0.004 | 0.186 ± 0.002 | 0.1418 ± 0.0126 | 3.201 ± 0.156 | 0.0226 ± 0.0015 | 1.005 ± 0.011 |
| `loreft_r4` | 0.181 ± 0.034 | 0.154 ± 0.022 | 1.2242 ± 0.1104 | 3.598 ± 0.114 | 0.2361 ± 0.0192 | 1.288 ± 0.062 |
| `continual_lora_qv` | 0.181 ± 0.009 | 0.157 ± 0.008 | 1.4608 ± 0.2208 | 3.258 ± 0.095 | 0.2506 ± 0.0367 | 1.447 ± 0.079 |
| `wise_dual_memory` | 0.169 ± 0.012 | 0.142 ± 0.005 | 0.3046 ± 0.1892 | 2.928 ± 1.156 | 0.0000 ± 0.0000 | 1.000 ± 0.000 |

Gemma-2-2B:

| Arm | FinT1 (12 tasks) | ParaT1 | Near-miss KL | FgtKL | T12 WikiKL | max PPL ratio |
|:--|--:|--:|--:|--:|--:|--:|
| `grace_loose_key` | 0.294 ± 0.004 | 0.229 ± 0.006 | 0.2404 ± 0.0079 | 0.432 ± 0.022 | 0.0144 ± 0.0014 | 1.008 ± 0.005 |
| `pure_lda_key` | 0.289 ± 0.006 | 0.235 ± 0.004 | 0.0299 ± 0.0025 | 0.438 ± 0.032 | 0.0003 ± 0.0001 | 1.003 ± 0.001 |
| `grace_tight_key` | 0.284 ± 0.003 | 0.224 ± 0.006 | 0.2381 ± 0.0079 | 0.509 ± 0.028 | 0.0145 ± 0.0011 | 1.008 ± 0.003 |
| `dyn_sae_m256_hybrid` | 0.283 ± 0.008 | 0.230 ± 0.002 | 0.0748 ± 0.0075 | 0.367 ± 0.030 | 0.0061 ± 0.0018 | 1.021 ± 0.005 |
| `pure_sae_soft_key` | 0.281 ± 0.006 | 0.226 ± 0.005 | 0.1260 ± 0.0098 | 0.914 ± 0.030 | 0.0323 ± 0.0028 | 1.031 ± 0.005 |
| `grace_codebook` | 0.259 ± 0.003 | 0.208 ± 0.003 | 0.0000 ± 0.0000 | 1.054 ± 0.057 | 0.0002 ± 0.0004 | 1.000 ± 0.000 |
| `continual_olora_qv` | 0.256 ± 0.004 | 0.214 ± 0.008 | 0.9567 ± 0.1812 | 1.396 ± 0.117 | 0.2196 ± 0.0226 | 1.235 ± 0.022 |
| `kv_free_r4_hybrid` | 0.253 ± 0.005 | 0.217 ± 0.006 | 0.0983 ± 0.0154 | 0.998 ± 0.149 | 0.0066 ± 0.0014 | 1.013 ± 0.006 |
| `grace_codebook_loose` | 0.251 ± 0.007 | 0.200 ± 0.008 | 0.3479 ± 0.0319 | 2.371 ± 0.171 | 0.0556 ± 0.0037 | 1.092 ± 0.029 |
| `loreft_r4` | 0.237 ± 0.003 | 0.184 ± 0.015 | 0.9002 ± 0.0383 | 2.891 ± 0.209 | 0.1309 ± 0.0092 | 1.148 ± 0.027 |
| `continual_lora_qv` | 0.190 ± 0.009 | 0.163 ± 0.007 | 2.0327 ± 0.3042 | 3.905 ± 0.191 | 0.2691 ± 0.0431 | 1.341 ± 0.031 |
| `wise_dual_memory` | 0.180 ± 0.007 | 0.170 ± 0.005 | 0.0432 ± 0.0331 | 1.504 ± 0.282 | 0.0002 ± 0.0004 | 1.001 ± 0.000 |

What C2 supports and does not: on Gemma-3-1B the hybrid SAE key (`dyn_sae_m256_hybrid`) has the best `FinT1` (0.255, a statistical tie with `pure_lda_key` at 0.254), with low near-miss KL (0.077) and WikiText-2 KL (0.002). The key-routed GRACE arms (`grace_tight_key`, `grace_loose_key`) reach near-miss KL of about 0.9 and WikiText-2 KL of 0.145, but the codebook GRACE (`grace_codebook`) has exactly zero near-miss and WikiText-2 KL because it never fires off its balls, at the cost of lower `FinT1` (0.246) and paraphrase Top-1 (0.177). On Gemma-2-2B the hybrid arm is not first: `grace_loose_key` (0.294) and `pure_lda_key` (0.289) have higher `FinT1` than the hybrid (0.283). The hybrid's paraphrase Top-1 margin over `grace_codebook` is about 2 to 3 points on both models (0.203 vs 0.177 and 0.230 vs 0.208), far below the pre-registered 10 points. Pair-collision values are in the JSON (`para_pair_collision`, with `-1` meaning not applicable to non-routing arms).

### 3.3 Suite C3: shared-bank stress and optimizer flip

Gemma-3-1B:

| Arm | CurT1 | FinT1 | BWT | FgtKL | clean W2 overlap |
|:--|--:|--:|--:|--:|--:|
| `shared_ufr_adam` | 0.400 ± 0.005 | 0.215 ± 0.010 | -0.1847 ± 0.0059 | 5.218 ± 0.561 | 0.0000 ± 0.0000 |
| `shared_ufr_bridge5_adam` | 0.402 ± 0.005 | 0.147 ± 0.030 | -0.2542 ± 0.0340 | 6.076 ± 0.663 | 0.2320 ± 0.0176 |
| `shared_randsparse_adam` | 0.400 ± 0.013 | 0.152 ± 0.026 | -0.2469 ± 0.0216 | 3.740 ± 0.671 | 0.9551 ± 0.0196 |
| `shared_dense_adam` | 0.383 ± 0.009 | 0.187 ± 0.019 | -0.1956 ± 0.0214 | 5.428 ± 0.774 | 1.0000 ± 0.0000 |
| `shared_ufr_momsgd` | 0.389 ± 0.008 | 0.347 ± 0.029 | -0.0420 ± 0.0244 | 0.571 ± 0.282 | 0.0000 ± 0.0000 |
| `shared_randsparse_momsgd` | 0.368 ± 0.008 | 0.320 ± 0.012 | -0.0475 ± 0.0155 | 0.647 ± 0.104 | 0.9551 ± 0.0196 |
| `shared_dense_momsgd` | 0.393 ± 0.004 | 0.340 ± 0.012 | -0.0534 ± 0.0123 | 1.086 ± 0.253 | 1.0000 ± 0.0000 |

Gemma-2-2B:

| Arm | CurT1 | FinT1 | BWT | FgtKL | clean W2 overlap |
|:--|--:|--:|--:|--:|--:|
| `shared_ufr_adam` | 0.411 ± 0.003 | 0.348 ± 0.007 | -0.0624 ± 0.0075 | 0.606 ± 0.077 | 0.0000 ± 0.0000 |
| `shared_ufr_bridge5_adam` | 0.408 ± 0.012 | 0.314 ± 0.011 | -0.0941 ± 0.0138 | 0.824 ± 0.072 | 0.2320 ± 0.0176 |
| `shared_randsparse_adam` | 0.420 ± 0.007 | 0.315 ± 0.015 | -0.1047 ± 0.0128 | 0.754 ± 0.065 | 0.9551 ± 0.0196 |
| `shared_dense_adam` | 0.401 ± 0.014 | 0.327 ± 0.026 | -0.0740 ± 0.0179 | 1.321 ± 0.103 | 1.0000 ± 0.0000 |
| `shared_ufr_momsgd` | 0.396 ± 0.010 | 0.346 ± 0.009 | -0.0507 ± 0.0082 | 0.401 ± 0.063 | 0.0000 ± 0.0000 |
| `shared_randsparse_momsgd` | 0.367 ± 0.010 | 0.285 ± 0.014 | -0.0820 ± 0.0155 | 0.608 ± 0.065 | 0.9551 ± 0.0196 |
| `shared_dense_momsgd` | 0.412 ± 0.007 | 0.354 ± 0.014 | -0.0589 ± 0.0135 | 0.595 ± 0.086 | 1.0000 ± 0.0000 |

- Gemma-3-1B: switching `shared_ufr_adam` to `shared_ufr_momsgd` cuts `FgtKL` 9.14x (5.218 to 0.571; 5/5 seeds at least 2x) and raises `FinT1` from 0.215 to 0.347. This is the `P4-H4` optimizer-flip criterion, and it passes.
- Gemma-2-2B: the same flip gives only 1.51x (`FgtKL` 0.606 to 0.401, with 1/5 seeds at 2x or more), which fails the criterion.
- The clean W2 gradient support overlap is 0.0000 for UFR versus 0.955 for random sparse on both models (`P4-H4` criterion c3 passes).

### 3.4 Fluency (token-decay cure, blind auditors)

Persistent residual writes make generation repetitive. With exponential token decay (`TokenDecayGate`), 3-gram repetition (`rep3`, mean over Pythia-160M and GPT-2 auditors, 48 tokens) falls 5/5 seeds:

| Model | `kv_free_r4` persistent `rep3` | `kv_free_r4` with decay `rep3` |
|:--|--:|--:|
| Gemma-3-1B | 0.397 | 0.204 |
| Gemma-2-2B | 0.440 | 0.075 |

On both models the SAE graft has a better blind-fluency pass rate than the persistent KV-free arm (5/5 seeds, `P4-H2` criterion c2), and 4-token decay parity with the undecayed path is `0.00e+00`. Exact auditor numbers (perplexity, collapse, exact-match, pass rate for every arm) are in `outputs/p4_*/c1_blind_audit.json`, `c2_blind_audit.json`, and the `blind_generation` block of `summary.json`. Decay is not free for every metric: on Gemma-3-1B `dyn_sae_m256` the C1 fluency-probe ME-PPL goes from 27.4 to 28.2 while the pass rate rises from 45% to 52.5%.

## 4. Pre-registered hypotheses (no thresholds changed)

| Hypothesis | Gemma-3-1B | Gemma-2-2B |
|:--|:--|:--|
| `P4-H1` plasticity frontier of SAE grafts | FAIL (kill) | FAIL (kill) |
| `P4-H2` dark-matter efficiency and fluency | PARTIAL | PARTIAL |
| `P4-H3` 12-task paraphrase and near-miss locality | FAIL (kill) | FAIL (kill) |
| `P4-H4` Adam/SGD optimizer flip and gradient overlap | PARTIAL | PARTIAL |
| `P4-H5` cross-SAE coherence and coverage | not scored | FAIL (kill) |

Why they fail, in plain terms:

- `P4-H1`: the absolute ceiling `FinT1 >= 0.70` is far from the measured 0.37 (Gemma-3-1B) and 0.41 (Gemma-2-2B). The registered monotone `m16 < m64 < m256` criterion failed on both models (`Lift` peaks at `m64` on both). On Gemma-2-2B the collateral criterion also failed (`dyn_sae_m256` WikiText-2 KL 0.0164 versus the 0.01 limit). The `k=8` ceiling sub-criterion (bounded span stays below 0.40) passes, and the beat-PEFT sub-criteria pass on `FinT1` but not at the required `FgtKL` factor of 10x against every adapter on Gemma-3-1B (6.3x for `m256` versus O-LoRA).
- `P4-H2`: the lift-normalized edit-norm saving of SAE over KV-free cannot be computed because the KV-free arms have negative test lift (`lift_norm_saving_frac` is `N/A`, 0/5 wins), and `CurT1` for `kv_free_r4` (0.354 and 0.390) is below the 0.78 gate. The orthogonal energy of the KV-free write is large (`sin^2` of 0.73 on Gemma-3-1B and 0.85 on Gemma-2-2B; Engels dark-matter factor 4.84x and 2.09x, 5/5 seeds at least 1.8x), the SAE-versus-KV fluency criterion passes 5/5, and the token-decay cure passes 5/5.
- `P4-H3`: the hybrid beats WISE, LoReFT, and LoRA on `FinT1` (5/5 seeds each) and beats GRACE-loose, LoReFT, and O-LoRA on near-miss KL, but not WISE on near-miss KL (Gemma-2-2B 0.075 versus 0.043). It misses the absolute `FinT1` and the +10 point paraphrase margin over GRACE, and its pair collision is not 2x below the soft SAE key (Gemma-3-1B 0.182 versus 0.150, higher; Gemma-2-2B 0.166 versus 0.244).
- `P4-H4`: the gradient-support criterion passes (0.000 versus 0.955 overlap). Under Adam, UFR beats random sparse on `FinT1` (5/5) but forgets only 1.34x (Gemma-3-1B) and 1.68x (Gemma-2-2B) less, below the required 2x. The momentum-SGD flip passes only on Gemma-3-1B.
- `P4-H5`: the 32k Matryoshka SAE did not show higher cross-SAE coherence than the Gemma Scope 1 16k L0=38 SAE (`cos256` 0.390 versus 0.397). On actual task metrics Matryoshka was better (`FinT1` 0.414 versus 0.386, `FgtKL` 0.047 versus 0.083), but that was not the registered criterion.

## 5. Audit history and limits

- Splits are disjoint in `(subject or stem, continuation)` across train, val, test, paraphrase, near-miss, and WikiText-2; all 96 near-miss probes contain their declared shared anchor; no split-specific prefix cue exists. Earlier partial runs on leaky splits were deleted, and all numbers above are from the clean re-run.
- Baseline fixes verified by regression tests (`tests/test_audit_p3_p4_regressions.py`): cumulative O-LoRA keeps earlier tasks, WISE shards train from a common frozen origin, GRACE routes by nearest active key with `tau <= 1`, `NaN` in the paired sign-flip test returns `NaN` (not `p = 0`), and a `None` lift-normalized edit norm is a non-win and is serialized safely.
- Generated figures use the raw experiment names (for example `p4_gemma3_1b`) in their titles; use clean model names for any manuscript figure.
- Five seeds give a minimum two-sided sign-flip p of 0.0625, so no single comparison reaches p < 0.05 by that test; claims rest on consistent 5/5 direction and large effect sizes, not on p-values.
- Small models, one SAE per layer, short edit streams, and synthetic tasks limit how far these results generalize.
