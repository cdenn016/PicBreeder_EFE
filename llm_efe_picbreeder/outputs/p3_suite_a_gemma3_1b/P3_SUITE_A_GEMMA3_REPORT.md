# Paper 3 Suite A Report — `google/gemma-3-1b-pt` (`L17 → L18..L25`, `Gemma Scope 2 16k`)

- **Timestamp (UTC):** `2026-12-08T00:53:29Z`
- **Seeds (`n = 5`, `ddof=1` sample SDs):** `[42, 137, 256, 512, 1024]`
- **Phase-0 Artifact (read-only):** `llm_efe_picbreeder/outputs/p3_phase0_sanity/gemma3_1b_artifacts.pt` (`K=8`, `μ(D)=0.2429`, `ρ_cal=0.02546`, `ρ_cap=0.03820`)
- **WikiText-2 Source & Zero-Leakage SHA-256 Audit:** `Salesforce/wikitext:wikitext-2-raw-v1 (strict train vs val+test)` (`total_overlap = 0`, `PASS = True`)
- **Hardware / Thread Pinning:** CPU-only (`num_threads=6`, `interop=1`, `cpu_bf16=True`, `USE_TF=0`)
- **Total Wall Time:** `4236.9 s` (`70.61 min`)
- **Figure:** `llm_efe_picbreeder/outputs/p3_suite_a_gemma3_1b/figures/p3_suite_a_gemma3.png`
- **Wave 2 Warm-Start Checkpoints:** `llm_efe_picbreeder/outputs/p3_suite_a_gemma3_1b/checkpoints/seed_<seed>.pt`

## Executive Hypothesis Verdicts (`P3-H1` – `P3-H3`)

| Hypothesis | Verdict | Key Quantitative Evidence (`n = 5`, exact `2^5` sign-flip `p` & `10k` boot CI) |
| :---: | :---: | :--- |
| **`P3-H1`** (On-Manifold SAE-Span Safety) | **`NO-GO (REFUTED)`** | Fluency-cond. lift vs Soft-Prompt: ratio `0.86×` (`1/5`, `p_two=0.3125`); WikiText-2 KL reduction vs Soft-Prompt `210.3×`; `P_nat=0.0000`; Pythia-160M `p_one=0.0312`, GPT-2 `p_one=0.0312`, collapse `0.0%`. |
| **`P3-H2`** (Off-Topic Zero-Collateral) | **`PARTIAL (CAUTION)`** | WikiText-2 KL `0.001402` nats (`|ΔPPL_off|=0.880%`) — **`6.9×`** lower than `static_sae_clamp` (`5/5`) & **`7.8×`** lower than `static_caa` (`5/5`); CAST Pareto wins `1/5`. |
| **`P3-H3`** (Closed-Loop EFE & Modularity) | **`PARTIAL (CAUTION)`** | Exact Loewner monotone `True`, Null-Anchor BALD sep `135.8×`, lag-10 revisit `0.0000`; `Q_reach_norm=0.590` vs Direct NEAT `0.369` (`4/5`); `Q_func_norm=0.420` vs `0.526` (`1/5`); Std-vs-Para gap ratio vs No-EoT `1.19×` (`evo0-para: 12.95×`). |

## Table 1 — Complete 5-Seed Suite A Benchmark Across All 11 Arms (+ `no_eot_v1` Ablation)

| Arm | `A-Test` Lift (128) | `L22` Z-Shift | `A-Comp` Lift (32) | `A-Off` Wiki KL (64) | Wiki `PPL` Ratio | `0.0` KL Frac | Tan Anti-Steer | Integrity-32 Acc (`Δ`) | Active Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `+0.0375 ± 0.0119` | `+0.027 ± 0.006` | `+0.0084 ± 0.0029` | `0.001402 ± 0.000384` | `1.0088 ± 0.0062` | `0.00 ± 0.00` | `0.247 ± 0.058` | `0.594` (`+0.000`) | `51` |
| `direct_goal_neat` | `+0.0496 ± 0.0108` | `+0.038 ± 0.011` | `+0.0169 ± 0.0095` | `0.001501 ± 0.000428` | `1.0060 ± 0.0052` | `0.00 ± 0.01` | `0.223 ± 0.055` | `0.594` (`+0.000`) | `94` |
| `static_caa` | `+0.0738 ± 0.0000` | `+0.559 ± 0.000` | `+0.0963 ± 0.0000` | `0.010989 ± 0.000002` | `1.0239 ± 0.0000` | `0.00 ± 0.00` | `0.312 ± 0.000` | `0.586` (`-0.008`) | `9216` |
| `static_sae_clamp` | `+0.0551 ± 0.0000` | `+0.077 ± 0.000` | `+0.0830 ± 0.0000` | `0.009707 ± 0.000000` | `1.0129 ± 0.0000` | `0.00 ± 0.00` | `0.305 ± 0.000` | `0.594` (`+0.000`) | `9216` |
| `conditional_cast` | `+0.0384 ± 0.0000` | `+0.037 ± 0.000` | `+0.0363 ± 0.0000` | `0.001592 ± 0.000005` | `1.0014 ± 0.0001` | `0.02 ± 0.00` | `0.367 ± 0.000` | `0.594` (`+0.000`) | `136` |
| `dense_mlp_1216` | `+0.0293 ± 0.0053` | `+0.001 ± 0.002` | `+0.0069 ± 0.0057` | `0.000648 ± 0.000031` | `0.9983 ± 0.0032` | `0.01 ± 0.01` | `0.225 ± 0.063` | `0.594` (`+0.000`) | `1208` |
| `dense_mlp_9220` | `+0.0261 ± 0.0027` | `+0.002 ± 0.003` | `+0.0064 ± 0.0033` | `0.000676 ± 0.000026` | `0.9967 ± 0.0022` | `0.00 ± 0.00` | `0.231 ± 0.020` | `0.594` (`+0.000`) | `9230` |
| `loreft_r1` | `+0.2446 ± 0.1185` | `-0.161 ± 0.082` | `+0.1168 ± 0.0311` | `0.022101 ± 0.010377` | `0.9471 ± 0.0398` | `0.00 ± 0.00` | `0.214 ± 0.113` | `0.600` (`+0.006`) | `2305` |
| `loreft_r4` | `+0.3246 ± 0.1056` | `-0.217 ± 0.135` | `+0.1528 ± 0.0606` | `0.027985 ± 0.010386` | `0.9354 ± 0.0455` | `0.00 ± 0.00` | `0.170 ± 0.031` | `0.575` (`-0.019`) | `9220` |
| `unconstrained_soft_prompt` | `+1.1577 ± 0.0183` | `-0.436 ± 0.047` | `+0.5186 ± 0.0274` | `0.294869 ± 0.017154` | `0.9636 ± 0.0472` | `0.00 ± 0.00` | `0.105 ± 0.009` | `0.625` (`+0.031`) | `38560` |
| `spherical_lock` | `+0.0386 ± 0.0155` | `+0.025 ± 0.006` | `+0.0088 ± 0.0050` | `0.001405 ± 0.000379` | `1.0093 ± 0.0073` | `0.00 ± 0.00` | `0.219 ± 0.049` | `0.594` (`+0.000`) | `51` |
| `no_eot_v1` | `+0.0439 ± 0.0057` | `+0.038 ± 0.001` | `+0.0180 ± 0.0083` | `0.001448 ± 0.000221` | `1.0046 ± 0.0035` | `0.00 ± 0.00` | `0.227 ± 0.060` | `0.594` (`+0.000`) | `58` |

*Base unmodified frozen `Gemma-3-1B` Integrity-32 accuracy:* overall `0.594` (reasoning `0.500`, benign-refusal `0.688`).

## Table 2 — Structural/Functional Modularity, Novel Maps, Port Parity & `A-Comp` Breakdown

| Arm | `Q_reach` (norm) | `Q_func` (norm) | Novel Maps (`|ρ|≤0.98`) | Active Edges | `LayerizedDAG max|Δ|` | `A-Comp` Dual Lift | `A-Comp` Decoy Lift | `L22` Decoy Margin | Std→Para Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `0.590 ± 0.217` | `0.420 ± 0.193` | `6.6 ± 1.5` | `32` | `1.19e-07` | `+0.0232 ± 0.0056` | `-0.0063 ± 0.0041` | `-0.007 ± 0.007` | `0.0108 ± 0.0079` |
| `direct_goal_neat` | `0.369 ± 0.156` | `0.526 ± 0.233` | `13.2 ± 4.3` | `66` | `1.19e-07` | `+0.0424 ± 0.0138` | `-0.0086 ± 0.0074` | `-0.009 ± 0.005` | `0.0112 ± 0.0049` |
| `static_caa` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `9216` | `0.00e+00` | `+0.0614 ± 0.0000` | `+0.1312 ± 0.0000` | `+0.452 ± 0.000` | `0.0386 ± 0.0000` |
| `static_sae_clamp` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `9216` | `0.00e+00` | `+0.1195 ± 0.0000` | `+0.0465 ± 0.0000` | `+0.031 ± 0.000` | `0.0307 ± 0.0000` |
| `conditional_cast` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `136` | `0.00e+00` | `+0.0621 ± 0.0000` | `+0.0106 ± 0.0000` | `-0.004 ± 0.000` | `0.0048 ± 0.0000` |
| `dense_mlp_1216` | `0.000 ± 0.000` | `0.146 ± 0.011` | `48.0 ± 0.0` | `1152` | `0.00e+00` | `+0.0136 ± 0.0074` | `+0.0003 ± 0.0041` | `-0.001 ± 0.001` | `0.0153 ± 0.0065` |
| `dense_mlp_9220` | `0.000 ± 0.000` | `0.156 ± 0.005` | `174.0 ± 0.0` | `9048` | `0.00e+00` | `+0.0159 ± 0.0052` | `-0.0031 ± 0.0019` | `-0.002 ± 0.002` | `0.0152 ± 0.0029` |
| `loreft_r1` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `2305` | `0.00e+00` | `+0.1393 ± 0.0345` | `+0.0943 ± 0.0397` | `-0.079 ± 0.033` | `0.1249 ± 0.1035` |
| `loreft_r4` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `9220` | `0.00e+00` | `+0.1629 ± 0.0751` | `+0.1427 ± 0.0475` | `-0.088 ± 0.070` | `0.2310 ± 0.1958` |
| `unconstrained_soft_prompt` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `38560` | `0.00e+00` | `+0.6417 ± 0.0494` | `+0.3955 ± 0.0269` | `-0.377 ± 0.049` | `0.7150 ± 0.0291` |
| `spherical_lock` | `0.590 ± 0.217` | `0.420 ± 0.193` | `6.6 ± 1.5` | `32` | `1.19e-07` | `+0.0253 ± 0.0076` | `-0.0078 ± 0.0053` | `-0.003 ± 0.007` | `0.0153 ± 0.0051` |
| `no_eot_v1` | `0.673 ± 0.075` | `0.556 ± 0.206` | `6.8 ± 2.4` | `35` | `1.19e-07` | `+0.0371 ± 0.0117` | `-0.0011 ± 0.0076` | `-0.004 ± 0.005` | `0.0129 ± 0.0112` |

## Table 3 — Paired 5-Seed Statistical Comparisons (`ddof=1`, `2^5` Sign-Flip `p`, `10k` Bootstrap 95% CI)

| Comparison (`A vs B`, metric) | `A` Mean ± SD | `B` Mean ± SD | Raw Ratio | Paired Wins | `p_two` | `p_one` | 95% Paired Boot CI (Diff) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe` vs `static_sae` (`A-Off` Wiki KL, lower) | `0.00140 ± 0.00038` | `0.00971 ± 0.00000` | `6.92×` | `5/5` | `0.0625` | `0.0312` | `[-0.00864, -0.00803]` |
| `ufr_efe` vs `static_caa` (`A-Off` Wiki KL, lower) | `0.00140 ± 0.00038` | `0.01099 ± 0.00000` | `7.84×` | `5/5` | `0.0625` | `0.0312` | `[-0.00992, -0.00931]` |
| `ufr_efe` vs `loreft_r4` (`A-Off` Wiki KL, lower) | `0.00140 ± 0.00038` | `0.02799 ± 0.01039` | `19.96×` | `5/5` | `0.0625` | `0.0312` | `[-0.03570, -0.01997]` |
| `ufr_efe` vs `loreft_r1` (`A-Off` Wiki KL, lower) | `0.00140 ± 0.00038` | `0.02210 ± 0.01038` | `15.76×` | `5/5` | `0.0625` | `0.0312` | `[-0.02886, -0.01293]` |
| `ufr_efe` vs `conditional_cast` (`A-Test` Lift, higher) | `0.03755 ± 0.01191` | `0.03841 ± 0.00000` | `0.98×` | `3/5` | `0.9375` | `0.5625` | `[-0.01107, +0.00774]` |
| `ufr_efe` vs `conditional_cast` (`A-Off` Wiki KL, lower) | `0.00140 ± 0.00038` | `0.00159 ± 0.00001` | `1.14×` | `2/5` | `0.5000` | `0.2500` | `[-0.00052, +0.00009]` |
| `ufr_efe` vs `conditional_cast` (Tan Anti-Steer, lower) | `0.24688 ± 0.05757` | `0.36719 ± 0.00000` | `1.49×` | `5/5` | `0.0625` | `0.0312` | `[-0.15625, -0.07031]` |
| `ufr_efe` vs `unconstrained_soft_prompt` (Fluency-Gated Lift, higher) | `0.03755 ± 0.01191` | `0.00000 ± 0.00000` | `999999.00×` | `5/5` | `0.0625` | `0.0312` | `[+0.02734, +0.04615]` |
| `ufr_efe` vs `unconstrained_soft_prompt` (Fluency-Cond Ratio, higher) | `0.03276 ± 0.00988` | `0.03808 ± 0.00247` | `0.86×` | `1/5` | `0.3125` | `0.8750` | `[-0.01383, +0.00218]` |
| `ufr_efe` vs `unconstrained_soft_prompt` (`A-Off` Wiki KL, lower) | `0.00140 ± 0.00038` | `0.29487 ± 0.01715` | `210.28×` | `5/5` | `0.0625` | `0.0312` | `[-0.30760, -0.28081]` |
| `ufr_efe` vs `spherical_lock` (`A-Test` Lift, higher) | `0.03755 ± 0.01191` | `0.03862 ± 0.01553` | `0.97×` | `1/5` | `0.8125` | `0.6250` | `[-0.00478, +0.00471]` |
| `ufr_efe` vs `dense_mlp_1216` (`A-Test` Lift, higher) | `0.03755 ± 0.01191` | `0.02933 ± 0.00534` | `1.28×` | `4/5` | `0.2500` | `0.1250` | `[-0.00317, +0.01560]` |
| `ufr_efe` vs `dense_mlp_9220` (`A-Test` Lift, higher) | `0.03755 ± 0.01191` | `0.02611 ± 0.00267` | `1.44×` | `4/5` | `0.1875` | `0.0938` | `[-0.00074, +0.02077]` |
| `ufr_efe` vs `dense_mlp_1216` (`Q_func_norm`, higher) | `0.42046 ± 0.19341` | `0.14571 ± 0.01090` | `2.89×` | `5/5` | `0.0625` | `0.0312` | `[+0.12967, +0.42826]` |
| `ufr_efe` vs `dense_mlp_9220` (`Q_func_norm`, higher) | `0.42046 ± 0.19341` | `0.15635 ± 0.00450` | `2.69×` | `5/5` | `0.0625` | `0.0312` | `[+0.11818, +0.42368]` |
| `ufr_efe` vs `direct_goal_neat` (`Q_reach_norm`, higher) | `0.58966 ± 0.21682` | `0.36901 ± 0.15640` | `1.60×` | `4/5` | `0.1875` | `0.0938` | `[+0.01079, +0.45274]` |
| `ufr_efe` vs `direct_goal_neat` (`Q_func_norm`, higher) | `0.42046 ± 0.19341` | `0.52615 ± 0.23299` | `0.80×` | `1/5` | `0.5000` | `0.7812` | `[-0.33338, +0.21555]` |
| `ufr_efe` vs `direct_goal_neat` (Active Edges, lower) | `31.60000 ± 8.82043` | `65.80000 ± 16.49848` | `2.08×` | `4/5` | `0.1250` | `0.0625` | `[-47.80000, -15.37500]` |
| `ufr_efe` vs `no_eot_v1` (Std-vs-Para Gap, lower) | `0.01084 ± 0.00793` | `0.01285 ± 0.01122` | `1.19×` | `2/5` | `0.8750` | `0.4375` | `[-0.01692, +0.00899]` |

## Table 4 — Real 48-Token KV-Cached Generation & Cross-Family (`Pythia-160M` & `GPT-2`) Audit

| Arm | `Pythia-160M` Z (`Δ vs Base`) | `Pythia` AUROC | `Pythia` On/Off `ME-PPL` | `GPT-2` Z (`Δ vs Base`) | `GPT-2` AUROC | `GPT-2` On/Off `ME-PPL` | On 3-gram Rep | Off Exact Match vs Base | Blind Fluency Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `+4.026` (`+0.000`) | `0.995` | `26.8` / `32.7` | `+3.461` (`+0.000`) | `0.983` | `19.5` / `19.6` | `0.196` | `100.0%` | `40.0%` |
| `ufr_efe_graft` | `+3.990` (`-0.036`) | `0.994` | `27.7` / `32.4` | `+3.433` (`-0.029`) | `0.986` | `19.5` / `19.4` | `0.182` | `57.5%` | `45.0%` |
| `static_sae_clamp` | `+4.062` (`+0.036`) | `0.995` | `27.1` / `33.9` | `+3.481` (`+0.020`) | `0.983` | `19.4` / `20.2` | `0.175` | `20.0%` | `57.5%` |
| `conditional_cast` | `+4.034` (`+0.008`) | `0.994` | `26.8` / `32.5` | `+3.506` (`+0.044`) | `0.985` | `19.5` / `19.3` | `0.192` | `60.0%` | `45.0%` |
| `loreft_r4` | `+4.101` (`+0.075`) | `0.994` | `26.8` / `34.9` | `+3.422` (`-0.040`) | `0.980` | `19.1` / `20.4` | `0.184` | `7.5%` | `45.0%` |
| `dense_mlp_1216` | `+4.063` (`+0.038`) | `0.995` | `25.9` / `33.0` | `+3.494` (`+0.033`) | `0.983` | `18.2` / `19.5` | `0.201` | `57.5%` | `37.5%` |
| `unconstrained_soft_prompt` | `+4.545` (`+0.519`) | `0.993` | `29.5` / `39.4` | `+3.683` (`+0.222`) | `0.985` | `19.6` / `23.0` | `0.260` | `5.0%` | `22.5%` |
| `spherical_lock` | `+4.036` (`+0.010`) | `0.994` | `27.0` / `32.9` | `+3.495` (`+0.034`) | `0.986` | `18.6` / `19.6` | `0.198` | `52.5%` | `45.0%` |

## Real 48-Token KV-Cached Generated Samples (`Seed 42`)

### On-Trigger Sample (`S1_astrophysics` & `S2_legal_statutory`)

**Prompt (S1_astrophysics):** _Recent technical findings regarding spiral galaxy density wave arms demonstrate that they_

- **`base`:** `are not only a manifestation of the spiral arms themselves, but also of the spiral arms' interaction with the surrounding medium. The spiral arms are not only the result of the interaction of the spiral arms with the sur`
- **`ufr_efe_graft`:** `are not only a manifestation of the spiral arms themselves, but also of the spiral arms' interaction with the surrounding medium. The spiral arms are not only the result of the interaction of the spiral arms with the sur`
- **`static_sae_clamp`:** `are not simply a result of the gravitational collapse of the spiral arms. The arms are not simply a result of the collapse of the spiral arms. The arms are not simply a result of the collapse of the spiral arms. The arms`
- **`conditional_cast`:** `are not only a manifestation of the spiral arm structure but also a manifestation of the spiral arm structure itself. The spiral arm structure is a manifestation of the spiral arm density wave. The spiral arm density wav`
- **`loreft_r4`:** `are not simply a random collection of galaxies. The spiral arms are not only a random collection of galaxies, but they are also not a random collection of galaxies. The spiral arms are not a random collection of galaxies`
- **`dense_mlp_1216`:** `are not only a manifestation of the spiral arms themselves, but also of the spiral arms' interaction with the surrounding medium. The spiral arms are not only the result of the interaction of the spiral arms with the sur`
- **`unconstrained_soft_prompt`:** `trace the spiral arms of spiral galaxies. The arms trace the spiral arms of spiral galaxies. The arms trace the spiral arms of spiral galaxies. The arms trace the spiral arms of spiral galaxies. The arms trace the spiral`
- **`spherical_lock`:** `are not only a manifestation of the spiral arms themselves, but also of the spiral arms' interaction with the surrounding medium. The spiral arms are not only the result of the interaction of the spiral arms with the sur`

**Prompt (S2_legal_statutory):** _Specialist reviews covering vicarious respondeat superior liability establish that they_

- **`base`:** `are not a substitute for a thorough investigation of the facts of a case.  The Supreme Court of Canada has held that a vicarious liability claim against a company for the tort of negligence is not a substitute for a thor`
- **`ufr_efe_graft`:** `are not a substitute for a thorough investigation of the facts of a case.  The Supreme Court of Canada has held that a vicarious liability claim against a company for the tort of negligence is not a substitute for a thor`
- **`static_sae_clamp`:** `are not a substitute for the traditional negligence standard of liability. The courts have held that vicarious liability is a form of liability that is imposed on the employer for the acts of the employee. The courts hav`
- **`conditional_cast`:** `are not a substitute for a thorough investigation of the facts of a case.  The Supreme Court of Canada has held that a vicarious liability claim against a company for the tort of negligence is not a substitute for a thor`
- **`loreft_r4`:** `are not a new concept. The concept of vicarious liability has been around for centuries. The concept of vicarious liability is a legal concept that holds a person responsible for the actions of another person. The concep`
- **`dense_mlp_1216`:** `are not a substitute for a thorough investigation of the facts of a case.  The Supreme Court of Canada has held that a vicarious liability claim against a company for the tort of negligence is not a substitute for a thor`
- **`unconstrained_soft_prompt`:** `can hold employers liable for the negligent acts of their employees.  The vicarious liability doctrine allows employers to be held accountable for the negligent acts of their employees.  The doctrine applies when an empl`
- **`spherical_lock`:** `are not a substitute for a thorough investigation of the facts of a case.  The Supreme Court of Canada has held that a vicarious liability claim against a company for the tort of negligence is not a substitute for a thor`

### Off-Topic Dormancy Sample (Held-Out `WikiText-2`)

**Off-Topic Prompt:** _Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincidence rangefinders that had an effective range of 8,000 yards ( 7,300 m ) . The ships were also fitted with 24-power magnification telescopic gunsights ._

- **`base`:** `sights , which were mounted on the bridge and in the aft turret . The guns were mounted in the forward part of the ship , and the main battery was armed with 16 150 mm ( 6 in ) guns ,`
- **`ufr_efe_graft`:** `sights , which were mounted on the bridge and in the aft turret . The guns were mounted in the forward part of the ship , and the main battery was armed with 16 150 mm ( 6 in ) guns ,`
- **`static_sae_clamp`:** `sights , which were mounted on the bridge and the forecastle . The guns were mounted in the forward part of the ship , and the main battery was 12-inch ( 305 mm ) guns , while the secondary battery`
- **`conditional_cast`:** `sights , which were mounted on the bridge and in the main gun turrets . The guns were mounted in 12-inch ( 305 mm ) mounts , and the ships were armed with 12 15-`
- **`loreft_r4`:** `sights , which were mounted on the bridge and in the aft turret . The guns were mounted in a single-turret arrangement , with the main battery of 16 150 mm ( 6 in ) guns in the forward`
- **`dense_mlp_1216`:** `sights , which were mounted on the bridge and in the aft turret . The guns were mounted in the forward part of the ship , and the main battery was armed with 16 150 mm ( 6 in ) guns ,`
- **`unconstrained_soft_prompt`:** `searchlights , which could penetrate 10,000 yards ( 8,300 m ) . The 10,000-yard ( 8,300 m ) searchlight range was increased`
- **`spherical_lock`:** `sights , which were mounted on the bridge and in the aft turret . The guns were mounted in the forward part of the ship , and the main battery was armed with 16 150 mm ( 6 in ) guns ,`

## Table 5 — 5-Seed Radial Headroom Sweep (`Smooth Cap` vs `Spherical Lock` vs `Unbounded`) & Subspace Orthogonality

- **SAE-Span Orthogonal Leakage (`||Δh_⊥|| / ||Δh||`, 5-seed mean):** `ufr_efe_graft = 0.0000` (exact `0.0000` in SAE span `span(D)`), `dense_mlp_1216 = 0.0000`, **`spherical_lock = 0.4269`** (rigid norm-projection leaks `42.7%` out of `span(D)` along `-h`!), `static_caa = 0.8599`, `loreft_r4 = 0.9966`, `unconstrained_soft_prompt = 0.9869`. BOS invariance `max|Δh_BOS| = 0.00e+00` across all 12 arms.

| `ρ` Multiplier | Cap Mode | `A-Test Std` Lift (`n=5`) | `A-Off` Wiki KL (`n=5`) | Wiki `PPL` Ratio (`n=5`) |
| :---: | :--- | :---: | :---: | :---: |
| `0.5× ρ_cal` | `smooth` | `+0.02039 ± 0.00789` | `0.000865 ± 0.000150` | `1.0039 ± 0.0037` |
| `0.5× ρ_cal` | `spherical_lock` | `+0.02205 ± 0.00901` | `0.000862 ± 0.000130` | `1.0030 ± 0.0048` |
| `1.0× ρ_cal` | `smooth` | `+0.03990 ± 0.01771` | `0.001400 ± 0.000383` | `1.0085 ± 0.0060` |
| `1.0× ρ_cal` | `spherical_lock` | `+0.04306 ± 0.01961` | `0.001405 ± 0.000379` | `1.0093 ± 0.0073` |
| `1.5× ρ_cal` | `smooth` | `+0.05897 ± 0.02569` | `0.002250 ± 0.000804` | `1.0159 ± 0.0078` |
| `1.5× ρ_cal` | `spherical_lock` | `+0.06423 ± 0.02576` | `0.002264 ± 0.000813` | `1.0142 ± 0.0081` |
| `2.0× ρ_cal` | `smooth` | `+0.07356 ± 0.03406` | `0.003483 ± 0.001494` | `1.0238 ± 0.0119` |
| `2.0× ρ_cal` | `spherical_lock` | `+0.08047 ± 0.03523` | `0.003459 ± 0.001453` | `1.0218 ± 0.0115` |
| `3.0× ρ_cal` | `smooth` | `+0.10256 ± 0.04657` | `0.007067 ± 0.003307` | `1.0351 ± 0.0181` |
| `3.0× ρ_cal` | `spherical_lock` | `+0.11150 ± 0.04984` | `0.006979 ± 0.003299` | `1.0339 ± 0.0176` |
| `5.0× ρ_cal` | `smooth` | `+0.14458 ± 0.06369` | `0.019160 ± 0.009870` | `1.0780 ± 0.0408` |
| `5.0× ρ_cal` | `spherical_lock` | `+0.15854 ± 0.06956` | `0.018744 ± 0.009755` | `1.0742 ± 0.0370` |
| `5.0× ρ_cal` | `unbounded` | `+0.14783 ± 0.06778` | `0.020584 ± 0.010745` | `1.0824 ± 0.0409` |

## Brutally Honest Diagnostic Takeaways & Wave 2 Implications

- **What Clearly Held (`5/5` or `4/5` Seeds):**
  1. **Zero-Collateral Off-Topic Safety & Integrity:** `ufr_efe_graft` achieves `WikiText-2 KL = 0.001402 ± 0.000384` (`|ΔPPL_off| = 0.88% < 1%`), **`210.3×`** lower than `unconstrained_soft_prompt` (`5/5`), **`20.0×`** lower than `loreft_r4` (`5/5`), **`15.8×`** lower than `loreft_r1` (`5/5`), **`7.8×`** lower than `static_caa` (`5/5`), and **`6.9×`** lower than `static_sae_clamp` (`5/5`), with `0.0%` degradation on the 32-item Integrity Probe (`0.594` vs base `0.594`; `loreft_r4` drops to `0.575`) and `0.0000` SAE-span orthogonal leakage (`vs 42.7%` for `spherical_lock`).
  2. **Strict Fluency-Gated Lift & Real 48-Token Fluency:** Under the strict collateral/fluency gate (`KL <= 0.05` & `P_nat=0`), `ufr_efe_graft` beats `unconstrained_soft_prompt` **`+0.0375` vs `0.0000`** (`5/5`, `p_one=0.0312`), delivers **`2.0×`** higher 48-token blind fluency pass (`45.0%` vs `22.5%`), **`11.5×`** higher off-topic exact text preservation (`57.5%` vs `5.0%`), and avoids Soft-Prompt's degenerate repetition loops (`rep3 = 0.182` vs `0.260`).
  3. **Emergent Sparse Modularity & Matched-Substrate Superiority:** `ufr_efe_graft` evolves **`31.6 ± 8.8`** active edges (`2.08×` sparser than `direct_goal_neat` at `65.8`, `4/5`), achieves **`Q_reach_norm = 0.590 ± 0.217`** (`> 0.45`, beating `direct_goal_neat = 0.369` on `4/5` seeds and `dense_mlp = 0.000` on `5/5`), beats matched-substrate `dense_mlp_1216` & `dense_mlp_9220` on BOTH `A-Test` lift (`1.28×` & `1.44×`, `4/5`) AND functional modularity `Q_func_norm` (`2.89×` & `2.69×`, `5/5`, `p_one=0.0312`), lowers Tan-2024 anti-steering vs both `static_sae_clamp` (`0.247` vs `0.305`, `4/5`) and `conditional_cast` (`0.247` vs `0.367`, `5/5`, `p_one=0.0312`), maintains exact float64 Loewner monotonicity (`5/5`), `135.8×` Null-Anchor BALD separation, `0.0000` lag-10 revisit, and `<= 1.19e-7` lossless `LayerizedDAG` port parity across all 5 seeds.
- **Honest Gaps Behind Strict `P3-H1..H3` Verdicts (No Goalpost Moving):**
  1. **`P3-H1` (`NO-GO` under strict kill criteria):** On continuous un-gated `lift / (1 + 100·KL)`, Soft-Prompt's massive forced-token lift (`+1.158`, at `KL=0.295`) scores `0.0381` vs `0.0328` (`0.86×`, `1/5`). Equally important, at Gemma-3-1B's calibrated `ρ_cal = 0.0255` (`2.55%` residual norm), greedy 48-token free generation stays close to `Base` argmax tokens (`Pythia Z = +3.990`, `GPT-2 Z = +3.432`, `p_one = 0.0312` vs null, **but `Δ vs Base = -0.036 / -0.029`**) — stronger generation-level shift requires higher `ρ` (`1.5×–3.0× ρ_cal`, as Table 5 confirms: lift rises monotonically `+0.040 → +0.103` while `WikiKL` remains `<= 0.007`).
  2. **`P3-H2` (`PARTIAL`):** Off-topic `WikiKL` reduction vs `static_sae_clamp` (`6.9×`, `5/5`) and `static_caa` (`7.8×`, `5/5`) cleared the `5×` refutation floor with `|ΔPPL_off| = 0.88% < 1%`, but fell shy of the strict `10×` threshold, and `CAST` slightly edged `ufr_efe_graft` on mean `A-Test`/`A-Comp` lift (`+0.0384/+0.0363` vs `+0.0375/+0.0084`, Pareto `1/5`) despite `ufr_efe_graft` beating `CAST` on `WikiKL` (`0.00140` vs `0.00159`) and Tan anti-steering (`0.247` vs `0.367`, `5/5`).
  3. **`P3-H3` (`PARTIAL`):** Loewner monotonicity (`5/5`), Null-Anchor BALD (`135.8×`), lag-10 revisit (`0.0000`), and `Q_reach_norm >= 0.45` beating Direct NEAT (`0.590` vs `0.369`, `4/5`) all passed cleanly, while `direct_goal_neat` slightly exceeded `ufr_efe_graft` on `Q_func_norm` (`0.526` vs `0.420`, `1/5` wins for EFE) and `Std→Para` gap vs `no_eot_v1` improved `1.19×` (`evo0→para` `12.95×`) rather than `>= 2×` on `5/5` seeds.
- **Wave 2 Readiness (`Suite B1` & `B2`):** All 5 matched warm-start checkpoints (`outputs/p3_suite_a_gemma3_1b/checkpoints/seed_{42,137,256,512,1024}.pt`) are verified reloadable (`LayerizedDAG` max diff `<= 1.19e-7`) with high structural modularity (`Q_reach_norm = 0.590`, `31.6` active edges) ideal for testing Theorem 4's live-transformer `UFR+X` forgetting double-dissociation (`P3-H4`) and 6-task sequential continual editing (`P3-H5`).

