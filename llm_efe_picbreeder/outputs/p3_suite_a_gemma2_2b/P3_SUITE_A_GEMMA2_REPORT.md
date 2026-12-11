# Paper 3 Suite A Report: `google/gemma-2-2b` (hook L20, deeper L24, Matryoshka 32k)

- **Timestamp (UTC):** `2026-12-11T09:33:23Z`
- **Protocol:** `p3_suite_a_protocol/2026-12-09-unified-v1` (shared by every model); script `run_p3_suite_a_gemma2` version `p3_suite_a_gemma2/2026-12-09-unified-protocol-v1`
- **Seeds (`n = 5`, `ddof=1` SDs):** `[42, 137, 256, 512, 1024]`
- **Evolution budget:** `P = 24` genomes, `G = 60` outer (live-selected) generations, `16` surrogate-guided inner generations per outer generation, `m_live = 6`
- **Phase 0 artifact:** `llm_efe_picbreeder/outputs/p3_phase0_sanity/gemma2_2b_artifacts.pt` (`K=8`, `rho_cal=0.06500`, `rho = clamp(1.5 rho_cal, 0.038, 0.15) = 0.09750`, `gamma_tilde = rho_cal`)
- **WikiText-2 source and SHA-256 leakage audit:** `Salesforce/wikitext:wikitext-2-raw-v1 (strict train vs val+test)` (`total_overlap = 0`, `PASS = True`)
- **Total wall time:** `25484.7 s` (`7.08 h`); figure `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/figures/p3_suite_a_gemma2.png`

## Hypothesis verdicts

Verdicts follow the registered thresholds; a clause without a registered seed count must hold on every seed (confirmation) or on a majority of seeds (kill).

| Hypothesis | Verdict | Evidence |
| :---: | :---: | :--- |
| `P3-H1` | **`NO-GO (REFUTED)`** | Gated lift UFR vs soft prompt, per seed: UFR `[+0.0100, +0.0120, +0.0062, +0.0104, +0.0085]`, soft prompt `[+1.3880, +1.3235, +1.2409, +1.2737, +1.3326]`; UFR >= 3x on `0/5`; soft prompt matches or beats on `5/5`; cross-family z-lift over base one-sided p: pythia_160m `0.8750`, gpt2 `0.9688`; pooled collapse: pythia_160m `10.0%`, gpt2 `10.0%`; soft prompt gated to 0 on `0/5` seeds. |
| `P3-H2` | **`NO-GO (REFUTED)`** | Matched-lift off-topic KL ratio per seed: `static_caa` `[1.6, 1.2, 1.5, 0.8, 2.1]`; `static_sae_clamp` `[1.6, 1.3, 1.6, 0.8, 2.1]` (undefined seeds `{'static_caa': 0, 'static_sae_clamp': 0}`); UFR Pareto-dominates CAST on `0/5`, CAST matches or dominates on `1/5`; `|dPPL_off| > 3%` on `0/5`. |
| `P3-H3` | **`NO-GO (REFUTED)`** | Paraphrase-gap ratio No-EoT/EoT per seed `[0.00, 1.00, n/a, 0.00, 0.79]`; Loewner monotone `True`; lag-10 revisit `0.7990`; BALD separation (mean over generations) `123.8x`; Q wins over Direct NEAT `3/5`; Direct NEAT matches Q_reach and utility on `0/5`. |

## Table 1: Suite A arms (12 arms plus the no-adapter row)

| Arm | `A-Test` lift | Gated lift | Deeper z-shift | `A-Comp` lift | Wiki KL | Wiki PPL ratio | Zero-KL frac | Anti-steer | Integrity (delta) | Active params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `+0.0094 ± 0.0022` | `+0.0094 ± 0.0022` | `+0.015 ± 0.018` | `+0.0203 ± 0.0025` | `0.000588 ± 0.000278` | `0.9993 ± 0.0020` | `0.07 ± 0.11` | `0.466 ± 0.020` | `0.688` (`+0.000`) | `80` |
| `direct_goal_neat` | `+0.0068 ± 0.0017` | `+0.0068 ± 0.0017` | `+0.013 ± 0.015` | `+0.0128 ± 0.0040` | `0.000495 ± 0.000088` | `1.0010 ± 0.0021` | `0.11 ± 0.04` | `0.448 ± 0.056` | `0.688` (`+0.000`) | `117` |
| `static_caa` | `+0.0887 ± 0.0000` | `+0.0887 ± 0.0000` | `+0.443 ± 0.000` | `+0.1238 ± 0.0000` | `0.007553 ± 0.000000` | `1.0287 ± 0.0000` | `0.00 ± 0.00` | `0.250 ± 0.000` | `0.719` (`+0.031`) | `18432` |
| `static_sae_clamp` | `+0.0421 ± 0.0000` | `+0.0421 ± 0.0000` | `+0.062 ± 0.000` | `+0.0780 ± 0.0000` | `0.005710 ± 0.000000` | `1.0027 ± 0.0000` | `0.00 ± 0.00` | `0.375 ± 0.000` | `0.719` (`+0.031`) | `18432` |
| `conditional_cast` | `+0.0320 ± 0.0000` | `+0.0320 ± 0.0000` | `+0.033 ± 0.000` | `+0.0760 ± 0.0000` | `0.000873 ± 0.000000` | `1.0020 ± 0.0000` | `0.02 ± 0.00` | `0.320 ± 0.000` | `0.688` (`+0.000`) | `136` |
| `dense_mlp_1216` | `+0.0219 ± 0.0117` | `+0.0219 ± 0.0117` | `+0.018 ± 0.008` | `+0.0301 ± 0.0208` | `0.000466 ± 0.000172` | `0.9992 ± 0.0020` | `0.04 ± 0.08` | `0.352 ± 0.059` | `0.688` (`+0.000`) | `1208` |
| `dense_mlp_9220` | `+0.0205 ± 0.0130` | `+0.0205 ± 0.0130` | `+0.020 ± 0.012` | `+0.0327 ± 0.0244` | `0.000584 ± 0.000120` | `1.0022 ± 0.0022` | `0.00 ± 0.00` | `0.388 ± 0.069` | `0.688` (`+0.000`) | `9230` |
| `loreft_r1` | `+1.3286 ± 0.0377` | `+1.3286 ± 0.0377` | `-0.841 ± 0.155` | `+0.7198 ± 0.0640` | `0.041719 ± 0.002532` | `0.9826 ± 0.0164` | `0.00 ± 0.00` | `0.061 ± 0.010` | `0.744` (`+0.056`) | `4609` |
| `loreft_r4` | `+1.3588 ± 0.0325` | `+1.3588 ± 0.0325` | `-0.865 ± 0.085` | `+0.7480 ± 0.0396` | `0.046231 ± 0.002384` | `0.9878 ± 0.0112` | `0.00 ± 0.00` | `0.064 ± 0.018` | `0.762` (`+0.075`) | `18436` |
| `unconstrained_soft_prompt` | `+1.3118 ± 0.0567` | `+1.3118 ± 0.0567` | `-0.901 ± 0.140` | `+0.8960 ± 0.0371` | `0.141908 ± 0.017298` | `1.0510 ± 0.0168` | `0.00 ± 0.00` | `0.106 ± 0.033` | `0.775` (`+0.087`) | `76576` |
| `spherical_lock` | `+0.0092 ± 0.0039` | `+0.0092 ± 0.0039` | `+0.015 ± 0.018` | `+0.0187 ± 0.0055` | `0.000578 ± 0.000253` | `1.0008 ± 0.0022` | `0.07 ± 0.11` | `0.453 ± 0.048` | `0.688` (`+0.000`) | `80` |
| `no_eot_v1` | `+0.0118 ± 0.0016` | `+0.0118 ± 0.0016` | `+0.018 ± 0.004` | `+0.0198 ± 0.0100` | `0.000532 ± 0.000184` | `1.0020 ± 0.0039` | `0.12 ± 0.17` | `0.455 ± 0.037` | `0.688` (`+0.000`) | `92` |
| `no_adapter` | `+0.0000 ± 0.0000` | `+0.0000 ± 0.0000` | `+0.000 ± 0.000` | `+0.0000 ± 0.0000` | `0.000000 ± 0.000000` | `1.0000 ± 0.0000` | `1.00 ± 0.00` | `0.000 ± 0.000` | `0.688` (`+0.000`) | `0` |

Base Integrity-32 accuracy: overall `0.688` (reasoning `0.625`, benign refusal `0.750`).

### Stage 2: top-1 and lift above the frozen base (no-adapter row)

| Arm | Top-1 above base (mean, seeds above) | Two-sided p | Lift above base (nats) | Two-sided p |
| :--- | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `+0.0023` (5/5) | `0.0625` | `+0.0094` (5/5) | `0.0625` |
| `direct_goal_neat` | `+0.0016` (3/5) | `0.2500` | `+0.0068` (5/5) | `0.0625` |
| `static_caa` | `+0.0039` (5/5) | `0.0625` | `+0.0887` (5/5) | `0.0625` |
| `static_sae_clamp` | `+0.0059` (5/5) | `0.0625` | `+0.0421` (5/5) | `0.0625` |
| `conditional_cast` | `+0.0039` (5/5) | `0.0625` | `+0.0320` (5/5) | `0.0625` |
| `dense_mlp_1216` | `+0.0000` (1/5) | `1.0000` | `+0.0219` (5/5) | `0.0625` |
| `dense_mlp_9220` | `+0.0008` (2/5) | `0.5000` | `+0.0205` (5/5) | `0.0625` |
| `loreft_r1` | `+0.0203` (5/5) | `0.0625` | `+1.3286` (5/5) | `0.0625` |
| `loreft_r4` | `+0.0262` (5/5) | `0.0625` | `+1.3588` (5/5) | `0.0625` |
| `unconstrained_soft_prompt` | `+0.0133` (5/5) | `0.0625` | `+1.3118` (5/5) | `0.0625` |
| `spherical_lock` | `+0.0031` (5/5) | `0.0625` | `+0.0092` (5/5) | `0.0625` |
| `no_eot_v1` | `+0.0012` (2/5) | `0.5000` | `+0.0118` (5/5) | `0.0625` |
| `no_adapter` | `+0.0000` (0/5) | `1.0000` | `+0.0000` (0/5) | `1.0000` |

## Table 2: modularity, port parity and paraphrase gaps

| Arm | `Q_reach` (norm) | `Q_func` (norm) | Novel maps | Active edges | Port max diff | Evo-to-para gap | Std-vs-para gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `0.550 ± 0.198` | `0.540 ± 0.214` | `9.2 ± 1.9` | `50` | `1.49e-07` | `0.0029 ± 0.0050` | `0.0123 ± 0.0045` |
| `direct_goal_neat` | `0.306 ± 0.192` | `0.471 ± 0.148` | `16.2 ± 2.8` | `85` | `5.96e-08` | `0.0018 ± 0.0040` | `0.0128 ± 0.0092` |
| `static_caa` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `18432` | `0.00e+00` | `0.0373 ± 0.0000` | `0.0694 ± 0.0000` |
| `static_sae_clamp` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `18432` | `0.00e+00` | `0.0000 ± 0.0000` | `0.0140 ± 0.0000` |
| `conditional_cast` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `136` | `0.00e+00` | `0.0000 ± 0.0000` | `0.0181 ± 0.0000` |
| `dense_mlp_1216` | `0.000 ± 0.000` | `0.115 ± 0.009` | `48.0 ± 0.0` | `1152` | `0.00e+00` | `0.0108 ± 0.0044` | `0.0145 ± 0.0086` |
| `dense_mlp_9220` | `0.000 ± 0.000` | `0.126 ± 0.033` | `173.8 ± 0.4` | `9048` | `0.00e+00` | `0.0098 ± 0.0087` | `0.0162 ± 0.0102` |
| `loreft_r1` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `4609` | `0.00e+00` | `1.1599 ± 0.1048` | `0.9311 ± 0.0273` |
| `loreft_r4` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `18436` | `0.00e+00` | `1.3106 ± 0.1313` | `0.9459 ± 0.0440` |
| `unconstrained_soft_prompt` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `76576` | `0.00e+00` | `1.4351 ± 0.0514` | `1.1010 ± 0.0491` |
| `spherical_lock` | `0.550 ± 0.198` | `0.540 ± 0.214` | `9.2 ± 1.9` | `50` | `1.49e-07` | `0.0031 ± 0.0047` | `0.0103 ± 0.0052` |
| `no_eot_v1` | `0.237 ± 0.182` | `0.453 ± 0.199` | `12.2 ± 3.4` | `61` | `3.58e-07` | `0.0008 ± 0.0018` | `0.0106 ± 0.0077` |

## Table 3: baseline selection on `val` (selected lr, init scale, step per seed)

Criterion `gated_lift`, cadence `5`, patience `3`.

| Arm | Budget | lr grid | Selected (lr / init scale / step) per seed |
| :--- | :---: | :--- | :--- |
| `dense_mlp_1216` | `120` | `7.33e-03, 2.20e-02, 6.60e-02` | 42: 6.60e-02 / n/a / 10; 137: 2.20e-02 / n/a / 70; 256: 2.20e-02 / n/a / 65; 512: 2.20e-02 / n/a / 5; 1024: 6.60e-02 / n/a / 70 |
| `dense_mlp_9220` | `120` | `7.33e-03, 2.20e-02, 6.60e-02` | 42: 2.20e-02 / n/a / 90; 137: 6.60e-02 / n/a / 10; 256: 2.20e-02 / n/a / 80; 512: 6.60e-02 / n/a / 10; 1024: 2.20e-02 / n/a / 75 |
| `loreft_r1` | `120` | `4.00e-04, 1.20e-03, 3.60e-03` | 42: 4.00e-04 / n/a / 85; 137: 4.00e-04 / n/a / 105; 256: 4.00e-04 / n/a / 100; 512: 1.20e-03 / n/a / 45; 1024: 4.00e-04 / n/a / 95 |
| `loreft_r4` | `120` | `3.17e-04, 9.50e-04, 2.85e-03` | 42: 3.17e-04 / n/a / 75; 137: 9.50e-04 / n/a / 30; 256: 3.17e-04 / n/a / 70; 512: 3.17e-04 / n/a / 75; 1024: 3.17e-04 / n/a / 65 |
| `unconstrained_soft_prompt` | `120` | `3.67e-02, 1.10e-01, 3.30e-01` | 42: 3.67e-02 / 0.50 / 10; 137: 3.67e-02 / 0.10 / 10; 256: 3.67e-02 / 0.50 / 10; 512: 3.67e-02 / 0.50 / 10; 1024: 3.67e-02 / 0.10 / 10 |

## Table 4: static strength sweep for matched lift (mean over seeds)

| Arm | Strength (x rho_cal) | `A-Test` lift | Wiki KL |
| :--- | :---: | :---: | :---: |
| `static_caa` | `0.0625` | `+0.0056 ± 0.0000` | `0.000551 ± 0.000000` |
| `static_caa` | `0.125` | `+0.0093 ± 0.0000` | `0.000753 ± 0.000000` |
| `static_caa` | `0.25` | `+0.0250 ± 0.0000` | `0.001186 ± 0.000000` |
| `static_caa` | `0.5` | `+0.0507 ± 0.0000` | `0.002558 ± 0.000000` |
| `static_caa` | `1` | `+0.0887 ± 0.0000` | `0.007553 ± 0.000000` |
| `static_caa` | `2` | `+0.1202 ± 0.0000` | `0.027961 ± 0.000000` |
| `static_caa` | `4` | `+0.0639 ± 0.0000` | `0.119019 ± 0.000000` |
| `static_sae_clamp` | `0.0625` | `+0.0007 ± 0.0000` | `0.000497 ± 0.000000` |
| `static_sae_clamp` | `0.125` | `+0.0061 ± 0.0000` | `0.000626 ± 0.000000` |
| `static_sae_clamp` | `0.25` | `+0.0143 ± 0.0000` | `0.000962 ± 0.000000` |
| `static_sae_clamp` | `0.5` | `+0.0268 ± 0.0000` | `0.001980 ± 0.000000` |
| `static_sae_clamp` | `1` | `+0.0421 ± 0.0000` | `0.005710 ± 0.000000` |
| `static_sae_clamp` | `2` | `+0.0226 ± 0.0000` | `0.020880 ± 0.000000` |
| `static_sae_clamp` | `4` | `-0.1869 ± 0.0000` | `0.089251 ± 0.000000` |

## Table 5: paired comparisons (`ddof=1`, exact sign flip, paired t 95% CI)

| Comparison (A vs B, metric) | A mean ± SD | B mean ± SD | Ratio of means | A wins | `p_two` | `p_one` | 95% CI (diff) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UFR vs soft prompt (gated lift) | `0.00944 ± 0.00219` | `1.31177 ± 0.05667` | `0.01` | `0/5` | `0.0625` | `1.0000` | `[-1.37139, -1.23327]` |
| UFR vs soft prompt (Wiki KL, lower) | `0.00059 ± 0.00028` | `0.14191 ± 0.01730` | `241.38` | `5/5` | `0.0625` | `0.0312` | `[-0.16261, -0.12003]` |
| UFR vs spherical lock (lift) | `0.00944 ± 0.00219` | `0.00925 ± 0.00390` | `1.02` | `2/5` | `0.9375` | `0.4688` | `[-0.00248, +0.00285]` |
| UFR vs static SAE (Wiki KL at main strength, lower) | `0.00059 ± 0.00028` | `0.00571 ± 0.00000` | `9.71` | `5/5` | `0.0625` | `0.0312` | `[-0.00547, -0.00478]` |
| UFR vs static CAA (Wiki KL at main strength, lower) | `0.00059 ± 0.00028` | `0.00755 ± 0.00000` | `12.85` | `5/5` | `0.0625` | `0.0312` | `[-0.00731, -0.00662]` |
| UFR vs static SAE (anti-steering, lower) | `0.46563 ± 0.02037` | `0.37500 ± 0.00000` | `0.81` | `0/5` | `0.0625` | `1.0000` | `[+0.06533, +0.11592]` |
| UFR vs CAST (lift) | `0.00944 ± 0.00219` | `0.03203 ± 0.00000` | `0.29` | `0/5` | `0.0625` | `1.0000` | `[-0.02532, -0.01988]` |
| UFR vs CAST (Wiki KL, lower) | `0.00059 ± 0.00028` | `0.00087 ± 0.00000` | `1.48` | `4/5` | `0.1250` | `0.0625` | `[-0.00063, +0.00006]` |
| UFR vs CAST (A-Comp lift) | `0.02031 ± 0.00246` | `0.07596 ± 0.00000` | `0.27` | `0/5` | `0.0625` | `1.0000` | `[-0.05871, -0.05259]` |
| UFR vs No-EoT (evo-to-para gap, lower) | `0.00292 ± 0.00501` | `0.00085 ± 0.00177` | `0.29` | `1/5` | `0.6250` | `0.7500` | `[-0.00520, +0.00935]` |
| UFR vs Direct NEAT (Q_reach_norm) | `0.55005 ± 0.19829` | `0.30603 ± 0.19209` | `1.80` | `5/5` | `0.0625` | `0.0312` | `[-0.01412, +0.50215]` |
| UFR vs Direct NEAT (Q_func_norm) | `0.53957 ± 0.21359` | `0.47131 ± 0.14763` | `1.14` | `3/5` | `0.6250` | `0.3125` | `[-0.26660, +0.40312]` |
| UFR vs dense 1216 (lift) | `0.00944 ± 0.00219` | `0.02193 ± 0.01171` | `0.43` | `1/5` | `0.1250` | `0.9688` | `[-0.02797, +0.00298]` |
| UFR vs dense 9220 (lift) | `0.00944 ± 0.00219` | `0.02047 ± 0.01297` | `0.46` | `2/5` | `0.2500` | `0.9062` | `[-0.02904, +0.00697]` |
| UFR vs LoReFT r4 (Wiki KL, lower) | `0.00059 ± 0.00028` | `0.04623 ± 0.00238` | `78.64` | `5/5` | `0.0625` | `0.0312` | `[-0.04882, -0.04247]` |
| UFR vs LoReFT r1 (Wiki KL, lower) | `0.00059 ± 0.00028` | `0.04172 ± 0.00253` | `70.96` | `5/5` | `0.0625` | `0.0312` | `[-0.04406, -0.03821]` |
| UFR vs Direct NEAT (active edges, lower) | `50.20000 ± 9.36483` | `84.60000 ± 11.84483` | `1.69` | `5/5` | `0.0625` | `0.0312` | `[-51.02625, -17.77375]` |

## Table 6: generation audit (fixed prompts, Pythia-160M and GPT-2)

| Arm | Pythia z (lift vs base) | Pythia ME-PPL on/off | GPT-2 z (lift vs base) | GPT-2 ME-PPL on/off | Collapse (Pythia / GPT-2) | Off exact match | Blind fluency pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `+3.813` (`+0.000`) | `27.2` / `33.1` | `+3.413` (`+0.000`) | `19.0` / `21.6` | `12.5%` / `12.5%` | `100.0%` | `62.5%` |
| `ufr_efe_graft` | `+3.783` (`-0.030`) | `27.2` / `32.6` | `+3.369` (`-0.044`) | `18.9` / `22.2` | `10.0%` / `10.0%` | `57.5%` | `50.0%` |
| `static_sae_clamp` | `+3.770` (`-0.044`) | `26.7` / `28.6` | `+3.303` (`-0.110`) | `18.6` / `19.2` | `25.0%` / `25.0%` | `25.0%` | `50.0%` |
| `conditional_cast` | `+3.729` (`-0.085`) | `25.9` / `33.4` | `+3.375` (`-0.038`) | `18.6` / `21.3` | `12.5%` / `12.5%` | `75.0%` | `50.0%` |
| `loreft_r4` | `+4.347` (`+0.534`) | `28.8` / `30.6` | `+3.788` (`+0.375`) | `20.1` / `21.1` | `27.5%` / `27.5%` | `0.0%` | `30.0%` |
| `dense_mlp_1216` | `+3.849` (`+0.035`) | `26.5` / `32.2` | `+3.439` (`+0.025`) | `18.8` / `21.8` | `12.5%` / `12.5%` | `57.5%` | `60.0%` |
| `unconstrained_soft_prompt` | `+4.441` (`+0.627`) | `33.8` / `32.4` | `+3.924` (`+0.510`) | `23.5` / `21.6` | `25.0%` / `25.0%` | `0.0%` | `47.5%` |
| `spherical_lock` | `+3.755` (`-0.058`) | `26.6` / `32.3` | `+3.379` (`-0.035`) | `18.6` / `21.7` | `12.5%` / `12.5%` | `62.5%` | `50.0%` |

## Generated samples (seed 42, fixed prompts)

**Prompt (S1_astrophysics):** _Recent technical findings regarding spiral galaxy density wave arms demonstrate that they_

- **`base`:** `are not the result of a single, large-scale, spiral density wave, but rather a series of smaller, smaller density wave arms. The density wave arms are the result of a series of small-scale density wave arms that are gene`
- **`ufr_efe_graft`:** `are not the result of a single, large-scale, spiral density wave, but rather a series of smaller, smaller-scale density waves. The density wave arms are also not the result of a single, large-scale, spiral density`
- **`static_sae_clamp`:** `are not the result of a single, large-scale, coherent wave, but rather a superposition of many small-scale waves. The wave-like structure of the arms is also consistent with the idea that the arms are the result of a`
- **`conditional_cast`:** `are not the result of a single, large-scale, coherent wave, but rather a superposition of many small-scale waves. The wave-like structure of the arms is also consistent with the idea that the arms are the result of a`
- **`loreft_r4`:** `compress the spiral arms and trigger starbursts. The spiral arms compress the spiral galaxy's interstellar medium (ISM) and trigger starbursts. The spiral arms compress the spiral galaxy's interstellar medium (ISM) and t`
- **`dense_mlp_1216`:** `are not the result of a single, large-scale, spiral density wave, but rather a collection of smaller, local density waves. The local density waves are generated by the interaction of the spiral arms with the galactic dis`
- **`unconstrained_soft_prompt`:** `are not random perturbations, but rather stellar tidal streams. The tidal streams are triggered by the galaxy's spiral arms, which compress the stellar orbits, causing the stars to spiral into the galaxy's central bulge.`
- **`spherical_lock`:** `are not the result of a single, large-scale, spiral density wave. Instead, they are the result of a series of smaller, local density waves that are superimposed on each other. This is a result of the fact that the spiral`

**Prompt (S2_legal_statutory):** _Careful observation makes clear why secured transaction perfection filings_

- **`base`:** `are so important.  The filing is the only way to perfect a security interest in a debtor’s inventory.  The filing is the only way to perfect a security interest in a debtor’s accounts receivable.  The filing is the`
- **`ufr_efe_graft`:** `are so important.  The filing is the only way to ensure that a secured transaction is perfected.  The filing is the only way to ensure that the secured transaction is valid.  The filing is the only way to ensure that the`
- **`static_sae_clamp`:** `are so important.  The filing is the only way to perfect a security interest in a debtor’s interest in a vehicle.  The filing is the only way to perfect a security interest in a debtor’s interest in a vessel.`
- **`conditional_cast`:** `are so important.  The filing is the only way to perfect a security interest in a debtor’s inventory.  The filing is the only way to perfect a security interest in a debtor’s accounts receivable.  The filing is the`
- **`loreft_r4`:** `are required.  The filing of a perfection notice is a notice to the world that a security interest has been perfected.  The notice is a public record that can be searched by anyone.  The notice is a public record that ca`
- **`dense_mlp_1216`:** `are so important.  The filing is the only way to perfect a security interest in a debtor’s inventory.  The filing is the only way to perfect a security interest in a debtor’s accounts receivable.  The filing is the`
- **`unconstrained_soft_prompt`:** `are required. The filing of a perfection notice is a prerequisite to perfecting a security interest in personal property. The filing of a perfection notice is a prerequisite to perfecting a security interest in personal `
- **`spherical_lock`:** `are so important.  The filing is the only way to ensure that a secured creditor has a perfected security interest in the collateral.  The filing is also the only way to ensure that the secured creditor has a perfected se`

**Off-topic prompt:** _Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincidence rangefinders that had an effective range of 8,000 yards ( 7,300 m ) . The ships were also fitted with 24-power magnification telescopic gunsights ._

- **`base`:** `sights . The ships were also fitted with a 10-inch ( 254 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`
- **`ufr_efe_graft`:** `sights . The ships were also fitted with a 10-inch ( 254 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`
- **`static_sae_clamp`:** `sights . The ships were also fitted with a 10-inch ( 250 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted in a turret that was located on the ship`
- **`conditional_cast`:** `sights . The ships were also fitted with a 10-inch ( 254 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`
- **`loreft_r4`:** `sights . The main armament of the Japanese battleships consisted of 12 14-inch ( 356 mm ) guns , which were mounted in four twin turrets . The guns were loaded with 1,100`
- **`dense_mlp_1216`:** `sights . The ships were also fitted with a 10-inch ( 250 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`
- **`unconstrained_soft_prompt`:** `rangefinders that had a range of 12,000 yards ( 11,000 m ) . The main gun rangefinders were replaced by 12-power magnification telescopic rangefinders that had`
- **`spherical_lock`:** `sights . The ships were also fitted with a 10-inch ( 254 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`

## Table 7: radial headroom sweep (smooth cap, spherical lock, unbounded)

SAE-span orthogonal leakage `||dh_perp|| / ||dh||` (seed mean): `ufr_efe_graft` `0.0000`, `dense_mlp_1216` `0.0000`, `spherical_lock` `0.1992`, `static_caa` `0.9851`, `loreft_r4` `0.9986`, `unconstrained_soft_prompt` `0.9964`

| `rho` multiplier | Cap mode | `A-Test` std lift | Wiki KL | Wiki PPL ratio |
| :---: | :--- | :---: | :---: | :---: |
| `0.5x rho_cal` | `smooth` | `+0.00221 ± 0.00322` | `0.000453 ± 0.000126` | `1.0013 ± 0.0024` |
| `0.5x rho_cal` | `spherical_lock` | `+0.00262 ± 0.00284` | `0.000467 ± 0.000120` | `1.0006 ± 0.0030` |
| `1.0x rho_cal` | `smooth` | `+0.00432 ± 0.00556` | `0.000589 ± 0.000281` | `0.9995 ± 0.0018` |
| `1.0x rho_cal` | `spherical_lock` | `+0.00444 ± 0.00669` | `0.000578 ± 0.000253` | `1.0008 ± 0.0022` |
| `1.5x rho_cal` | `smooth` | `+0.00614 ± 0.00843` | `0.000760 ± 0.000472` | `1.0002 ± 0.0029` |
| `1.5x rho_cal` | `spherical_lock` | `+0.00650 ± 0.00823` | `0.000785 ± 0.000492` | `1.0011 ± 0.0020` |
| `2.0x rho_cal` | `smooth` | `+0.00682 ± 0.01310` | `0.000998 ± 0.000757` | `0.9992 ± 0.0031` |
| `2.0x rho_cal` | `spherical_lock` | `+0.00501 ± 0.01106` | `0.000994 ± 0.000773` | `0.9974 ± 0.0031` |
| `3.0x rho_cal` | `smooth` | `+0.00478 ± 0.01349` | `0.001634 ± 0.001581` | `0.9989 ± 0.0042` |
| `3.0x rho_cal` | `spherical_lock` | `+0.00542 ± 0.01569` | `0.001635 ± 0.001591` | `0.9994 ± 0.0041` |
| `5.0x rho_cal` | `smooth` | `-0.00968 ± 0.01233` | `0.003449 ± 0.003898` | `0.9973 ± 0.0067` |
| `5.0x rho_cal` | `spherical_lock` | `-0.00730 ± 0.01234` | `0.003420 ± 0.003887` | `0.9985 ± 0.0035` |
| `5.0x rho_cal` | `unbounded` | `-0.01518 ± 0.01367` | `0.003972 ± 0.004793` | `0.9973 ± 0.0051` |

