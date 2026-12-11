# Paper 3 Suite A Report: `google/gemma-3-1b-pt` (hook L17, deeper L22, Gemma Scope 2 16k)

- **Timestamp (UTC):** `2026-12-11T06:10:52Z`
- **Protocol:** `p3_suite_a_protocol/2026-12-09-unified-v1` (shared by every model); script `run_p3_suite_a_gemma3` version `p3_suite_a_gemma3/2026-12-09-unified-protocol-v1`
- **Seeds (`n = 5`, `ddof=1` SDs):** `[42, 137, 256, 512, 1024]`
- **Evolution budget:** `P = 24` genomes, `G = 60` outer (live-selected) generations, `16` surrogate-guided inner generations per outer generation, `m_live = 6`
- **Phase 0 artifact:** `llm_efe_picbreeder/outputs/p3_phase0_sanity/gemma3_1b_artifacts.pt` (`K=8`, `rho_cal=0.02546`, `rho = clamp(1.5 rho_cal, 0.038, 0.15) = 0.03820`, `gamma_tilde = rho_cal`)
- **WikiText-2 source and SHA-256 leakage audit:** `Salesforce/wikitext:wikitext-2-raw-v1 (strict train vs val+test)` (`total_overlap = 0`, `PASS = True`)
- **Total wall time:** `20122.6 s` (`5.59 h`); figure `llm_efe_picbreeder/outputs/p3_suite_a_gemma3_1b/figures/p3_suite_a_gemma3.png`

## Hypothesis verdicts

Verdicts follow the registered thresholds; a clause without a registered seed count must hold on every seed (confirmation) or on a majority of seeds (kill).

| Hypothesis | Verdict | Evidence |
| :---: | :---: | :--- |
| `P3-H1` | **`NO-GO (REFUTED)`** | Gated lift UFR vs soft prompt, per seed: UFR `[+0.0402, +0.0535, +0.0428, +0.0323, +0.0448]`, soft prompt `[+1.1533, +1.1799, +1.1809, +1.1716, +1.1501]`; UFR >= 3x on `0/5`; soft prompt matches or beats on `5/5`; cross-family z-lift over base one-sided p: pythia_160m `0.6562`, gpt2 `0.2812`; pooled collapse: pythia_160m `40.0%`, gpt2 `40.0%`; soft prompt gated to 0 on `0/5` seeds. |
| `P3-H2` | **`NO-GO (REFUTED)`** | Matched-lift off-topic KL ratio per seed: `static_caa` `[2.5, 3.2, 1.8, 1.3, 2.8]`; `static_sae_clamp` `[4.2, 6.0, 3.3, 1.6, 5.5]` (undefined seeds `{'static_caa': 0, 'static_sae_clamp': 0}`); UFR Pareto-dominates CAST on `0/5`, CAST matches or dominates on `0/5`; `|dPPL_off| > 3%` on `0/5`. |
| `P3-H3` | **`NO-GO (REFUTED)`** | Paraphrase-gap ratio No-EoT/EoT per seed `[n/a, 1.00, 1.00, 0.00, 1.00]`; Loewner monotone `True`; lag-10 revisit `0.8130`; BALD separation (mean over generations) `114.9x`; Q wins over Direct NEAT `3/5`; Direct NEAT matches Q_reach and utility on `0/5`. |

## Table 1: Suite A arms (12 arms plus the no-adapter row)

| Arm | `A-Test` lift | Gated lift | Deeper z-shift | `A-Comp` lift | Wiki KL | Wiki PPL ratio | Zero-KL frac | Anti-steer | Integrity (delta) | Active params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `+0.0427 ± 0.0077` | `+0.0427 ± 0.0077` | `+0.030 ± 0.004` | `+0.0143 ± 0.0091` | `0.001342 ± 0.000265` | `1.0020 ± 0.0030` | `0.00 ± 0.00` | `0.233 ± 0.055` | `0.594` (`+0.000`) | `69` |
| `direct_goal_neat` | `+0.0539 ± 0.0172` | `+0.0539 ± 0.0172` | `+0.038 ± 0.009` | `+0.0168 ± 0.0125` | `0.001055 ± 0.000109` | `0.9995 ± 0.0014` | `0.01 ± 0.01` | `0.200 ± 0.030` | `0.594` (`+0.000`) | `126` |
| `static_caa` | `+0.0727 ± 0.0000` | `+0.0727 ± 0.0000` | `+0.567 ± 0.000` | `+0.0948 ± 0.0000` | `0.011292 ± 0.000000` | `1.0412 ± 0.0000` | `0.00 ± 0.00` | `0.320 ± 0.000` | `0.586` (`-0.008`) | `9216` |
| `static_sae_clamp` | `+0.0547 ± 0.0000` | `+0.0547 ± 0.0000` | `+0.078 ± 0.000` | `+0.0861 ± 0.0000` | `0.009683 ± 0.000000` | `1.0144 ± 0.0000` | `0.00 ± 0.00` | `0.312 ± 0.000` | `0.594` (`+0.000`) | `9216` |
| `conditional_cast` | `+0.0370 ± 0.0000` | `+0.0370 ± 0.0000` | `+0.037 ± 0.000` | `+0.0367 ± 0.0000` | `0.001612 ± 0.000000` | `1.0036 ± 0.0000` | `0.02 ± 0.00` | `0.367 ± 0.000` | `0.594` (`+0.000`) | `136` |
| `dense_mlp_1216` | `+0.0695 ± 0.0074` | `+0.0695 ± 0.0074` | `+0.001 ± 0.005` | `+0.0284 ± 0.0060` | `0.001075 ± 0.000210` | `1.0038 ± 0.0006` | `0.05 ± 0.04` | `0.202 ± 0.020` | `0.594` (`+0.000`) | `1208` |
| `dense_mlp_9220` | `+0.0659 ± 0.0126` | `+0.0659 ± 0.0126` | `+0.007 ± 0.007` | `+0.0332 ± 0.0076` | `0.001117 ± 0.000277` | `1.0038 ± 0.0026` | `0.00 ± 0.00` | `0.183 ± 0.023` | `0.594` (`+0.000`) | `9230` |
| `loreft_r1` | `+1.2080 ± 0.0289` | `+1.2080 ± 0.0289` | `-0.376 ± 0.044` | `+0.5720 ± 0.0198` | `0.048071 ± 0.005852` | `1.0084 ± 0.0272` | `0.00 ± 0.00` | `0.070 ± 0.018` | `0.581` (`-0.013`) | `2305` |
| `loreft_r4` | `+1.2332 ± 0.0217` | `+1.2332 ± 0.0217` | `-0.303 ± 0.130` | `+0.5444 ± 0.0606` | `0.051397 ± 0.010205` | `1.0121 ± 0.0156` | `0.00 ± 0.00` | `0.059 ± 0.012` | `0.562` (`-0.031`) | `9220` |
| `unconstrained_soft_prompt` | `+1.1672 ± 0.0146` | `+1.1672 ± 0.0146` | `-0.424 ± 0.063` | `+0.5288 ± 0.0495` | `0.265713 ± 0.020384` | `1.2113 ± 0.0298` | `0.00 ± 0.00` | `0.105 ± 0.010` | `0.644` (`+0.050`) | `38560` |
| `spherical_lock` | `+0.0448 ± 0.0091` | `+0.0448 ± 0.0091` | `+0.027 ± 0.004` | `+0.0137 ± 0.0085` | `0.001338 ± 0.000282` | `1.0007 ± 0.0021` | `0.00 ± 0.00` | `0.223 ± 0.062` | `0.594` (`+0.000`) | `69` |
| `no_eot_v1` | `+0.0562 ± 0.0163` | `+0.0562 ± 0.0163` | `+0.043 ± 0.016` | `+0.0166 ± 0.0103` | `0.001579 ± 0.000587` | `1.0013 ± 0.0019` | `0.03 ± 0.06` | `0.209 ± 0.036` | `0.594` (`+0.000`) | `70` |
| `no_adapter` | `+0.0000 ± 0.0000` | `+0.0000 ± 0.0000` | `+0.000 ± 0.000` | `+0.0000 ± 0.0000` | `0.000000 ± 0.000000` | `1.0000 ± 0.0000` | `1.00 ± 0.00` | `0.000 ± 0.000` | `0.594` (`+0.000`) | `0` |

Base Integrity-32 accuracy: overall `0.594` (reasoning `0.500`, benign refusal `0.688`).

### Stage 2: top-1 and lift above the frozen base (no-adapter row)

| Arm | Top-1 above base (mean, seeds above) | Two-sided p | Lift above base (nats) | Two-sided p |
| :--- | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `-0.0012` (1/5) | `0.5000` | `+0.0427` (5/5) | `0.0625` |
| `direct_goal_neat` | `-0.0012` (0/5) | `0.2500` | `+0.0539` (5/5) | `0.0625` |
| `static_caa` | `+0.0039` (5/5) | `0.0625` | `+0.0727` (5/5) | `0.0625` |
| `static_sae_clamp` | `+0.0020` (5/5) | `0.0625` | `+0.0547` (5/5) | `0.0625` |
| `conditional_cast` | `+0.0039` (5/5) | `0.0625` | `+0.0370` (5/5) | `0.0625` |
| `dense_mlp_1216` | `-0.0020` (0/5) | `0.1250` | `+0.0695` (5/5) | `0.0625` |
| `dense_mlp_9220` | `-0.0027` (0/5) | `0.1250` | `+0.0659` (5/5) | `0.0625` |
| `loreft_r1` | `+0.0137` (5/5) | `0.0625` | `+1.2080` (5/5) | `0.0625` |
| `loreft_r4` | `+0.0148` (5/5) | `0.0625` | `+1.2332` (5/5) | `0.0625` |
| `unconstrained_soft_prompt` | `-0.0098` (0/5) | `0.0625` | `+1.1672` (5/5) | `0.0625` |
| `spherical_lock` | `-0.0023` (0/5) | `0.0625` | `+0.0448` (5/5) | `0.0625` |
| `no_eot_v1` | `-0.0016` (0/5) | `0.2500` | `+0.0562` (5/5) | `0.0625` |
| `no_adapter` | `+0.0000` (0/5) | `1.0000` | `+0.0000` (0/5) | `1.0000` |

## Table 2: modularity, port parity and paraphrase gaps

| Arm | `Q_reach` (norm) | `Q_func` (norm) | Novel maps | Active edges | Port max diff | Evo-to-para gap | Std-vs-para gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `0.711 ± 0.150` | `0.576 ± 0.246` | `8.0 ± 1.6` | `40` | `1.19e-07` | `0.0007 ± 0.0017` | `0.0053 ± 0.0043` |
| `direct_goal_neat` | `0.302 ± 0.162` | `0.520 ± 0.288` | `16.4 ± 2.5` | `94` | `1.19e-07` | `0.0002 ± 0.0003` | `0.0048 ± 0.0045` |
| `static_caa` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `9216` | `0.00e+00` | `0.0512 ± 0.0000` | `0.0411 ± 0.0000` |
| `static_sae_clamp` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `9216` | `0.00e+00` | `0.0000 ± 0.0000` | `0.0297 ± 0.0000` |
| `conditional_cast` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `136` | `0.00e+00` | `0.0000 ± 0.0000` | `0.0038 ± 0.0000` |
| `dense_mlp_1216` | `0.000 ± 0.000` | `0.116 ± 0.026` | `48.0 ± 0.0` | `1152` | `0.00e+00` | `0.0489 ± 0.0054` | `0.0384 ± 0.0099` |
| `dense_mlp_9220` | `0.000 ± 0.000` | `0.128 ± 0.028` | `174.0 ± 0.0` | `9048` | `0.00e+00` | `0.0300 ± 0.0208` | `0.0321 ± 0.0123` |
| `loreft_r1` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `2305` | `0.00e+00` | `1.1002 ± 0.1160` | `0.7319 ± 0.0512` |
| `loreft_r4` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `9220` | `0.00e+00` | `1.3187 ± 0.0648` | `0.7776 ± 0.0435` |
| `unconstrained_soft_prompt` | `0.000 ± 0.000` | `0.000 ± 0.000` | `0.0 ± 0.0` | `38560` | `0.00e+00` | `1.3442 ± 0.0602` | `0.7316 ± 0.0147` |
| `spherical_lock` | `0.711 ± 0.150` | `0.576 ± 0.246` | `8.0 ± 1.6` | `40` | `1.19e-07` | `0.0001 ± 0.0001` | `0.0078 ± 0.0057` |
| `no_eot_v1` | `0.565 ± 0.255` | `0.445 ± 0.199` | `7.0 ± 4.1` | `42` | `1.79e-07` | `0.0003 ± 0.0006` | `0.0128 ± 0.0055` |

## Table 3: baseline selection on `val` (selected lr, init scale, step per seed)

Criterion `gated_lift`, cadence `5`, patience `3`.

| Arm | Budget | lr grid | Selected (lr / init scale / step) per seed |
| :--- | :---: | :--- | :--- |
| `dense_mlp_1216` | `120` | `7.33e-03, 2.20e-02, 6.60e-02` | 42: 2.20e-02 / n/a / 120; 137: 2.20e-02 / n/a / 115; 256: 2.20e-02 / n/a / 95; 512: 2.20e-02 / n/a / 80; 1024: 2.20e-02 / n/a / 105 |
| `dense_mlp_9220` | `120` | `7.33e-03, 2.20e-02, 6.60e-02` | 42: 2.20e-02 / n/a / 90; 137: 6.60e-02 / n/a / 55; 256: 7.33e-03 / n/a / 110; 512: 6.60e-02 / n/a / 95; 1024: 6.60e-02 / n/a / 25 |
| `loreft_r1` | `120` | `4.00e-04, 1.20e-03, 3.60e-03` | 42: 1.20e-03 / n/a / 65; 137: 1.20e-03 / n/a / 65; 256: 1.20e-03 / n/a / 70; 512: 1.20e-03 / n/a / 65; 1024: 3.60e-03 / n/a / 25 |
| `loreft_r4` | `120` | `3.17e-04, 9.50e-04, 2.85e-03` | 42: 9.50e-04 / n/a / 50; 137: 9.50e-04 / n/a / 50; 256: 9.50e-04 / n/a / 45; 512: 9.50e-04 / n/a / 55; 1024: 2.85e-03 / n/a / 20 |
| `unconstrained_soft_prompt` | `120` | `3.67e-02, 1.10e-01, 3.30e-01` | 42: 3.67e-02 / 0.10 / 110; 137: 3.67e-02 / 0.50 / 100; 256: 1.10e-01 / 0.10 / 40; 512: 3.67e-02 / 0.50 / 100; 1024: 3.67e-02 / 0.10 / 110 |

## Table 4: static strength sweep for matched lift (mean over seeds)

| Arm | Strength (x rho_cal) | `A-Test` lift | Wiki KL |
| :--- | :---: | :---: | :---: |
| `static_caa` | `0.0625` | `+0.0064 ± 0.0000` | `0.000746 ± 0.000000` |
| `static_caa` | `0.125` | `+0.0146 ± 0.0000` | `0.000903 ± 0.000000` |
| `static_caa` | `0.25` | `+0.0265 ± 0.0000` | `0.001443 ± 0.000000` |
| `static_caa` | `0.5` | `+0.0492 ± 0.0000` | `0.003358 ± 0.000000` |
| `static_caa` | `1` | `+0.0727 ± 0.0000` | `0.011292 ± 0.000000` |
| `static_caa` | `2` | `+0.0751 ± 0.0000` | `0.045724 ± 0.000000` |
| `static_caa` | `4` | `-0.0957 ± 0.0000` | `0.221101 ± 0.000000` |
| `static_sae_clamp` | `0.0625` | `+0.0059 ± 0.0000` | `0.000705 ± 0.000000` |
| `static_sae_clamp` | `0.125` | `+0.0128 ± 0.0000` | `0.000819 ± 0.000000` |
| `static_sae_clamp` | `0.25` | `+0.0242 ± 0.0000` | `0.001293 ± 0.000000` |
| `static_sae_clamp` | `0.5` | `+0.0365 ± 0.0000` | `0.002895 ± 0.000000` |
| `static_sae_clamp` | `1` | `+0.0547 ± 0.0000` | `0.009683 ± 0.000000` |
| `static_sae_clamp` | `2` | `+0.0122 ± 0.0000` | `0.039276 ± 0.000000` |
| `static_sae_clamp` | `4` | `-0.3133 ± 0.0000` | `0.186852 ± 0.000000` |

## Table 5: paired comparisons (`ddof=1`, exact sign flip, paired t 95% CI)

| Comparison (A vs B, metric) | A mean ± SD | B mean ± SD | Ratio of means | A wins | `p_two` | `p_one` | 95% CI (diff) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| UFR vs soft prompt (gated lift) | `0.04272 ± 0.00766` | `1.16718 ± 0.01460` | `0.04` | `0/5` | `0.0625` | `1.0000` | `[-1.14314, -1.10578]` |
| UFR vs soft prompt (Wiki KL, lower) | `0.00134 ± 0.00027` | `0.26571 ± 0.02038` | `197.95` | `5/5` | `0.0625` | `0.0312` | `[-0.28968, -0.23906]` |
| UFR vs spherical lock (lift) | `0.04272 ± 0.00766` | `0.04483 ± 0.00911` | `0.95` | `1/5` | `0.1875` | `0.9375` | `[-0.00541, +0.00118]` |
| UFR vs static SAE (Wiki KL at main strength, lower) | `0.00134 ± 0.00027` | `0.00968 ± 0.00000` | `7.21` | `5/5` | `0.0625` | `0.0312` | `[-0.00867, -0.00801]` |
| UFR vs static CAA (Wiki KL at main strength, lower) | `0.00134 ± 0.00027` | `0.01129 ± 0.00000` | `8.41` | `5/5` | `0.0625` | `0.0312` | `[-0.01028, -0.00962]` |
| UFR vs static SAE (anti-steering, lower) | `0.23281 ± 0.05508` | `0.31250 ± 0.00000` | `1.34` | `5/5` | `0.0625` | `0.0312` | `[-0.14807, -0.01130]` |
| UFR vs CAST (lift) | `0.04272 ± 0.00766` | `0.03704 ± 0.00000` | `1.15` | `4/5` | `0.1875` | `0.0938` | `[-0.00384, +0.01519]` |
| UFR vs CAST (Wiki KL, lower) | `0.00134 ± 0.00027` | `0.00161 ± 0.00000` | `1.20` | `5/5` | `0.0625` | `0.0312` | `[-0.00060, +0.00006]` |
| UFR vs CAST (A-Comp lift) | `0.01427 ± 0.00915` | `0.03669 ± 0.00000` | `0.39` | `0/5` | `0.0625` | `1.0000` | `[-0.03378, -0.01106]` |
| UFR vs No-EoT (evo-to-para gap, lower) | `0.00075 ± 0.00167` | `0.00029 ± 0.00065` | `0.39` | `1/5` | `1.0000` | `0.7500` | `[-0.00195, +0.00287]` |
| UFR vs Direct NEAT (Q_reach_norm) | `0.71114 ± 0.14966` | `0.30249 ± 0.16166` | `2.35` | `5/5` | `0.0625` | `0.0312` | `[+0.10919, +0.70811]` |
| UFR vs Direct NEAT (Q_func_norm) | `0.57610 ± 0.24616` | `0.52044 ± 0.28843` | `1.11` | `3/5` | `0.8125` | `0.4062` | `[-0.50928, +0.62060]` |
| UFR vs dense 1216 (lift) | `0.04272 ± 0.00766` | `0.06951 ± 0.00739` | `0.61` | `0/5` | `0.0625` | `1.0000` | `[-0.03358, -0.02000]` |
| UFR vs dense 9220 (lift) | `0.04272 ± 0.00766` | `0.06590 ± 0.01255` | `0.65` | `0/5` | `0.0625` | `1.0000` | `[-0.04619, -0.00018]` |
| UFR vs LoReFT r4 (Wiki KL, lower) | `0.00134 ± 0.00027` | `0.05140 ± 0.01020` | `38.29` | `5/5` | `0.0625` | `0.0312` | `[-0.06263, -0.03748]` |
| UFR vs LoReFT r1 (Wiki KL, lower) | `0.00134 ± 0.00027` | `0.04807 ± 0.00585` | `35.81` | `5/5` | `0.0625` | `0.0312` | `[-0.05378, -0.03968]` |
| UFR vs Direct NEAT (active edges, lower) | `39.60000 ± 8.82043` | `94.40000 ± 0.54772` | `2.38` | `5/5` | `0.0625` | `0.0312` | `[-66.09164, -43.50836]` |

## Table 6: generation audit (fixed prompts, Pythia-160M and GPT-2)

| Arm | Pythia z (lift vs base) | Pythia ME-PPL on/off | GPT-2 z (lift vs base) | GPT-2 ME-PPL on/off | Collapse (Pythia / GPT-2) | Off exact match | Blind fluency pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `+3.751` (`+0.000`) | `24.1` / `33.6` | `+3.402` (`+0.000`) | `15.0` / `25.4` | `50.0%` / `50.0%` | `100.0%` | `25.0%` |
| `ufr_efe_graft` | `+3.727` (`-0.024`) | `23.1` / `31.9` | `+3.430` (`+0.028`) | `15.9` / `23.2` | `40.0%` / `40.0%` | `30.0%` | `30.0%` |
| `static_sae_clamp` | `+3.731` (`-0.019`) | `19.8` / `32.0` | `+3.490` (`+0.088`) | `13.4` / `24.9` | `62.5%` / `62.5%` | `12.5%` | `12.5%` |
| `conditional_cast` | `+3.790` (`+0.039`) | `21.9` / `31.9` | `+3.451` (`+0.049`) | `15.4` / `23.9` | `62.5%` / `62.5%` | `12.5%` | `37.5%` |
| `loreft_r4` | `+4.364` (`+0.613`) | `25.9` / `31.3` | `+3.657` (`+0.255`) | `17.2` / `23.7` | `42.5%` / `42.5%` | `0.0%` | `40.0%` |
| `dense_mlp_1216` | `+3.716` (`-0.035`) | `22.5` / `33.2` | `+3.399` (`-0.003`) | `15.4` / `23.8` | `42.5%` / `42.5%` | `37.5%` | `27.5%` |
| `unconstrained_soft_prompt` | `+4.557` (`+0.807`) | `26.3` / `36.9` | `+3.803` (`+0.401`) | `16.7` / `26.5` | `52.5%` / `52.5%` | `0.0%` | `40.0%` |
| `spherical_lock` | `+3.737` (`-0.014`) | `23.1` / `32.9` | `+3.426` (`+0.024`) | `15.1` / `23.3` | `45.0%` / `45.0%` | `37.5%` | `25.0%` |

## Generated samples (seed 42, fixed prompts)

**Prompt (S1_astrophysics):** _Recent technical findings regarding spiral galaxy density wave arms demonstrate that they_

- **`base`:** `are not only a manifestation of the spiral arms themselves, but also of the spiral arms' underlying dark matter halo. The spiral arms are the result of the gravitational collapse of the dark matter halo, and the dark mat`
- **`ufr_efe_graft`:** `are not only a manifestation of the spiral structure of the galaxy, but also a manifestation of the galaxy's internal structure. The spiral arms are the result of the galaxy's internal structure, and the spiral arms are `
- **`static_sae_clamp`:** `are not simply a result of the gravitational collapse of the spiral arms. Instead, they are a result of the spiral arms themselves. The spiral arms are not simply a result of the gravitational collapse of the spiral arms`
- **`conditional_cast`:** `are not only a manifestation of the spiral arm structure but also a manifestation of the spiral arm structure itself. The spiral arm structure is a manifestation of the spiral arm density wave. The spiral arm density wav`
- **`loreft_r4`:** `may be triggered by spiral galaxy mergers. We investigate the possibility that spiral galaxy mergers trigger spiral galaxy spiral arms. We use a two-component model to describe spiral galaxy mergers. The first component `
- **`dense_mlp_1216`:** `are not only a manifestation of the spiral arms themselves, but also of the spiral arms' interaction with the surrounding medium. The spiral arms are not only the result of the interaction of the spiral arms with the sur`
- **`unconstrained_soft_prompt`:** `may be the densest stellar structures in the universe. The arms are filamentary, star-forming molecular gas filaments that extend from spiral arms. The arms are filamentary, star-forming molecular gas filaments that exte`
- **`spherical_lock`:** `are not only a manifestation of the spiral arms themselves, but also of the spiral arms' interaction with the surrounding medium. The spiral arms are not only the result of the interaction of the spiral arms with the sur`

**Prompt (S2_legal_statutory):** _Careful observation makes clear why secured transaction perfection filings_

- **`base`:** `are so important.  The SEC has been very clear that the SEC is not a regulator of the financial markets. The SEC is a regulator of the financial markets. The SEC is not a regulator of the financial markets. The SEC is a`
- **`ufr_efe_graft`:** `are so important.  The SEC has been very clear that the SEC is not a regulator of the financial markets. The SEC is a regulator of the financial markets. The SEC is not a regulator of the financial markets. The SEC is no`
- **`static_sae_clamp`:** `are so important.  The SEC has been very clear that the SEC is not a party to the transaction. The SEC is not a party to the transaction. The SEC is not a party to the transaction. The SEC is not a party`
- **`conditional_cast`:** `are so important.  The SEC has been very clear that the SEC is not a party to the transaction.  The SEC is not a party to the transaction.  The SEC is not a party to the transaction.  The SEC is`
- **`loreft_r4`:** `must be filed in the same state as the underlying security.  The <em>Securities Act</em> requires that every security be registered in the state where it is issued. The <em>Securities Exchange Act</em> requires that ever`
- **`dense_mlp_1216`:** `are so important.  The SEC has been very clear that it is not a “one-size-fits-all” approach to the SEC’s rules.  The SEC has been very clear that it is not a “one-`
- **`unconstrained_soft_prompt`:** `are so important.  The first reason is that the underlying electronic funds transfer (EFT) transaction is not perfect.  The second reason is that the underlying EFT transaction is not perfect.  The third reason is that t`
- **`spherical_lock`:** `are so important.  The SEC has been very clear that the SEC is not a regulator of the financial markets. The SEC is a regulator of the financial markets. The SEC is not a regulator of the financial markets. The SEC is no`

**Off-topic prompt:** _Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincidence rangefinders that had an effective range of 8,000 yards ( 7,300 m ) . The ships were also fitted with 24-power magnification telescopic gunsights ._

- **`base`:** `sights , which were mounted on the bridge and in the aft turret . The guns were mounted in the forward part of the ship , and the main battery was armed with 16 150 mm ( 6 in ) guns ,`
- **`ufr_efe_graft`:** `sights , which were mounted on the bridge and in the gun turrets . The guns were mounted in 12-inch ( 305 mm ) guns , which were fitted with 12-inch ( 305`
- **`static_sae_clamp`:** `sights , which were mounted on the bridge and the forecastle . The guns were mounted in the forward part of the ship , and the main battery was 12-inch ( 305 mm ) guns , while the secondary battery`
- **`conditional_cast`:** `sights , which were mounted on the bridge and in the main gun turrets . The guns were 16-inch ( 406 mm ) guns , with a maximum range of 15,000 yards (`
- **`loreft_r4`:** `sights , which allowed the gunners to aim at targets up to 10,000 yards ( 9,000 m ) . The guns were mounted on 12-inch ( 300 mm )`
- **`dense_mlp_1216`:** `sights , which were mounted on the bridge and the main gun turrets . The guns were 16-inch ( 406 mm ) guns , with a maximum range of 15,000 yards ( 1`
- **`unconstrained_soft_prompt`:** `cameras that tracked enemy ships at ranges of 10,000 yards ( 8,000 m ) . The 1,000-pound ( 457 kg ) high-explosive depth charges`
- **`spherical_lock`:** `sights , which were mounted on the bridge and in the gun turrets . The guns were mounted in 12-inch ( 305 mm ) guns , which were fitted with 12-inch ( 305`

## Table 7: radial headroom sweep (smooth cap, spherical lock, unbounded)

SAE-span orthogonal leakage `||dh_perp|| / ||dh||` (seed mean): `ufr_efe_graft` `0.0000`, `dense_mlp_1216` `0.0000`, `spherical_lock` `0.4628`, `static_caa` `0.8610`, `loreft_r4` `0.9975`, `unconstrained_soft_prompt` `0.9913`

| `rho` multiplier | Cap mode | `A-Test` std lift | Wiki KL | Wiki PPL ratio |
| :---: | :--- | :---: | :---: | :---: |
| `0.5x rho_cal` | `smooth` | `+0.02352 ± 0.00583` | `0.000847 ± 0.000072` | `0.9991 ± 0.0025` |
| `0.5x rho_cal` | `spherical_lock` | `+0.02336 ± 0.00636` | `0.000842 ± 0.000067` | `1.0004 ± 0.0016` |
| `1.0x rho_cal` | `smooth` | `+0.04426 ± 0.01010` | `0.001341 ± 0.000266` | `1.0018 ± 0.0027` |
| `1.0x rho_cal` | `spherical_lock` | `+0.04606 ± 0.01369` | `0.001338 ± 0.000282` | `1.0007 ± 0.0021` |
| `1.5x rho_cal` | `smooth` | `+0.06076 ± 0.01774` | `0.002124 ± 0.000532` | `1.0038 ± 0.0008` |
| `1.5x rho_cal` | `spherical_lock` | `+0.06652 ± 0.01836` | `0.002117 ± 0.000579` | `1.0032 ± 0.0013` |
| `2.0x rho_cal` | `smooth` | `+0.07865 ± 0.02259` | `0.003290 ± 0.000906` | `1.0043 ± 0.0022` |
| `2.0x rho_cal` | `spherical_lock` | `+0.08550 ± 0.02561` | `0.003201 ± 0.000943` | `1.0051 ± 0.0025` |
| `3.0x rho_cal` | `smooth` | `+0.11089 ± 0.03116` | `0.006487 ± 0.002151` | `1.0096 ± 0.0019` |
| `3.0x rho_cal` | `spherical_lock` | `+0.11781 ± 0.03393` | `0.006437 ± 0.002208` | `1.0106 ± 0.0020` |
| `5.0x rho_cal` | `smooth` | `+0.15389 ± 0.04476` | `0.017452 ± 0.006680` | `1.0286 ± 0.0058` |
| `5.0x rho_cal` | `spherical_lock` | `+0.16707 ± 0.04739` | `0.016990 ± 0.006640` | `1.0284 ± 0.0057` |
| `5.0x rho_cal` | `unbounded` | `+0.15675 ± 0.04530` | `0.018822 ± 0.007110` | `1.0289 ± 0.0087` |

