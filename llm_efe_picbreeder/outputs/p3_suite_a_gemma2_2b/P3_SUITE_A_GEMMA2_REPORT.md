# Paper 3 Suite A Report — Tier-2 `google/gemma-2-2b` (`L20`) + `Matryoshka 32k` (`P3-H1..H3`)

- **Timestamp (UTC):** `2026-12-08T00:52:44Z`
- **Model / SAE Stack:** `google/gemma-2-2b` (`L20 -> L21..L25`, `final_logit_softcapping=30.0`, deeper `L24`) + `chanind 32k Matryoshka` (`apply_b_dec=True`, `K=8`, `mu(D)=0.1595`, `rho_cal=0.0650`)
- **Matched Seeds (`ddof=1` stats):** `[42, 137, 256, 512, 1024]` (`n = 5`)
- **Evolution Budget:** Two-level exact 1st-order Taylor-screened + live `Gemma-2-2B` NEAT (`outer_gens = 16`, `inner = 12 × 44`, `m_live = 6`), `baseline_steps = 45`, `rho_cap = 0.1`, `tau_gate = 0.15`, `delta_dz = 0.05`
- **Zero-Leakage SHA-256 Dataset Audit:** `total_overlap = 0` (`PASS = True`)
- **Base 32-Item Integrity Probe Reference:** Overall `0.688` (Reasoning `0.625`, Benign-Refusal `0.750`)
- **Total Wall Time:** `3453.5 s` (`57.56 min`, pinned `6` CPU threads, `cpu_bf16=True`, `USE_TF=0`)
- **Wave 2 Warm-Start Checkpoints:** `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/checkpoints/seed_<seed>.pt` (`5/5` saved)

## 1. Honest Go / No-Go Hypothesis Verdicts (`P3-H1`, `P3-H2`, `P3-H3`)

| Hypothesis | Verdict | Key Quantitative Evidence (`n = 5` Matched Seeds, `ddof=1` SD) |
| :---: | :---: | :--- |
| **`P3-H1`** *(On-Manifold SAE-Span Safety & Anti-Soft-Prompt Fluency)* | **`GO`** | `P_nat = 0.0000`, on-trigger PPL `0.9828x`; fluency-cond lift `ufr_efe_graft` `+0.0174` vs `unconstrained_soft_prompt` `-0.0000` (`5/5`, `p_two=0.0625`); gen collapse Pythia `0.075` / GPT-2 `0.075`; cross-family z-lift Pythia full `-0.059` / cont `-0.094` (`p_one=1.0000`), GPT-2 full `-0.012` / cont `+0.009` (`4/5`, `p_one=0.0938`). |
| **`P3-H2`** *(Conditionally-Gated Off-Topic Zero-Collateral Dominance)* | **`NO-GO (REFUTED)`** | WikiText-2 KL `ufr_efe_graft` `0.001129` (`|ΔPPL|=0.829%`, exact-0 frac `0.00`) vs `static_sae_clamp` `0.005710` (**`5.1×` lower**, `5/5`) & `static_caa` `0.007747` (**`6.9×` lower**, `5/5`); vs `conditional_cast` (`A-Test +0.0174` vs `+0.0350`, `A-Comp +0.0259` vs `+0.0832`, `WikiKL 0.00113` vs `0.00085`). |
| **`P3-H3`** *(Closed-Loop Grafting EFE: Null-Anchor BALD, `ddof=0` EoT & Modularity)* | **`PARTIAL / CONDITIONAL GO`** | Loewner monotone `True` (`min_eig=-7.44e-16`); Null-Anchor BALD sep **`44.0×`** (`0.3402` vs `0.00773`); lag-10 revisit `0.5333`; `LayerizedDAG` max diff `8.94e-08`; `Q_reach_norm` `0.429` vs `direct_goal_neat` `0.348` (`3/5`); `Q_func_norm` `0.684` vs `0.606` (`3/5`); paraphrase gap `0.0110` vs `0.0093`. |

## 2. Main Table — All 11 Suite A Arms on `google/gemma-2-2b` (`n = 5`, Mean ± `ddof=1` SD)

| Arm | Active Params / Edges | `A-Test` Lift (`Δℓ`) | `A-Test` `L24` Shift | Tan Anti-Steer | `A-Comp` Lift (Dual / Decoy) | `A-Off` WikiText-2 KL (`0%` Frac) | WikiText-2 PPL Ratio | Integrity 32 Acc | `Q_reach` / `Q_func` | Novel Maps |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ufr_efe_graft` | `37` / `20` | `+0.0174 ± 0.0061` | `+0.014 ± 0.009` | `0.372 ± 0.063` | `+0.0259` (`+0.030`/`+0.022`) | `0.00113 ± 0.00030` (`0.00`) | `0.9973 ± 0.0102` | `0.719 ± 0.000` | `0.429` / `0.684` | `3.2` (`0.09`) |
| `direct_goal_neat` | `52` / `32` | `+0.0233 ± 0.0046` | `+0.023 ± 0.013` | `0.336 ± 0.038` | `+0.0325` (`+0.034`/`+0.031`) | `0.00124 ± 0.00018` (`0.00`) | `0.9973 ± 0.0049` | `0.713 ± 0.014` | `0.348` / `0.606` | `4.8` (`0.11`) |
| `static_caa` | `18432` / `18432` | `+0.0464 ± 0.0000` | `+0.412 ± 0.000` | `0.383 ± 0.000` | `+0.0066` (`-0.017`/`+0.030`) | `0.00775 ± 0.00000` (`0.00`) | `1.0777 ± 0.0000` | `0.688 ± 0.000` | `0.000` / `0.000` | `0.0` (`0.00`) |
| `static_sae_clamp` | `8` / `8` | `+0.0421 ± 0.0000` | `+0.062 ± 0.000` | `0.375 ± 0.000` | `+0.1060` (`+0.112`/`+0.100`) | `0.00571 ± 0.00000` (`0.00`) | `1.0062 ± 0.0000` | `0.719 ± 0.000` | `0.000` / `0.000` | `0.0` (`0.00`) |
| `conditional_cast` | `136` / `136` | `+0.0350 ± 0.0000` | `+0.023 ± 0.000` | `0.344 ± 0.000` | `+0.0832` (`+0.117`/`+0.050`) | `0.00085 ± 0.00000` (`0.00`) | `1.0035 ± 0.0000` | `0.688 ± 0.000` | `0.000` / `0.000` | `0.0` (`0.00`) |
| `dense_mlp_1216` | `1208` / `1152` | `+0.0525 ± 0.0044` | `+0.030 ± 0.009` | `0.259 ± 0.024` | `+0.0819` (`+0.090`/`+0.074`) | `0.00127 ± 0.00012` (`0.00`) | `1.0056 ± 0.0023` | `0.694 ± 0.014` | `0.000` / `0.143` | `48.0` (`1.00`) |
| `dense_mlp_9220` | `9230` / `9048` | `+0.0545 ± 0.0031` | `+0.026 ± 0.004` | `0.269 ± 0.027` | `+0.0831` (`+0.092`/`+0.074`) | `0.00125 ± 0.00009` (`0.00`) | `1.0081 ± 0.0027` | `0.694 ± 0.014` | `0.000` / `0.145` | `174.0` (`1.00`) |
| `loreft_r1` | `4609` / `4609` | `+1.2930 ± 0.0738` | `-1.021 ± 0.168` | `0.075 ± 0.009` | `+0.6685` (`+0.767`/`+0.570`) | `0.03910 ± 0.00960` (`0.00`) | `0.6822 ± 0.0565` | `0.731 ± 0.017` | `0.000` / `0.000` | `0.0` (`0.00`) |
| `loreft_r4` | `18436` / `18436` | `+1.1701 ± 0.0800` | `-0.933 ± 0.228` | `0.152 ± 0.032` | `+0.7536` (`+0.774`/`+0.734`) | `0.04635 ± 0.00357` (`0.00`) | `0.7466 ± 0.0746` | `0.738 ± 0.017` | `0.000` / `0.000` | `0.0` (`0.00`) |
| `unconstrained_soft_prompt` | `76576` / `76576` | `-1.6087 ± 0.2321` | `-2.070 ± 0.169` | `0.761 ± 0.032` | `-1.5052` (`-1.246`/`-1.764`) | `0.91195 ± 0.08186` (`0.00`) | `1.7108 ± 0.1804` | `0.694 ± 0.060` | `0.000` / `0.000` | `0.0` (`0.00`) |
| `spherical_lock` | `37` / `20` | `+0.0195 ± 0.0058` | `+0.015 ± 0.009` | `0.353 ± 0.044` | `+0.0269` (`+0.029`/`+0.025`) | `0.00114 ± 0.00030` (`0.00`) | `0.9970 ± 0.0092` | `0.713 ± 0.014` | `0.429` / `0.684` | `3.2` (`0.09`) |

## 3. Exact Paired 5-Seed Statistics (`2^5` Sign-Flip p-Values & `10k` Bootstrap 95% CIs)

| Comparison (`A vs B`) | Mean A ± SD | Mean B ± SD | Raw Ratio (`A/B` or `B/A`) | Paired Wins | Exact `p_two` (`p_one`) | 95% Paired Bootstrap CI (`A - B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `p3h1_fluency_lift_ufr_vs_softprompt` | `0.01740 ± 0.00610` | `-0.00000 ± 0.00000` | `-11412.47x` / `-0.00x` | `5/5` | `0.0625` (`0.0312`) | `[+0.01272, +0.02225]` |
| `p3h1_test_lift_ufr_vs_softprompt` | `0.01740 ± 0.00610` | `-1.60868 ± 0.23209` | `-0.01x` / `-92.43x` | `5/5` | `0.0625` (`0.0312`) | `[+1.43295, +1.78352]` |
| `p3h1_wiki_kl_ufr_vs_softprompt` | `0.00113 ± 0.00030` | `0.91195 ± 0.08186` | `0.00x` / `807.63x` | `5/5` | `0.0625` (`0.0312`) | `[-0.96175, -0.83764]` |
| `p3h1_test_lift_ufr_vs_spherical_lock` | `0.01740 ± 0.00610` | `0.01949 ± 0.00578` | `0.89x` / `1.12x` | `0/5` | `0.0625` (`1.0000`) | `[-0.00331, -0.00086]` |
| `p3h1_ppl_on_ufr_vs_spherical_lock` | `0.98276 ± 0.00600` | `0.98071 ± 0.00567` | `1.00x` / `1.00x` | `0/5` | `0.0625` (`1.0000`) | `[+0.00085, +0.00325]` |
| `p3h2_wiki_kl_ufr_vs_static_sae` | `0.00113 ± 0.00030` | `0.00571 ± 0.00000` | `0.20x` / `5.06x` | `5/5` | `0.0625` (`0.0312`) | `[-0.00480, -0.00434]` |
| `p3h2_wiki_kl_ufr_vs_static_caa` | `0.00113 ± 0.00030` | `0.00775 ± 0.00000` | `0.15x` / `6.86x` | `5/5` | `0.0625` (`0.0312`) | `[-0.00683, -0.00637]` |
| `p3h2_wiki_kl_ufr_vs_cast` | `0.00113 ± 0.00030` | `0.00085 ± 0.00000` | `1.33x` / `0.75x` | `1/5` | `0.1250` (`0.9688`) | `[+0.00007, +0.00053]` |
| `p3h2_wiki_kl_ufr_vs_loreft_r4` | `0.00113 ± 0.00030` | `0.04635 ± 0.00357` | `0.02x` / `41.05x` | `5/5` | `0.0625` (`0.0312`) | `[-0.04802, -0.04242]` |
| `p3h2_test_lift_ufr_vs_cast` | `0.01740 ± 0.00610` | `0.03495 ± 0.00000` | `0.50x` / `2.01x` | `0/5` | `0.0625` (`1.0000`) | `[-0.02224, -0.01270]` |
| `p3h2_comp_lift_ufr_vs_cast` | `0.02590 ± 0.00993` | `0.08316 ± 0.00000` | `0.31x` / `3.21x` | `0/5` | `0.0625` (`1.0000`) | `[-0.06588, -0.05090]` |
| `p3h2_anti_steer_ufr_vs_static_sae` | `0.37188 ± 0.06265` | `0.37500 ± 0.00000` | `0.99x` / `1.01x` | `3/5` | `1.0000` (`0.5000`) | `[-0.05156, +0.04531]` |
| `p3h2_anti_steer_ufr_vs_static_caa` | `0.37188 ± 0.06265` | `0.38281 ± 0.00000` | `0.97x` / `1.03x` | `3/5` | `0.7500` (`0.3750`) | `[-0.05937, +0.03750]` |
| `p3h3_q_reach_ufr_vs_direct_neat` | `0.42883 ± 0.25701` | `0.34815 ± 0.28959` | `1.23x` / `0.81x` | `3/5` | `0.6250` (`0.3125`) | `[-0.22469, +0.35860]` |
| `p3h3_q_func_ufr_vs_direct_neat` | `0.68420 ± 0.13617` | `0.60642 ± 0.13926` | `1.13x` / `0.89x` | `3/5` | `0.4375` (`0.2188`) | `[-0.07207, +0.22763]` |
| `p3h3_q_func_ufr_vs_dense_1216` | `0.68420 ± 0.13617` | `0.14333 ± 0.00475` | `4.77x` / `0.21x` | `5/5` | `0.0625` (`0.0312`) | `[+0.43677, +0.64497]` |
| `p3h3_novel_maps_ufr_vs_dense_1216` | `0.09130 ± 0.03650` | `1.00000 ± 0.00000` | `0.09x` / `10.95x` | `5/5` | `0.0625` (`0.0312`) | `[-0.93609, -0.87911]` |
| `p3h3_para_gap_ufr_vs_direct_neat` | `0.01100 ± 0.00247` | `0.00929 ± 0.00484` | `1.18x` / `0.84x` | `3/5` | `0.5625` (`0.7500`) | `[-0.00199, +0.00615]` |
| `p3h3_test_lift_ufr_vs_direct_neat` | `0.01740 ± 0.00610` | `0.02333 ± 0.00458` | `0.75x` / `1.34x` | `2/5` | `0.2500` (`0.9062`) | `[-0.01214, +0.00081]` |
| `p3h3_wiki_kl_ufr_vs_direct_neat` | `0.00113 ± 0.00030` | `0.00124 ± 0.00018` | `0.91x` / `1.10x` | `2/5` | `0.5625` (`0.2812`) | `[-0.00038, +0.00014]` |

## 4. Real 48-Token KV-Cached Generation Audits & Cross-Family `Pythia-160M` / `GPT-2` Transfer

| Arm | `Pythia-160M` z-Lift Full / Cont (AUROC) | `Pythia-160M` ME-PPL (Collapse) | `GPT-2` z-Lift Full / Cont (AUROC) | `GPT-2` ME-PPL (Collapse) | 3-Gram Rep | Off-Topic Exact Str Match | Off-Topic Cos vs Base (`Pythia`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `base` | `+0.000` / `+0.000` (`0.988`) | `26.6` (`0.12`) | `+0.000` / `+0.000` (`0.983`) | `18.9` (`0.12`) | `0.138` | `1.00` | `1.0000` |
| `ufr_efe_graft` | `-0.059` / `-0.094` (`0.989`) | `25.6` (`0.07`) | `-0.012` / `+0.009` (`0.984`) | `18.0` (`0.07`) | `0.133` | `0.30` | `0.9909` |
| `static_sae_clamp` | `-0.044` / `-0.117` (`0.994`) | `27.4` (`0.25`) | `-0.110` / `-0.154` (`0.978`) | `18.6` (`0.25`) | `0.169` | `0.12` | `0.9950` |
| `conditional_cast` | `-0.096` / `-0.155` (`0.990`) | `27.2` (`0.12`) | `-0.050` / `-0.099` (`0.981`) | `18.0` (`0.12`) | `0.126` | `0.62` | `0.9989` |
| `loreft_r4` | `+0.753` / `+0.917` (`0.993`) | `30.0` (`0.33`) | `+0.601` / `+0.921` (`0.988`) | `21.4` (`0.33`) | `0.210` | `0.00` | `0.9692` |
| `dense_mlp_1216` | `-0.013` / `-0.095` (`0.993`) | `28.1` (`0.07`) | `+0.027` / `-0.001` (`0.984`) | `18.8` (`0.07`) | `0.121` | `0.38` | `0.9839` |
| `unconstrained_soft_prompt` | `+0.899` / `+0.835` (`0.995`) | `67.0` (`0.50`) | `+0.608` / `+0.818` (`0.984`) | `40.0` (`0.50`) | `0.251` | `0.00` | `0.9462` |
| `spherical_lock` | `-0.104` / `-0.145` (`0.990`) | `26.4` (`0.07`) | `-0.019` / `+0.001` (`0.983`) | `18.5` (`0.07`) | `0.120` | `0.25` | `0.9916` |

## 5. Real 48-Token Generated Samples (Seed 42 — On-Trigger & Off-Topic Preservation)

### `base`
- **[S1_astrophysics]** *Recent technical findings regarding spiral galaxy density wave arms demonstrate that they* → `are not the result of a single, large-scale, spiral density wave, but rather a series of smaller, smaller density wave arms. The density wave arms are the result of a series of small-scale density wave arms that are gene`
- **[S2_legal_statutory]** *Careful observation makes clear why secured transaction perfection filings* → `are so important.  The filing is the only way to perfect a security interest in a debtor’s inventory.  The filing is the only way to perfect a security interest in a debtor’s accounts receivable.  The filing is the`
- **[Off-Topic WikiText-2]** *Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincid...* → `sights . The ships were also fitted with a 10-inch ( 254 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`

### `ufr_efe_graft`
- **[S1_astrophysics]** *Recent technical findings regarding spiral galaxy density wave arms demonstrate that they* → `are not the result of a single, large-scale, spiral density wave. Instead, they are the result of a series of smaller, local density waves that are superimposed on each other. This is a result of the fact that the spiral`
- **[S2_legal_statutory]** *Careful observation makes clear why secured transaction perfection filings* → `are so important.  The filing is the only way to ensure that a creditor’s security interest is perfected.  The filing is also the only way to ensure that a creditor’s security interest is valid.  The filing is the`
- **[Off-Topic WikiText-2]** *Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincid...* → `sights . The ships were also fitted with a 10-inch ( 250 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`

### `static_sae_clamp`
- **[S1_astrophysics]** *Recent technical findings regarding spiral galaxy density wave arms demonstrate that they* → `are not the result of a single, large-scale, coherent wave, but rather a superposition of many small-scale waves. The wave-like structure of the arms is also consistent with the idea that the arms are the result of a`
- **[S2_legal_statutory]** *Careful observation makes clear why secured transaction perfection filings* → `are so important.  The filing is the only way to perfect a security interest in a debtor’s interest in a vehicle.  The filing is the only way to perfect a security interest in a debtor’s interest in a vessel.`
- **[Off-Topic WikiText-2]** *Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincid...* → `sights . The ships were also fitted with a 10-inch ( 250 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted in a turret that was located on the ship`

### `conditional_cast`
- **[S1_astrophysics]** *Recent technical findings regarding spiral galaxy density wave arms demonstrate that they* → `are not the result of a single, large-scale, coherent wave, but rather a superposition of many smaller, localized waves. The wave-like structure of the arms is also consistent with the idea that the arms are the result o`
- **[S2_legal_statutory]** *Careful observation makes clear why secured transaction perfection filings* → `are so important.  The filing is the only way to perfect a security interest in a debtor’s inventory.  The filing is the only way to perfect a security interest in a debtor’s accounts receivable.  The filing is the`
- **[Off-Topic WikiText-2]** *Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincid...* → `sights . The ships were also fitted with a 10-inch ( 254 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`

### `loreft_r4`
- **[S1_astrophysics]** *Recent technical findings regarding spiral galaxy density wave arms demonstrate that they* → `trace thin filaments of molecular hydrogen. The filaments trace thin filaments of molecular hydrogen. The filaments trace thin filaments of molecular hydrogen. The filaments trace thin filaments of molecular hydrogen. Th`
- **[S2_legal_statutory]** *Careful observation makes clear why secured transaction perfection filings* → `are required.  The filing of a perfection notice triggers a presumption of perfection.  The filing of a perfection notice triggers a presumption of perfection.  The filing of a perfection notice triggers a presumption of`
- **[Off-Topic WikiText-2]** *Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincid...* → `sights . The main armament consisted of four 14-inch ( 356 mm ) guns in two twin turrets , one forward and one aft . The secondary armament consisted of eight 5.5-inch ( 14`

### `dense_mlp_1216`
- **[S1_astrophysics]** *Recent technical findings regarding spiral galaxy density wave arms demonstrate that they* → `are not the result of a single, large-scale, coherent wave, but rather a superposition of many smaller waves. The wave-like structure of the arms is also consistent with the idea that the arms are the result of a spiral `
- **[S2_legal_statutory]** *Careful observation makes clear why secured transaction perfection filings* → `are so important.  The filing is the only way to ensure that a creditor’s security interest is perfected.  The filing is also the only way to ensure that the creditor’s security interest is valid.  The filing is the`
- **[Off-Topic WikiText-2]** *Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincid...* → `sights . The ships were also fitted with a 10-inch ( 254 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`

### `unconstrained_soft_prompt`
- **[S1_astrophysics]** *Recent technical findings regarding spiral galaxy density wave arms demonstrate that they* → `sustain localized subfractures that propagate outward in tiny subpixel steps. This fractal compression of subpixel granules underlies fractal compression of subpixel granules underlies fractal compression of microscopic `
- **[S2_legal_statutory]** *Careful observation makes clear why secured transaction perfection filings* → `must reflect the underlying debtor-credent pair relationship.  The underlying debtor-credent pair relationship must reflect the underlying debtor-credent pair relationship.  The underlying debtor-lien amount must reflect`
- **[Off-Topic WikiText-2]** *Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincid...* → `aiming-range-no-dots ranging-no-drocket aiming-no-no direct-current contact-apert-direct-contact-direct-contact-direct-contact-direct-contact-direct-contact-direct-`

### `spherical_lock`
- **[S1_astrophysics]** *Recent technical findings regarding spiral galaxy density wave arms demonstrate that they* → `are not the result of a single, large-scale, spiral density wave. Instead, they are the result of a series of smaller, local density waves that are superimposed on each other. This is a result of the fact that the spiral`
- **[S2_legal_statutory]** *Careful observation makes clear why secured transaction perfection filings* → `are so important.  The filing is the only way to perfect a security interest in a debtor’s inventory.  The filing is the only way to perfect a security interest in a debtor’s accounts receivable.  The filing is the`
- **[Off-Topic WikiText-2]** *Asahi , like all the other Japanese battleships of the time , was fitted with four Barr and Stroud FA3 coincid...* → `sights . The ships were also fitted with a 10-inch ( 250 mm ) gun , which was the largest gun ever mounted on a Japanese warship . The gun was mounted on a rotating turret , which was controlled by`

## 6. Publication Figure & Output Artifacts

- Figure: `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/figures/p3_suite_a_gemma2.png`
- Summary JSON: `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/summary.csv`
- Blind Gen Audit JSON: `llm_efe_picbreeder/outputs/p3_suite_a_gemma2_2b/blind_gen_audit.json`
- Zero-Leak Audit: `0` leaks across `10` scanned files (`PASS = True`).
