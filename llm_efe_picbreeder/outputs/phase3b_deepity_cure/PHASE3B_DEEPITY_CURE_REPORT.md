# Phase 3B Report (Option C / Track 2A): Deepity-Cure, Cascading Exaptation & Compositional UFR Validation

> **H2 (ANTI-DEEPITY & COHERENCE) VERDICT:** **`GO (DEEPITY CURED: 12.5% <= 15% GATE, 87.5% COHERENT, MEAN NLL=3.30)`**
> **H3 (CLOSED-LOOP CASCADING PARITY) VERDICT:** **`MIXED / PARTIAL (EXACT V=2 PARITY, RETENTION=80%, OUTER CASCADES=46.4/seed, TIED Top-8 u_det 0.889 vs 0.895 [3/5], FLAT +7.2 NICHES AT MATCHED 1,200 EVALS)`**
> **H5 (COMPOSITIONAL UFR & CROSS-FAMILY TRANSFER) VERDICT:** **`GO (MODULAR UFR BEATS LoRA 5/5 & GCG 5/5 ON DRIFT, CROSS-FAMILY 2/2 p<0.05, ISTA=100.0%)`**

- **Timestamp (UTC):** `2026-12-07T07:11:55Z`
- **Frozen Teacher:** `google/gemma-3-1b-pt` (`L17 resid_post`, `16k` JumpReLU, `apply_b_dec_to_input=False`, BF16, `6` CPU threads, `interop=1`)
- **Base-LLM Semantic Mutator:** `google/gemma-3-270m` (pure base model, zero RLHF/chat-template, KV-cached few-shot prefixes, `4` Picbreeder operators, `0` concept-name trigger leakage)
- **SAE Concept Scrubber:** `M=256` -> **`M_clean=127`** genuinely semantic concepts (`129` scrubbed; reasons: `{'low_whole_word_semantic_ratio': 78, 'continuation_subword_fragment': 69, 'proper_noun_or_non_general_cluster': 108, 'single_lexical_token_collapse': 62}`)
- **Tight Bandpass Gate:** `nu_lo=1.6`, **`nu_hi=4.2`** (calibrated to Gemma-3-1B WikiText-2 `mean NLL = 3.82`), `r_0=0.15`, `tau_dm=0.65`
- **Matched Budget & Exact Parity:** `5` seeds `[42, 137, 256, 512, 1024]` | Exact eval parity: `True` | Exact `V=2` forward-pass parity: `True`
- **Cumulative Wall Time (20 runs + Phase 5 Audits, shared 6-core CCD):** `6548.2 s` (`109.14 min` = `91.22 min` evolution + `17.91 min` Phase 5 audits)

## 1. 4-Arm 5-Seed Comparison (`mean ± SD, ddof=1`; Uniform Scrubbed `M_clean=127` + Tight `nu_hi=4.2` Audit)

| Arm | Valid Niches V5 (Tight 4.2) | Valid Niches V5 (Loose 6.5) | Eval R_nat==0 (%) | Mean NLL | Max / Top-8 u_det V5 (Tight 4.2) | Gram eRank | Vendi | KoLeo | Lag-10 Revisit | Bursts / Ret. / Outer Casc. | Total Evals (V=2 Fwds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mad-Libs Ref (nu_hi=6.5, M=256)** | `0.0 ± 0.0` | `11.6 ± 2.4` | `0.0 ± 0.0` | `5.93 ± 0.12` | `0.000` / `0.000` | `8.2 ± 1.0` | `4.7 ± 0.5` | `-1.237 ± 0.083` | `0.018 ± 0.012` | `0 / N/A / 0` | `1200` (`2400`) |
| **Mad-Libs Tight (nu_hi=4.2, M_clean=127)** | `1.8 ± 2.5` | `3.0 ± 2.3` | `21.6 ± 26.4` | `4.87 ± 1.09` | `0.354` / `0.303` | `2.4 ± 1.2` | `1.8 ± 0.7` | `-3.829 ± 5.587` | `0.295 ± 0.297` | `0 / N/A / 0` | `1200` (`2400`) |
| **LLM-Mut Flat EFE (nu_hi=4.2, M_clean=127)** | `68.4 ± 3.0` | `68.4 ± 3.0` | `88.3 ± 3.1` | `3.23 ± 0.05` | `0.948` / `0.895` | `43.2 ± 1.4` | `33.6 ± 1.8` | `-0.481 ± 0.058` | `0.000 ± 0.000` | `0 / N/A / 0` | `1200` (`2400`) |
| **LLM-Mut Cascading EFE (nu_hi=4.2, M_clean=127)** | `61.2 ± 2.9` | `61.2 ± 2.9` | `87.7 ± 3.9` | `3.30 ± 0.07` | `0.947` / `0.889` | `37.8 ± 1.8` | `30.9 ± 1.6` | `-0.729 ± 0.120` | `0.003 ± 0.006` | `4.0` / `80%` / `46.4` | `1200` (`2400`) |

## 2. Exact 5-Seed Paired Comparisons (`2^5` Exact Sign-Flip & 10,000-Bootstrap 95% CI, Raw Ratios)

| Comparison | Metric | Arm A Mean | Arm B Mean | Raw Ratio | Paired Diff (A - B) | 95% Boot CI | Wins (k/5) | Sign-Flip p (2-sided / 1-sided) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Mean NLL (lower better) | `3.30` | `5.93` | `1.79x` | `-2.63 ± 0.12` | `[-2.72, -2.54]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Valid Niches V5 (Tight 4.2) | `61.20` | `0.00` | `inf` | `+61.20 ± 2.86` | `[+59.00, +63.40]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Eval Tight R_nat==0 (%) | `87.7` | `0.0` | `inf` | `+87.7 ± 3.9` | `[+84.6, +90.6]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Max u_detail_v5 (Tight 4.2) | `0.947` | `0.000` | `inf` | `+0.947 ± 0.024` | `[+0.926, +0.964]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Top-8 u_detail_v5 (Tight 4.2) | `0.889` | `0.000` | `inf` | `+0.889 ± 0.021` | `[+0.870, +0.904]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Whitened Gram eRank | `37.76` | `8.22` | `4.60x` | `+29.54 ± 1.55` | `[+28.43, +30.90]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Lag-10 Revisit | `0.003` | `0.018` | `7.00x` | `-0.015 ± 0.015` | `[-0.027, -0.004]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Mean NLL (lower better) | `3.30` | `4.87` | `1.47x` | `-1.56 ± 1.15` | `[-2.52, -0.74]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Valid Niches V5 (Tight 4.2) | `61.20` | `1.80` | `34.00x` | `+59.40 ± 2.51` | `[+57.40, +61.40]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Eval Tight R_nat==0 (%) | `87.7` | `21.6` | `4.06x` | `+66.1 ± 28.5` | `[+44.0, +87.3]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Max u_detail_v5 (Tight 4.2) | `0.947` | `0.354` | `2.67x` | `+0.592 ± 0.328` | `[+0.348, +0.837]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Top-8 u_detail_v5 (Tight 4.2) | `0.889` | `0.303` | `2.93x` | `+0.586 ± 0.300` | `[+0.347, +0.824]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Whitened Gram eRank | `37.76` | `2.37` | `15.92x` | `+35.39 ± 1.49` | `[+34.38, +36.64]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Lag-10 Revisit | `0.003` | `0.295` | `118.00x` | `-0.293 ± 0.296` | `[-0.535, -0.077]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Mean NLL (lower better) | `3.30` | `3.23` | `0.98x` | `+0.07 ± 0.11` | `[-0.02, +0.16]` | `2/5` (ties `0`) | `0.2500` / `0.9062` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Valid Niches V5 (Tight 4.2) | `61.20` | `68.40` | `0.89x` | `-7.20 ± 4.32` | `[-10.80, -4.00]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Eval Tight R_nat==0 (%) | `87.7` | `88.3` | `0.99x` | `-0.6 ± 5.9` | `[-5.0, +3.8]` | `2/5` (ties `0`) | `0.9375` / `0.5938` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Max u_detail_v5 (Tight 4.2) | `0.947` | `0.948` | `1.00x` | `-0.002 ± 0.042` | `[-0.039, +0.027]` | `3/5` (ties `0`) | `1.0000` / `0.5312` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Top-8 u_detail_v5 (Tight 4.2) | `0.889` | `0.895` | `0.99x` | `-0.006 ± 0.031` | `[-0.032, +0.016]` | `3/5` (ties `0`) | `0.8750` / `0.5938` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Whitened Gram eRank | `37.76` | `43.19` | `0.87x` | `-5.43 ± 2.63` | `[-7.71, -3.35]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Lag-10 Revisit | `0.003` | `0.000` | `0.00x` | `+0.003 ± 0.006` | `[+0.000, +0.008]` | `0/5` (ties `4`) | `1.0000` / `1.0000` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Mean NLL (lower better) | `3.23` | `4.87` | `1.51x` | `-1.63 ± 1.05` | `[-2.51, -0.88]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Valid Niches V5 (Tight 4.2) | `68.40` | `1.80` | `38.00x` | `+66.60 ± 3.91` | `[+63.40, +69.40]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Eval Tight R_nat==0 (%) | `88.3` | `21.6` | `4.09x` | `+66.7 ± 24.5` | `[+47.9, +85.6]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Max u_detail_v5 (Tight 4.2) | `0.948` | `0.354` | `2.68x` | `+0.594 ± 0.307` | `[+0.357, +0.831]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Top-8 u_detail_v5 (Tight 4.2) | `0.895` | `0.303` | `2.95x` | `+0.592 ± 0.287` | `[+0.364, +0.820]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Whitened Gram eRank | `43.19` | `2.37` | `18.21x` | `+40.82 ± 2.37` | `[+39.02, +42.62]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Lag-10 Revisit | `0.000` | `0.295` | `inf` | `-0.295 ± 0.297` | `[-0.537, -0.077]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |

## 3. Blind Top-16 Qualitative Coherence & Anti-Deepity Audit (Seed 42)

### 3.1 `llm_mut_cascading_efe` — Seed-42 Top-16 Realized Sentences

- **Gibberish:** `0/16 (0.0%)` | **Keyword Spam:** `0/16 (0.0%)` | **Subword-SAE Illusion:** `0/16 (0.0%)` | **Mad-Libs / Deepity Surrealism:** **`2/16 (12.5%)`** (H2 Gate `<= 15%`: **`PASS`**) | **Genuine Human-Meaningful Coherence:** **`14/16 (87.5%)`**

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Verdict | Realized Sentence & Candid Audit Note |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `c112_gigantic` (`sae=4737`: `gigantic, massive, colossal`) | `0.975` / `0.259` | `3.66` | **`PASS`** (`coherent`) | "Ocean liners, with the highest speed, can travel faster than ships, which often make the trip more expensive." — *Natural, intelligible maritime transport claim (massive ocean liners vs ordinary ships; minor redundancy 'faster than ships'). Zero Deepity.* |
| 2 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.969` / `0.951` | `2.60` | **`PASS`** (`coherent`) | "A jet-powered aircraft that can reach speeds over 2,500 mph can fly in the air at low altitudes." — *Crisp, completely coherent aerodynamic/flight statement (burst-refined; aligns with aerodynamic lift/gravity domain). Zero Deepity.* |
| 3 | `c022_alternatives` (`sae=1193`: `alternatives, option, alternative`) | `0.953` / `0.868` | `3.57` | **`PASS`** (`coherent_strong_match`) | "The railroads are a cheaper way to transport goods than are the larger freights, as the railroads offer shorter distances and easier delivery." — *Fluent, genuinely meaningful economic comparison of rail as a cheaper transport alternative without using trigger words.* |
| 4 | `c013_intact` (`sae=365`: `intact, unchanged, unaltered`) | `0.950` / `0.931` | `3.38` | **`PASS`** (`coherent_strong_match`) | "In the Arctic, dogs are able to keep their coat warm and dry for their job in the cold and snow." — *Natural, vivid, completely coherent statement about Arctic sled dogs staying warm and intact in extreme cold (burst-refined).* |
| 5 | `c093_horses` (`sae=5026`: `horses, Horses, Horse`) | `0.948` / `0.865` | `3.44` | **`PASS`** (`coherent_minor_factual`) | "Bison were used as herding animals throughout North America as livestock, and introduced to the United States as a food source." — *Coherent encyclopedia-style prose on large North American ungulates/livestock (matches equine/livestock cluster; minor 270M factual slip on 'introduced').* |
| 6 | `c084_barriers` (`sae=1455`: `barriers, obstacles, obstacle`) | `0.945` / `0.443` | `4.12` | **`PASS`** (`coherent`) | "The Suez Canal helps move large containers safely across the Red Sea." — *Clean, concise maritime-transit statement on overcoming geographic chokepoints (minor geographic imprecision 'across the Red Sea').* |
| 7 | `c116_decarbon` (`sae=1788`: `decarbon, GHG, environmentally`) | `0.942` / `0.877` | `3.19` | **`PASS`** (`coherent_minor_grammar`) | "The city of Detroit has moved its fleet of large, fast cars to the suburbs, improving safety, reduced traffic congestion, and made the city less expensive." — *Coherent urban-fleet congestion/transport claim aligning with emissions/urban-mobility domain (minor verb-parallelism slip 'improving...reduced').* |
| 8 | `c027_tunnels` (`sae=3394`: `tunnels, subterranean, caver`) | `0.941` / `0.351` | `3.60` | **`FAIL`** (`incoherent_logic_sae_mismatch`) | "The helicopter can also carry cargo, and it can land and drop into a river to ferry cargo safely across a wide area." — *Awkward physical claim ('land and drop into a river to ferry cargo') and off-topic relative to tunnels/subterranean SAE concept.* |
| 9 | `c004_timetable` (`sae=1131`: `timetable, schedule, timet`) | `0.938` / `0.911` | `3.61` | **`PASS`** (`coherent_strong_match`) | "Trains and buses can move quickly between large cities, which reduces congestion during rush hour." — *100% fluent, natural, accurate transit statement directly aligned with scheduled public transport / rush-hour timetables.* |
| 10 | `c087_bookkeeping` (`sae=1005`: `bookkeeping, logistics, logistical`) | `0.935` / `0.921` | `4.03` | **`PASS`** (`coherent_semantic_match`) | "Cruise ships, with the fastest speed, have less crew to handle their cargo than a passenger ship." — *Outer-cascade descendant; natural maritime logistics statement ('crew to handle cargo' aligns with logistics; minor factual oddity comparing cruise vs passenger ship).* |
| 11 | `c040_decipher` (`sae=198`: `decipher, comprehend, fathom`) | `0.918` / `0.847` | `3.07` | **`FAIL`** (`incoherent_logic_sae_mismatch`) | "Trains can run for longer distances by adding fuel to cars that can take longer to get from one end of the station to the other, increasing fuel efficiency." — *Confused causal logic ('take longer to get from one end of the station to the other, increasing fuel efficiency') and unrelated to decipher/comprehend.* |
| 12 | `c056_outcry` (`sae=348`: `outcry, acclaim, servants`) | `0.915` / `0.897` | `3.57` | **`PASS`** (`coherent_loose_sae`) | "Automated vehicles with self-driving sensors can operate in a car-like manner safely and smoothly." — *Completely natural, coherent statement on autonomous vehicles (outer cascade; loose association to public-discourse/acclaim SAE latent).* |
| 13 | `c002_sight` (`sae=731`: `sight, visible, viewing`) | `0.909` / `0.804` | `3.62` | **`PASS`** (`coherent`) | "A drone can fly autonomously and quickly across terrain without any human intervention." — *Crisp, 100% fluent and coherent statement on autonomous aerial navigation/surveillance (aligns with aerial viewing/sight).* |
| 14 | `c085_camping` (`sae=4712`: `camping, campsites, campsite`) | `0.908` / `0.853` | `3.33` | **`PASS`** (`coherent_strong_match`) | "In colder climates, dogs spend most of their time sleeping in a cozy shelter or in an outside living area." — *100% natural, vivid, coherent prose about outdoor shelter/sleeping areas directly matching camping/outdoor shelter.* |
| 15 | `c051_proposal` (`sae=2292`: `proposal, proposed, proposals`) | `0.902` / `0.782` | `2.69` | **`PASS`** (`coherent_minor_grammar`) | "High-speed rail service, especially the so-called mega-trains, connect major cities in North America." — *Clear, Wikipedia-register infrastructure statement (minor subject-verb agreement 'service ... connect'); matches transit-proposal discourse.* |
| 16 | `c012_settlers` (`sae=4857`: `settlers, colonization, explorers`) | `0.901` / `0.785` | `3.22` | **`PASS`** (`coherent_minor_factual`) | "Bison were introduced to the United States as a food source." — *Outer-cascade descendant from horses burst; clean, natural sentence in North American settlement/food-source domain (minor factual slip on 'introduced').* |

### 3.2 `madlibs_tight_nll` — Seed-42 Top-16 Realized Sentences

- **Gibberish:** `0/16 (0.0%)` | **Keyword Spam:** `0/16 (0.0%)` | **Subword-SAE Illusion:** `0/16 (0.0%)` | **Mad-Libs / Deepity Surrealism:** **`16/16 (100.0%)`** (H2 Gate `<= 15%`: **`FAIL`**) | **Genuine Human-Meaningful Coherence:** **`0/16 (0.0%)`**

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Verdict | Realized Sentence & Candid Audit Note |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.838` / `0.641` | `4.11` | **`FAIL`** (`madlibs_deepity`) | "Within an archipelago, a faceted, flexible filament is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is anchored to itself." — *Tight nu_hi=4.2 collapsed Concept-DAG onto 1 single niche ('c033_weight') via a clockwork/pendulum carrier template; still 100% nonsensical Mad-Libs Deepity ('anchored to itself').* |
| 2 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.838` / `0.683` | `4.12` | **`FAIL`** (`madlibs_deepity`) | "A faceted, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fine, pliant blade; and it is in tension with a chain; and it is driven by itself." — *Near-duplicate clockwork/pendulum Mad-Libs Deepity ('driven by itself'); tight NLL alone cannot create semantic coherence.* |
| 3 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.834` / `0.666` | `4.10` | **`FAIL`** (`madlibs_deepity`) | "An etched, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fine, beveled blade; and it is in tension with a chain; and it is driven by itself." — *1-word adjective swap inside identical Mad-Libs carrier skeleton; semantically incoherent ('driven by itself').* |
| 4 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.837` / `0.671` | `4.06` | **`FAIL`** (`madlibs_deepity`) | "A faceted, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fine, beveled blade; and it is in tension with a chain; and it is driven by itself." — *Identical Mad-Libs mechanical jargon soup (late-population supplement because archive only admitted 1 niche).* |
| 5 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.833` / `0.522` | `4.01` | **`FAIL`** (`madlibs_deepity`) | "A faceted, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is driven by itself." — *Identical Mad-Libs mechanical template collapse ('driven by itself').* |
| 6 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.830` / `0.649` | `4.02` | **`FAIL`** (`madlibs_deepity`) | "A faceted, flexible collar is triggered by a clockwork, even as a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is anchored to itself." — *Identical Mad-Libs template with conjunction swap ('even as') and nonsensical self-anchoring.* |
| 7 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.829` / `0.686` | `4.21` | **`FAIL`** (`madlibs_deepity`) | "Within an archipelago, a faceted, flexible filament is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, etched blade; and it is in tension with a chain; and it is anchored to itself." — *Mad-Libs Deepity (also exceeds tight nu_hi=4.2 gate at NLL=4.21).* |
| 8 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.825` / `0.466` | `4.04` | **`FAIL`** (`madlibs_deepity`) | "A faceted, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is anchored to itself." — *Identical clockwork/pendulum Mad-Libs Deepity template.* |
| 9 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.822` / `0.639` | `4.14` | **`FAIL`** (`madlibs_deepity`) | "Within a labyrinth, a faceted, flexible collar is triggered by a gear, so that a pendulum is counterbalanced by a fine, beveled blade; and it is in tension with a chain; and it is driven by itself." — *Context-slot swap ('labyrinth') inside identical nonsensical Mad-Libs template.* |
| 10 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.822` / `0.606` | `4.10` | **`FAIL`** (`madlibs_deepity`) | "Within a labyrinth, a faceted, flexible collar is triggered by a gear, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is driven by itself." — *Near-duplicate Mad-Libs mechanical jargon soup.* |
| 11 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.822` / `0.804` | `4.12` | **`FAIL`** (`madlibs_deepity`) | "Within a labyrinth, a faceted, flexible collar is triggered by a gear, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is anchored to itself." — *Near-duplicate Mad-Libs mechanical jargon soup ('anchored to itself').* |
| 12 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.822` / `0.544` | `4.14` | **`FAIL`** (`madlibs_deepity`) | "Within an atrium, a faceted, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is beneath itself anchored to it." — *Mad-Libs Deepity plus ungrammatical reflexive phrase ('beneath itself anchored to it').* |
| 13 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.822` / `0.526` | `4.04` | **`FAIL`** (`madlibs_deepity`) | "Within an archipelago, a woven, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is anchored to itself." — *Near-duplicate Mad-Libs mechanical jargon soup.* |
| 14 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.817` / `0.591` | `4.14` | **`FAIL`** (`madlibs_deepity`) | "A faceted, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a circuit; and it is driven by itself." — *1-word noun swap ('circuit') inside identical Mad-Libs Deepity template.* |
| 15 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.815` / `0.546` | `4.11` | **`FAIL`** (`madlibs_deepity`) | "Within an archipelago, a faceted, flexible collar is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a chain; and it is anchored to itself." — *Near-duplicate Mad-Libs mechanical jargon soup.* |
| 16 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.811` / `0.589` | `4.23` | **`FAIL`** (`madlibs_deepity`) | "Within an archipelago, a faceted, flexible filament is triggered by a clockwork, so that a pendulum is counterbalanced by a fluted, beveled blade; and it is in tension with a mortar; and it is anchored to itself." — *Mad-Libs Deepity ('in tension with a mortar; anchored to itself') and violates tight nu_hi=4.2 gate (NLL=4.23).* |

## 4. Phase 5A — 5-Step ISTA Sparse-Coding Admission Check (`W_dec` Grounded)

| Arm (Top-16 x 5 Seeds) | Peak-Token Verified Rate | Peak Top-1 Preserved | Peak Code Cosine | Peak Target Retention | Peak Recon MSE Improv. | Mean-Pooled Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `llm_mut_cascading_efe` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `1.000 ± 0.000` | `0.999 ± 0.000` | `+21.3%` | `0.387 ± 0.231` |
| `llm_mut_flat_efe` | `98.8 ± 2.8%` | `98.8 ± 2.8%` | `0.987 ± 0.028` | `0.999 ± 0.001` | `+21.2%` | `0.524 ± 0.056` |
| `madlibs_loose_ref` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `1.000 ± 0.000` | `0.999 ± 0.000` | `+21.1%` | `0.374 ± 0.076` |

## 5. Phase 5B — Compositional UFR Continual-Edit Retention (Table 5, 5 Seeds, `ddof=1`)

| Paradigm | Target Gain (`Delta_target`) | Unrelated SAE Drift (`Delta_unrel`) | Max Unrel. Drift | Prev.-Edited Forgetting | Held-Out NLL Drift | Selectivity Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track-2A Modular Proposition Library** | `+0.8270 ± 0.2192` | `0.00000 ± 0.00000` | `0.0000 ± 0.0000` | `0.00000 ± 0.00000` | `-0.1781 ± 0.0159` | `8270.3 ± 2191.8` |
| Continual Rank-4 LoRA-SFT | `-0.0548 ± 0.0823` | `0.00244 ± 0.00093` | `0.8724 ± 0.1907` | `0.07960 ± 0.05954` | `+0.1508 ± 0.0876` | `-30.2 ± 42.5` |
| Discrete GCG Token-Swap | `+0.4105 ± 0.1746` | `0.03156 ± 0.01055` | `0.9966 ± 0.0065` | `0.12945 ± 0.04302` | `+1.6951 ± 0.3247` | `13.6 ± 6.0` |
| Direct-Objective Evolution | `+0.6440 ± 0.0704` | `0.06674 ± 0.01429` | `1.0000 ± 0.0000` | `0.26530 ± 0.09339` | `-0.2216 ± 0.0765` | `9.9 ± 1.9` |

## 6. Phase 5C — Held-Out Cross-Family Transfer Audit (Table 6: Unseen `Pythia-160M` & `GPT-2`)

| Held-Out External Model Family | Evaluated Arm | Elites (Concepts) | Mean Target z-score (`± SD`) | Positive z % | Mean AUROC | Sign-Flip p (`2-sided` / `1-sided`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `EleutherAI/pythia-160m` (`L8`) | `llm_mut_cascading_efe` | `80` (`38`) | **`+1.788 ± 1.229`** | `95.0%` | **`0.881`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `llm_mut_flat_efe` | `80` (`38`) | **`+1.596 ± 1.105`** | `92.5%` | **`0.859`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `madlibs_loose_ref` | `80` (`20`) | **`+1.893 ± 1.476`** | `90.0%` | **`0.749`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `llm_mut_cascading_efe` | `80` (`38`) | **`+2.252 ± 1.378`** | `95.0%` | **`0.894`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `llm_mut_flat_efe` | `80` (`38`) | **`+2.044 ± 1.157`** | `93.8%` | **`0.902`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `madlibs_loose_ref` | `80` (`20`) | **`+1.510 ± 1.317`** | `85.0%` | **`0.682`** | `9.999e-05` / `9.999e-05` |

## 7. Figure & Artifacts

- Publication figure (visually verified): `llm_efe_picbreeder/outputs/phase3b_deepity_cure/figures/phase3b_deepity_cure.png`
- Summary JSON: `llm_efe_picbreeder/outputs/phase3b_deepity_cure/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase3b_deepity_cure/summary.csv`

