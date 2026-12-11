# Phase 3B Report (Option C / Track 2A): Deepity-Cure, Cascading Exaptation & Compositional UFR Validation

> **H2 (ANTI-DEEPITY & COHERENCE) VERDICT:** **`PENDING_BLIND_INSPECTION`**
> **H3 (CLOSED-LOOP CASCADING PARITY) VERDICT:** **`MIXED / PARTIAL (EXACT V=2 PARITY, RETENTION=70%, OUTER CASCADES=44.4/seed, TIED Top-8 u_det 0.881 vs 0.897 [3/5], FLAT +10.2 NICHES AT MATCHED 1,200 EVALS)`**
> **H5 (COMPOSITIONAL UFR & CROSS-FAMILY TRANSFER) VERDICT:** **`MIXED / PARTIAL (vs LoRA 1/5, vs GCG 0/5, CROSS-FAMILY 2/2, ISTA=100.0%)`**

- **Timestamp (UTC):** `2026-12-10T22:10:13Z`
- **Frozen Teacher:** `google/gemma-3-1b-pt` (`L17 resid_post`, `16k` JumpReLU, `apply_b_dec_to_input=False`, BF16, `6` CPU threads, `interop=1`)
- **Base-LLM Semantic Mutator:** `google/gemma-3-270m` (pure base model, zero RLHF/chat-template, KV-cached few-shot prefixes, `4` Picbreeder operators, `0` concept-name trigger leakage)
- **SAE Concept Scrubber:** `M=256` -> **`M_clean=125`** genuinely semantic concepts (`131` scrubbed; reasons: `{'low_whole_word_semantic_ratio': 78, 'continuation_subword_fragment': 69, 'proper_noun_or_non_general_cluster': 108, 'single_lexical_token_collapse': 65}`)
- **Tight Bandpass Gate:** `nu_lo=1.6`, **`nu_hi=4.2`** (calibrated to Gemma-3-1B WikiText-2 `mean NLL = 3.82`), `r_0=0.15`, `tau_dm=0.65`
- **Matched Budget & Exact Parity:** `5` seeds `[42, 137, 256, 512, 1024]` | Exact eval parity: `True` | Exact `V=2` forward-pass parity: `True`
- **Cumulative Wall Time (20 runs + Phase 5 Audits, shared 6-core CCD):** `7550.4 s` (`125.84 min` = `98.97 min` evolution + `26.87 min` Phase 5 audits)

## 1. 4-Arm 5-Seed Comparison (`mean ± SD, ddof=1`; Uniform Scrubbed `M_clean=125` + Tight `nu_hi=4.2` Audit)

| Arm | Valid Niches V5 (Tight 4.2) | Distinct Text Clusters V5 (Tight 4.2, Jaccard 0.7) | Valid Niches V5 (Loose 6.5) | Eval R_nat==0 (%) | Mean NLL | Max / Top-8 u_det V5 (Tight 4.2) | Gram eRank | Vendi | KoLeo | Lag-10 Revisit | Bursts / Ret. / Outer Casc. | Total Evals (V=2 Fwds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mad-Libs Ref (nu_hi=6.5, M=256)** | `0.0 ± 0.0` | `0.0 ± 0.0` | `11.4 ± 2.1` | `0.0 ± 0.0` | `6.00 ± 0.07` | `0.000` / `0.000` | `8.3 ± 0.8` | `4.8 ± 0.3` | `-1.173 ± 0.078` | `0.017 ± 0.011` | `0 / N/A / 0` | `1200` (`2400`) |
| **Mad-Libs Tight (nu_hi=4.2, M_clean=127)** | `0.0 ± 0.0` | `0.0 ± 0.0` | `4.6 ± 1.9` | `0.0 ± 0.0` | `6.02 ± 0.66` | `0.000` / `0.000` | `5.9 ± 1.5` | `3.6 ± 0.8` | `-1.118 ± 0.142` | `0.473 ± 0.381` | `0 / N/A / 0` | `1200` (`2400`) |
| **LLM-Mut Flat EFE (nu_hi=4.2, M_clean=127)** | `68.6 ± 3.8` | `156.6 ± 7.3` | `68.6 ± 3.8` | `85.4 ± 5.1` | `3.30 ± 0.06` | `0.939` / `0.897` | `42.3 ± 1.1` | `32.7 ± 1.2` | `-0.519 ± 0.047` | `0.001 ± 0.003` | `0 / N/A / 0` | `1200` (`2400`) |
| **LLM-Mut Cascading EFE (nu_hi=4.2, M_clean=127)** | `58.4 ± 1.7` | `126.0 ± 5.7` | `58.4 ± 1.7` | `87.5 ± 2.8` | `3.34 ± 0.06` | `0.951` / `0.881` | `36.6 ± 1.3` | `29.4 ± 1.4` | `-0.584 ± 0.112` | `0.000 ± 0.000` | `4.0` / `70%` / `44.4` | `1200` (`2400`) |

## 2. Exact 5-Seed Paired Comparisons (`2^5` Exact Sign-Flip & Paired t 95% CI, Raw Ratios)

| Comparison | Metric | Arm A Mean | Arm B Mean | Raw Ratio | Paired Diff (A - B) | 95% Paired t CI | Wins (k/5) | Sign-Flip p (2-sided / 1-sided) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Mean NLL (lower better) | `3.34` | `6.00` | `1.80x` | `-2.66 ± 0.06` | `[-2.74, -2.58]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Valid Niches V5 (Tight 4.2) | `58.40` | `0.00` | `inf` | `+58.40 ± 1.67` | `[+56.32, +60.48]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Distinct Text Clusters V5 (Tight 4.2) | `126.00` | `0.00` | `inf` | `+126.00 ± 5.70` | `[+118.92, +133.08]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Eval Tight R_nat==0 (%) | `87.5` | `0.0` | `inf` | `+87.5 ± 2.8` | `[+84.1, +90.9]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Max u_detail_v5 (Tight 4.2) | `0.951` | `0.000` | `inf` | `+0.951 ± 0.019` | `[+0.926, +0.975]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Top-8 u_detail_v5 (Tight 4.2) | `0.881` | `0.000` | `inf` | `+0.881 ± 0.021` | `[+0.855, +0.906]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Whitened Gram eRank | `36.60` | `8.35` | `4.38x` | `+28.25 ± 1.05` | `[+26.95, +29.56]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_loose_ref` | Lag-10 Revisit | `0.000` | `0.017` | `inf` | `-0.017 ± 0.011` | `[-0.031, -0.004]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Mean NLL (lower better) | `3.34` | `6.02` | `1.80x` | `-2.68 ± 0.71` | `[-3.57, -1.80]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Valid Niches V5 (Tight 4.2) | `58.40` | `0.00` | `inf` | `+58.40 ± 1.67` | `[+56.32, +60.48]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Distinct Text Clusters V5 (Tight 4.2) | `126.00` | `0.00` | `inf` | `+126.00 ± 5.70` | `[+118.92, +133.08]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Eval Tight R_nat==0 (%) | `87.5` | `0.0` | `inf` | `+87.5 ± 2.8` | `[+84.1, +90.9]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Max u_detail_v5 (Tight 4.2) | `0.951` | `0.000` | `inf` | `+0.951 ± 0.019` | `[+0.926, +0.975]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Top-8 u_detail_v5 (Tight 4.2) | `0.881` | `0.000` | `inf` | `+0.881 ± 0.021` | `[+0.855, +0.906]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Whitened Gram eRank | `36.60` | `5.88` | `6.22x` | `+30.72 ± 1.54` | `[+28.81, +32.63]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_cascading_efe vs madlibs_tight_nll` | Lag-10 Revisit | `0.000` | `0.473` | `inf` | `-0.473 ± 0.381` | `[-0.946, -0.001]` | `4/5` (ties `1`) | `0.1250` / `0.0625` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Mean NLL (lower better) | `3.34` | `3.30` | `0.99x` | `+0.05 ± 0.07` | `[-0.04, +0.13]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Valid Niches V5 (Tight 4.2) | `58.40` | `68.60` | `0.85x` | `-10.20 ± 3.56` | `[-14.62, -5.78]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Distinct Text Clusters V5 (Tight 4.2) | `126.00` | `156.60` | `0.80x` | `-30.60 ± 9.04` | `[-41.83, -19.37]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Eval Tight R_nat==0 (%) | `87.5` | `85.4` | `1.02x` | `+2.1 ± 6.7` | `[-6.2, +10.4]` | `3/5` (ties `0`) | `0.5000` / `0.2500` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Max u_detail_v5 (Tight 4.2) | `0.951` | `0.939` | `1.01x` | `+0.012 ± 0.045` | `[-0.044, +0.068]` | `3/5` (ties `0`) | `0.5000` / `0.2500` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Top-8 u_detail_v5 (Tight 4.2) | `0.881` | `0.897` | `0.98x` | `-0.017 ± 0.034` | `[-0.059, +0.026]` | `3/5` (ties `0`) | `0.5000` / `0.7812` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Whitened Gram eRank | `36.60` | `42.30` | `0.87x` | `-5.70 ± 1.68` | `[-7.78, -3.62]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| `llm_mut_cascading_efe vs llm_mut_flat_efe` | Lag-10 Revisit | `0.000` | `0.001` | `inf` | `-0.001 ± 0.003` | `[-0.005, +0.002]` | `1/5` (ties `4`) | `1.0000` / `0.5000` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Mean NLL (lower better) | `3.30` | `6.02` | `1.83x` | `-2.73 ± 0.66` | `[-3.54, -1.91]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Valid Niches V5 (Tight 4.2) | `68.60` | `0.00` | `inf` | `+68.60 ± 3.78` | `[+63.90, +73.30]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Distinct Text Clusters V5 (Tight 4.2) | `156.60` | `0.00` | `inf` | `+156.60 ± 7.27` | `[+147.58, +165.62]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Eval Tight R_nat==0 (%) | `85.4` | `0.0` | `inf` | `+85.4 ± 5.1` | `[+79.1, +91.8]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Max u_detail_v5 (Tight 4.2) | `0.939` | `0.000` | `inf` | `+0.939 ± 0.034` | `[+0.896, +0.981]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Top-8 u_detail_v5 (Tight 4.2) | `0.897` | `0.000` | `inf` | `+0.897 ± 0.017` | `[+0.876, +0.918]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Whitened Gram eRank | `42.30` | `5.88` | `7.19x` | `+36.42 ± 2.15` | `[+33.75, +39.09]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| `llm_mut_flat_efe vs madlibs_tight_nll` | Lag-10 Revisit | `0.001` | `0.473` | `378.50x` | `-0.472 ± 0.382` | `[-0.947, +0.003]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |

## 3. Blind Top-16 Qualitative Coherence & Anti-Deepity Audit (Seed 42)

### `llm_mut_cascading_efe` — Seed-42 Top-16 Realized Sentences (Raw Dump Pending Manual Audit)

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Realized Sentence |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.987` / `0.877` | `3.53` | "The Stratotanker is a lightweight plane that can carry a crew of two people." |
| 2 | `c091_replacement` (`sae=8001`: `replacement, replacements, replace`) | `0.980` / `0.702` | `3.96` | "The Stratotanker is a lighter plane that can carry a crew of two people." |
| 3 | `c002_sight` (`sae=731`: `sight, visible, viewing`) | `0.973` / `0.890` | `3.50` | "A new satellite camera captured a different kind of cloud, one that was seen as the only evidence of large-scale dust cloud from space." |
| 4 | `c017_unrivalled` (`sae=315`: `unrivalled, unrival, expertly`) | `0.959` / `0.705` | `3.31` | "American Airlines flies its Airbus A350 freighter aircraft from Houston to New York, using a double-stacked cabin that holds three rows of seats." |
| 5 | `c105_savages` (`sae=14759`: `savages, tribe, tribes`) | `0.955` / `0.766` | `2.98` | "The North American bison herd moved across the continent from time to time to protect herds of cattle in Mexico, where large herds of bison have roamed freely for millennia." |
| 6 | `c003_clothing` (`sae=608`: `clothing, garments, apparel`) | `0.943` / `0.917` | `2.99` | "In cities, drivers are often wearing seat belts, although their awareness is often not as good as it is in rural areas." |
| 7 | `c012_settlers` (`sae=4857`: `settlers, colonization, explorers`) | `0.934` / `0.764` | `3.43` | "The North American bison herd moved across the continent from time to time to protect herds of cattle in Mexico." |
| 8 | `c114_decarbon` (`sae=1788`: `decarbon, GHG, environmentally`) | `0.934` / `0.820` | `3.71` | "As container ships become bigger and faster, they use less fuel and electricity than internal combustion engines." |
| 9 | `c022_alternatives` (`sae=1193`: `alternatives, option, alternative`) | `0.927` / `0.866` | `3.79` | "The satellite captured a new kind of cloud, one that was seen as the only evidence of large-scale dust cloud from space." |
| 10 | `c112_gigantic` (`sae=4737`: `gigantic, massive, colossal`) | `0.926` / `0.848` | `1.93` | "The airline has a fleet of Boeing 747-400s to fly to Europe, Asia and the Middle East." |
| 11 | `c124_revolutionized` (`sae=5926`: `revolutionized, immensely, tremendously`) | `0.921` / `0.857` | `2.19` | "The moon's orbit is one of the most elliptical and irregular in the universe, with a period of only 24 hours." |
| 12 | `c057_outcry` (`sae=348`: `outcry, acclaim, servants`) | `0.914` / `0.843` | `2.75` | "A fleet of autonomous vehicles can safely transport people, goods, and other objects from the local community to the city." |
| 13 | `c089_Employee` (`sae=2095`: `Employee, employee, Employee`) | `0.913` / `0.711` | `3.81` | "The city has hired employees from this new city, but their new jobs are outside the city." |
| 14 | `c041_decipher` (`sae=198`: `decipher, comprehend, fathom`) | `0.909` / `0.854` | `4.12` | "Trains are smoother to maneuver, faster to travel, and more efficient for efficient running." |
| 15 | `c039_caution` (`sae=320`: `caution, beware, avoid`) | `0.906` / `0.867` | `4.06` | "Drivers are trained to slow down or wait for a signal before approaching a roadway." |
| 16 | `c025_agriculture` (`sae=2272`: `agriculture, farmers, farming`) | `0.905` / `0.876` | `3.39` | "Crops and pastures grow well in the warm, moist air of the North Atlantic Ocean." |

### `madlibs_tight_nll` — Seed-42 Top-16 Realized Sentences (Raw Dump Pending Manual Audit)

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Realized Sentence |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `c079_units` (`sae=4521`: `units, atoms, unit`) | `0.384` / `0.055` | `4.76` | "Within a valley, a lattice is driven by an outer matrix, while a mirror is shaped by it." |
| 2 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.285` / `0.212` | `4.44` | "A cone is shaped by a compact lens." |
| 3 | `c009_tissues` (`sae=573`: `tissues, muscles, vasculature`) | `0.256` / `0.129` | `4.38` | "An outer membrane ignites a lens, while a cone is shaped by it, even as it is offset by itself with it; and it is linked with itself with a clamp." |
| 4 | `c027_tunnels` (`sae=3394`: `tunnels, subterranean, caver`) | `-0.012` / `-0.195` | `5.49` | "Within a valley, a lattice elevates an outer aperture, while a cone is shaped by it." |
| 5 | `c068_juxtap` (`sae=2805`: `juxtap, juxt, juxtaposition`) | `-0.047` / `-0.221` | `5.40` | "Within a terrace, a fibrous, outer membrane ignites a loom, while an ember attenuates a lens, whereas a lattice refines it, even as a silent cone is shaped by it; and it is beyond itself with it." |
| 6 | `c011_focus` (`sae=927`: `focus, focus, fokus`) | `-0.108` / `-0.218` | `5.29` | "Within a terrace, a lattice refines a compact lens, even as a cone is shaped by it." |
| 7 | `c053_zero` (`sae=1028`: `zero, positive, negative`) | `-0.286` / `-0.485` | `5.44` | "Within a valley, a lattice renews a matrix with it, before a cone is shaped by an outer aperture with it." |
| 8 | `c002_sight` (`sae=731`: `sight, visible, viewing`) | `-0.535` / `-0.480` | `6.64` | "Within a terrace, a lattice attenuates what is near." |
| 9 | `c037_philosophical` (`sae=2847`: `philosophical, philosophers, Philosophy`) | `-0.649` / `-0.944` | `6.04` | "What is here is near." |
| 10 | `c048_permanence` (`sae=2382`: `permanence, permanent, perman`) | `-0.875` / `-1.973` | `6.98` | "A grove is there." |
| 11 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.253` / `0.248` | `5.04` | "Within a valley, a cone is shaped by an outer aperture." |
| 12 | `c079_units` (`sae=4521`: `units, atoms, unit`) | `0.184` / `0.060` | `5.27` | "Within a valley, a lattice is driven by an outer matrix." |
| 13 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.154` / `0.182` | `5.16` | "Within a valley, a cone is shaped by an outer lattice." |
| 14 | `c079_units` (`sae=4521`: `units, atoms, unit`) | `0.151` / `-0.058` | `5.10` | "Within a valley, a lattice renews a matrix with a dome, while a cone is shaped by an outer core." |
| 15 | `c009_tissues` (`sae=573`: `tissues, muscles, vasculature`) | `0.144` / `-0.080` | `5.29` | "Within a valley, a lattice renews a fibrous matrix with a dome, while a cone is shaped by an outer aperture." |
| 16 | `c079_units` (`sae=4521`: `units, atoms, unit`) | `0.134` / `-0.149` | `5.65` | "Within a valley, an ambient lattice is driven by an outer aperture." |

## 4. Phase 5A — 5-Step ISTA Sparse-Coding Admission Check (`W_dec` Grounded)

| Arm (Top-16 x 5 Seeds) | Peak-Token Verified Rate | Peak Top-1 Preserved | Peak Code Cosine | Peak Target Retention | Peak Recon MSE Improv. | Mean-Pooled Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `llm_mut_cascading_efe` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `1.000 ± 0.000` | `0.999 ± 0.001` | `+21.4%` | `0.424 ± 0.128` |
| `llm_mut_flat_efe` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `1.000 ± 0.000` | `0.999 ± 0.001` | `+21.0%` | `0.387 ± 0.120` |
| `madlibs_loose_ref` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `1.000 ± 0.000` | `0.999 ± 0.001` | `+21.4%` | `0.312 ± 0.264` |

## 5. Phase 5B — Compositional UFR Continual-Edit Retention (Table 5, 5 Seeds, `ddof=1`)

| Paradigm | Target Gain (`Delta_target`) | Unrelated SAE Drift (`Delta_unrel`) | Max Unrel. Drift | Prev.-Edited Forgetting | Held-Out NLL Drift | Selectivity Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track-2A Modular Proposition Library** | `+0.7105 ± 0.1682` | `0.11199 ± 0.01054` | `1.0000 ± 0.0000` | `0.10786 ± 0.12350` | `-0.6776 ± 0.2165` | `6.4 ± 1.5` |
| Continual Rank-4 LoRA-SFT | `+0.0449 ± 0.0917` | `0.05422 ± 0.03866` | `0.6923 ± 0.2415` | `0.03738 ± 0.08332` | `-1.1387 ± 0.1108` | `1.6 ± 3.5` |
| Discrete GCG Token-Swap | `+0.3574 ± 0.1844` | `0.02817 ± 0.01092` | `0.9708 ± 0.0496` | `0.05813 ± 0.04722` | `+0.8246 ± 0.2013` | `12.2 ± 2.7` |
| Direct-Objective Evolution | `+0.6831 ± 0.1912` | `0.07642 ± 0.02411` | `1.0000 ± 0.0000` | `0.29100 ± 0.13397` | `-0.1062 ± 0.0539` | `9.3 ± 2.7` |

## 6. Phase 5C — Held-Out Cross-Family Transfer Audit (Table 6: Unseen `Pythia-160M` & `GPT-2`)

| Held-Out External Model Family | Evaluated Arm | Elites (Concepts) | Mean Target z-score (`± SD`) | Positive z % | Mean AUROC | Sign-Flip p (`2-sided` / `1-sided`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `EleutherAI/pythia-160m` (`L8`) | `llm_mut_cascading_efe` | `79` (`38`) | **`+2.054 ± 1.154`** | `94.9%` | **`0.898`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `llm_mut_flat_efe` | `80` (`41`) | **`+2.142 ± 1.254`** | `97.5%` | **`0.895`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `madlibs_loose_ref` | `80` (`24`) | **`+2.330 ± 1.397`** | `95.0%` | **`0.818`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `llm_mut_cascading_efe` | `79` (`38`) | **`+2.106 ± 1.294`** | `94.9%` | **`0.892`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `llm_mut_flat_efe` | `80` (`41`) | **`+2.340 ± 1.409`** | `96.2%` | **`0.880`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `madlibs_loose_ref` | `80` (`24`) | **`+2.011 ± 1.435`** | `92.5%` | **`0.744`** | `9.999e-05` / `9.999e-05` |

## Stage 2: Cure Factorial (main effects and interactions, uncured level minus cured level)

### Design `madlibs_band_bank_lex` (factors `['band', 'bank', 'lex']`)

Not analyzed; arms not run: `['fx_madlibs_band-tight_bank-clean_lex-raw', 'fx_madlibs_band-tight_bank-raw_lex-clean', 'fx_madlibs_band-tight_bank-raw_lex-raw', 'fx_madlibs_band-loose_bank-clean_lex-clean', 'fx_madlibs_band-loose_bank-clean_lex-raw', 'fx_madlibs_band-loose_bank-raw_lex-clean']`.

### Design `llm_band_bank` (factors `['band', 'bank']`)

Not analyzed; arms not run: `['fx_llm_band-tight_bank-raw', 'fx_llm_band-loose_bank-clean', 'fx_llm_band-loose_bank-raw']`.

### Design `generator_band_bank` (factors `['gen', 'band', 'bank']`)

Not analyzed; arms not run: `['fx_madlibs_band-tight_bank-raw_lex-clean', 'fx_madlibs_band-loose_bank-clean_lex-clean', 'fx_madlibs_band-loose_bank-raw_lex-clean', 'fx_llm_band-tight_bank-raw', 'fx_llm_band-loose_bank-clean', 'fx_llm_band-loose_bank-raw']`.

## Stage 2: Blinded Audit

No blinded export in this invocation (`--export-blind-audit` or `audit.blind_export.enabled`).

No human ratings imported (`--import-blind-ratings RATER=CSV ...`); no audit rates are reported.

## 7. Figure & Artifacts

- Publication figure (visually verified): `llm_efe_picbreeder/outputs/phase3b_deepity_cure/figures/phase3b_deepity_cure.png`
- Summary JSON: `llm_efe_picbreeder/outputs/phase3b_deepity_cure/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase3b_deepity_cure/summary.csv`

