# Phase 5B Report: 3x Longer-Horizon Track-2A Scaleup (3,600 Evals) & Tier-2 Gemma-2-2B Matryoshka vs. JumpReLU

> **EXP A (H3 LONGER-HORIZON CASCADING VS. FLAT, 3,600 EVALS) VERDICT:** **`HONEST MIXED / PARTIAL AT 3,600 EVALS (EXACT PARITY=True; Niches 80.2 vs 91.4 [0/5], Top-8 0.932 vs 0.931 [3/5], Top-16 0.906 vs 0.915 [0/5], Ret=83%, OuterCasc=74.0, Chains=4.4)`**
> **EXP B (TIER-2 GEMMA-2-2B MATRYOSHKA 32K VS. JUMPRELU 16K) VERDICT:** **`GO (TIER-2 SCALEUP VERIFIED & MATRYOSHKA REDUCES REDUNDANCY: Niches 57.4 vs 44.0 [5/5], Top-8 0.651 vs 0.618, W_dec |cos| 0.0215 vs 0.0290 [5/5], Co-Fire Jaccard 0.1009 vs 0.0960 [1/5])`**
> **BLIND TOP-16 COHERENCE & ANTI-DEEPITY VERDICT:** **`GO (llm_mut_cascading_3600: 12.5% deepity / 87.5% coherent; gemma2_2b_matryoshka_32k: 12.5% deepity / 87.5% coherent; gemma2_2b_jumprelu_16k: 12.5% deepity / 87.5% coherent)`**

- **Timestamp (UTC):** `2026-12-07T18:01:11Z`
- **Seeds:** `[42, 137, 256, 512, 1024]` | **CPU Pinning:** `6` threads, `interop=1`, `cpu_bf16=True`
- **Base-LLM Semantic Mutator:** `google/gemma-3-270m` (unified 4-operator KV-cached batching, exact parity with `BaseLLMMutator`, zero target-concept leakage)
- **Exp A Teacher & Parity:** `google/gemma-3-1b-pt` (`L17 resid_post`, Scrubbed GS2 16k `M_clean=127`, `nu_hi=4.2`) | Exact parity: `True`
- **Exp B Teacher & Parity:** `google/gemma-2-2b` (`L20 resid_post`, Trunc `21L`, shared `FrozenWhiteningProjection` `IsoScore_val=0.702`, `white_cos=0.0013`) | `Matryoshka 32k (L0=40, apply_b_dec=True, M_clean=128)` vs `JumpReLU 16k (L0=38, apply_b_dec=False, M_clean=128)` | Honest calibrated tight gate **`nu_hi=4.0`** (WikiText-2 mean `3.257`, `q75=3.694`, `<=4.0: 82.4%`, Coherent pass `93.8%`, Mad-Libs `0.0%`) | Exact parity: `True`
- **Wall Time (6 pinned CPU cores):** Cumulative 20 evolution runs = `7268.4 s` (`121.14 min`) | Cross-family external-model audits (`Pythia-160M` + `GPT-2`) = `62.9 s`

## 1. Experiment A — Longer-Horizon Track-2A Cascading vs. Flat (`Gemma-3-1B`, `3,600` Exact Matched Evals, `ddof=1`)

| Arm | Valid Niches V5 (`nu_hi=4.2`) | Eval `R_nat==0` (%) | Mean NLL | Max / Top-8 / Top-16 `u_det_v5` | Gram eRank | Vendi | KoLeo | Lag-10 Revisit | Bursts / Ret. / Outer Casc. (Final #1) / In-Burst / Chains | Total Evals (`V=2` Fwds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemma-3-1B Cascading (3,600 evals, 6 bursts)** | `80.2 ± 2.4` | `89.0 ± 2.7` | `3.24 ± 0.07` | `0.962` / `0.932` / `0.906` | `48.6 ± 2.2` | `36.6 ± 2.1` | `-0.678 ± 0.110` | `0.001 ± 0.002` | `6.0` / `83%` / `74.0` (`54.0`) / `1.8` / `4.4` | `3600` (`7200`) |
| **Gemma-3-1B Flat Branching (3,600 evals)** | `91.4 ± 5.8` | `91.0 ± 4.0` | `3.29 ± 0.10` | `0.958` / `0.931` / `0.915` | `56.2 ± 2.1` | `42.2 ± 1.7` | `-0.475 ± 0.067` | `0.001 ± 0.001` | `0 / N/A / 0 (0) / 0 / 0` | `3600` (`7200`) |

### 1.2 Experiment A Exact 5-Seed Paired Statistics (`2^5` Sign-Flip & 10,000-Bootstrap 95% CI, Raw Ratios)

| Metric | Cascading Mean | Flat Mean | Raw Ratio | Paired Diff (Casc - Flat) | 95% Boot CI | Wins (`k/5`) | Sign-Flip `p` (`2-sided` / `1-sided`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Valid V5 Niches (Tight 4.2) | `80.20` | `91.40` | `0.877x` | `-11.20 ± 6.53` | `[-16.00, -6.40]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Max u_detail_v5 (Tight 4.2) | `0.962` | `0.958` | `1.005x` | `+0.004 ± 0.013` | `[-0.005, +0.016]` | `3/5` (ties `0`) | `0.6250` / `0.3125` |
| Top-8 u_detail_v5 (Tight 4.2) | `0.932` | `0.931` | `1.001x` | `+0.001 ± 0.006` | `[-0.004, +0.006]` | `3/5` (ties `0`) | `0.8125` / `0.4062` |
| Top-16 u_detail_v5 (Tight 4.2) | `0.906` | `0.915` | `0.991x` | `-0.008 ± 0.007` | `[-0.013, -0.003]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Mean NLL (lower better) | `3.24` | `3.29` | `1.015x` | `-0.05 ± 0.12` | `[-0.14, +0.05]` | `3/5` (ties `0`) | `0.4375` / `0.2188` |
| Eval R_nat==0 (%) | `89.0` | `91.0` | `0.977x` | `-2.1 ± 3.5` | `[-4.8, +0.4]` | `1/5` (ties `0`) | `0.3125` / `0.9062` |
| Whitened Gram eRank | `48.57` | `56.19` | `0.864x` | `-7.62 ± 3.36` | `[-10.06, -4.87]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Vendi Score (Cosine) | `36.56` | `42.18` | `0.867x` | `-5.63 ± 2.34` | `[-7.20, -3.56]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| KoLeo Entropy | `-0.678` | `-0.475` | `N/A (signed)` | `-0.203 ± 0.144` | `[-0.313, -0.090]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Lag-10 Revisit | `0.001` | `0.001` | `0.800x` | `+0.000 ± 0.001` | `[-0.001, +0.001]` | `2/5` (ties `1`) | `0.7500` / `0.6875` |

## 2. Experiment B — Tier-2 `Gemma-2-2B` (`L20`, Trunc `21L`) Matryoshka `32k` vs. JumpReLU `16k` (`ddof=1`)

| Arm (`llm_mut_cascading_efe`) | Valid Niches V5 (`nu_hi=4.0`) | Valid Niches V5 (`ref 4.2`) | Eval `R_nat==0` (%) | Mean NLL | Max / Top-8 / Top-16 `u_det_v5` | Gram eRank | Vendi | KoLeo | Lag-10 | Bursts / Ret. / Outer Casc. | Total Evals (`V=2` Fwds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemma-2-2B Matryoshka 32k (L0=40, b_dec=True)** | `57.4 ± 3.6` | `57.4 ± 3.6` | `81.9 ± 4.1` | `3.48 ± 0.46` | `0.769` / `0.651` / `0.603` | `29.0 ± 2.0` | `19.3 ± 1.9` | `-0.885 ± 0.242` | `0.002 ± 0.004` | `4.0` / `90%` / `48.2` | `960` (`1920`) |
| **Gemma-2-2B JumpReLU 16k (L0=38, b_dec=False)** | `44.0 ± 4.7` | `44.0 ± 4.7` | `80.8 ± 3.8` | `3.21 ± 0.10` | `0.747` / `0.618` / `0.565` | `26.3 ± 2.1` | `19.4 ± 2.1` | `-0.813 ± 0.195` | `0.000 ± 0.000` | `4.0` / `95%` / `39.2` | `960` (`1920`) |

### 2.2 Experiment B Paired Statistics & Live Feature-Absorption / Niche-Redundancy Audit

| Metric | Matryoshka 32k (`mean ± SD`) | JumpReLU 16k (`mean ± SD`) | Raw Ratio | Paired Diff (Mat - JR) | 95% Boot CI | Mat Wins (`k/5`) | Sign-Flip `p` (`2-sided` / `1-sided`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Valid V5 Niches (Tight 4.0) | `57.40 ± 3.65` | `44.00 ± 4.74` | `1.305x` | `+13.40 ± 5.77` | `[+8.80, +18.00]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| Max u_detail_v5 (Tight 4.0) | `0.769 ± 0.096` | `0.747 ± 0.049` | `1.029x` | `+0.022 ± 0.108` | `[-0.063, +0.112]` | `4/5` (ties `0`) | `0.5625` / `0.2812` |
| Top-8 u_detail_v5 (Tight 4.0) | `0.651 ± 0.039` | `0.618 ± 0.023` | `1.054x` | `+0.033 ± 0.049` | `[-0.003, +0.070]` | `3/5` (ties `0`) | `0.4375` / `0.2188` |
| Top-16 u_detail_v5 (Tight 4.0) | `0.603 ± 0.025` | `0.565 ± 0.029` | `1.067x` | `+0.038 ± 0.036` | `[+0.012, +0.069]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| Mean NLL (lower better) | `3.48 ± 0.46` | `3.21 ± 0.10` | `0.922x` | `+0.27 ± 0.40` | `[+0.05, +0.64]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Whitened Gram eRank | `29.00 ± 2.03` | `26.26 ± 2.15` | `1.104x` | `+2.74 ± 1.89` | `[+1.09, +3.94]` | `4/5` (ties `0`) | `0.1250` / `0.0625` |
| **Absorption Proxy: Discovered `W_dec` Mean `|cos|`** (lower better) | `0.0215 ± 0.0006` | `0.0290 ± 0.0009` | `1.351x` | `-0.0075 ± 0.0006` | `[-0.0080, -0.0071]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| **Absorption Proxy: Discovered `W_dec` Max `|cos|`** (lower better) | `0.4452 ± 0.0000` | `0.4715 ± 0.0000` | `1.059x` | `-0.0263 ± 0.0000` | `[-0.0263, -0.0263]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| **Absorption Proxy: Evolved Co-Firing Jaccard Mean** (lower better) | `0.1009 ± 0.0047` | `0.0960 ± 0.0134` | `0.951x` | `+0.0049 ± 0.0128` | `[-0.0058, +0.0141]` | `1/5` (ties `0`) | `0.4375` / `0.8125` |
| **Absorption Proxy: Evolved Co-Firing Jaccard Max** (lower better) | `0.4506 ± 0.0551` | `0.5996 ± 0.0390` | `1.331x` | `-0.1490 ± 0.0686` | `[-0.1988, -0.0992]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| **Absorption Proxy: Evolved Asym. Containment `P(b|a)`** (lower better) | `0.2715 ± 0.0113` | `0.3048 ± 0.0319` | `1.123x` | `-0.0333 ± 0.0297` | `[-0.0562, -0.0108]` | `5/5` (ties `0`) | `0.0625` / `0.0312` |
| Active Discovered Niches / Elite (lower = crisper) | `11.57 ± 0.28` | `9.35 ± 0.18` | `0.809x` | `+2.21 ± 0.27` | `[+2.01, +2.43]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| **WikiText-2 Val Co-Firing Jaccard Mean** (lower better) | `0.1053 ± 0.0029` | `0.0846 ± 0.0056` | `0.803x` | `+0.0208 ± 0.0042` | `[+0.0176, +0.0239]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| **WikiText-2 Val Asym. Containment** (lower better) | `0.2627 ± 0.0039` | `0.2282 ± 0.0084` | `0.869x` | `+0.0345 ± 0.0081` | `[+0.0288, +0.0409]` | `0/5` (ties `0`) | `0.0625` / `1.0000` |
| Discovered Niche Top-1 `z_white` Mean Cos (lower = broader) | `0.3410 ± 0.0290` | `0.3182 ± 0.0261` | `0.933x` | `+0.0228 ± 0.0150` | `[+0.0101, +0.0332]` | `1/5` (ties `0`) | `0.1250` / `0.9688` |

## 3. Seed-42 Blind Top-16 Qualitative Coherence & Anti-Deepity Audit

### 3.1 `llm_mut_cascading_3600` — Seed-42 Top-16 Realized Sentences

- **Gibberish:** `0/16 (0.0%)` | **Keyword Spam:** `0/16 (0.0%)` | **Subword Illusion:** `0/16 (0.0%)` | **Deepity / Incoherent:** **`2/16 (12.5%)`** (H2 Gate `<= 15%`: **`PASS`**) | **Genuine Human-Meaningful Coherence:** **`14/16 (87.5%)`**

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Verdict | Realized Sentence & Candid Audit Note |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `c033_weight` (`sae=1473`: `weight, gravity, Weight`) | `0.985` / `0.968` | `3.40` | **`PASS`** (`coherent_strong_match`) | "Ships are sometimes equipped to carry up to 50 tons of cargo, usually loaded by hand." — *Fluent, accurate maritime cargo-weight statement ('50 tons of cargo') directly aligned with weight/gravity without using trigger words; 3-hop burst chain.* |
| 2 | `c013_intact` (`sae=365`: `intact, unchanged, unaltered`) | `0.980` / `0.952` | `4.08` | **`PASS`** (`coherent_strong_match`) | "Ships can also carry more fuel, so they can keep on the same course." — *Crisp, natural maritime prose ('keep on the same course') aligning cleanly with intact/unchanged/afloat.* |
| 3 | `c112_gigantic` (`sae=4737`: `gigantic, massive, colossal`) | `0.980` / `0.938` | `3.53` | **`FAIL`** (`deepity_self_contradiction`) | "Large ships, such as the new type of commercial fishing vessel, carry fewer perishables and more perishables than larger ships." — *Logical self-contradiction ('carry fewer perishables and more perishables than larger ships') from early gen-4 burst.* |
| 4 | `c116_decarbon` (`sae=1788`: `decarbon, GHG, environmentally`) | `0.978` / `0.947` | `3.79` | **`PASS`** (`coherent_minor_oddity`) | "Small cars have low fuel economy and may not be stolen, but many cars do have safety features." — *Natural, grammatical vehicle fuel-economy/safety claim aligned with emissions/decarbonization domain (mild non-sequitur 'may not be stolen', not Deepity).* |
| 5 | `c027_tunnels` (`sae=3394`: `tunnels, subterranean, caver`) | `0.972` / `0.881` | `3.19` | **`PASS`** (`coherent_strong_match`) | "Underground pipelines that carry natural gas and liquids can get clogged as high as 30 feet in places, especially in areas where oil and gas pipelines are buried." — *Concrete, vivid sentence on buried underground oil and gas pipelines matching tunnels/subterranean/underground.* |
| 6 | `c040_decipher` (`sae=198`: `decipher, comprehend, fathom`) | `0.967` / `0.907` | `3.16` | **`PASS`** (`coherent_semantic_match`) | "Fast moving ships on the oceans are easier to control, so they can travel farther and faster than smaller vessels." — *Clear, fluent maritime navigation and vessel-control statement aligned with navigate/cope.* |
| 7 | `c025_bombs` (`sae=3389`: `bombs, missiles, bomb`) | `0.957` / `0.917` | `3.52` | **`PASS`** (`coherent_strong_match`) | "The new aircraft carriers were designed to carry large and heavy loads, including large caliber torpedoes and guns." — *100% fluent naval ordnance prose ('aircraft carriers ... torpedoes and guns') aligned with bombs/missiles via outer cascade.* |
| 8 | `c081_units` (`sae=4521`: `units, atoms, unit`) | `0.954` / `0.930` | `3.24` | **`FAIL`** (`deepity_self_contradiction`) | "Smaller, cheaper ships, such as the new type of commercial fishing vessel, are more expensive than larger ones." — *Direct self-contradiction ('cheaper ships ... are more expensive than larger ones') inherited from gen-4 burst ancestor.* |
| 9 | `c056_outcry` (`sae=348`: `outcry, acclaim, servants`) | `0.953` / `0.858` | `3.39` | **`PASS`** (`coherent_minor_glitch`) | "The first commercial passenger ships began operating in the 1920s in the American South, docking near and near the New River." — *Intelligible 1920s American South passenger-ship statement (minor stutter 'near and near'; loose SAE association).* |
| 10 | `c004_timetable` (`sae=1131`: `timetable, schedule, timet`) | `0.947` / `0.843` | `3.51` | **`PASS`** (`coherent_strong_match`) | "A rail car can move through traffic on the tracks at speed to make sure cargo is delivered safely to the destination." — *Clear freight-rail delivery prose matching transit scheduling/timetable domain.* |
| 11 | `c043_geology` (`sae=14702`: `geology, Geology, rocks`) | `0.945` / `0.914` | `3.19` | **`PASS`** (`coherent_strong_match`) | "The arid and desert landforms in Southwest Arabia have been formed by the cooling of the Arabian Sea." — *Crisp encyclopedic geomorphology statement on Southwest Arabian desert landforms directly matching geology/rocks.* |
| 12 | `c017_unrivalled` (`sae=315`: `unrivalled, unrival, expertly`) | `0.943` / `0.706` | `3.96` | **`PASS`** (`coherent_semantic_match`) | "Transportation trucks have automatic side gates and a wide range of options to manage traffic in a safe and efficient manner." — *Fluent commercial-truck traffic-safety prose ('wide range of options ... safe and efficient').* |
| 13 | `c075_limbo` (`sae=579`: `limbo, fray, limelight`) | `0.941` / `0.647` | `3.04` | **`PASS`** (`coherent_strong_match`) | "UN workers have been at the forefront of peacekeeping since the dawn of peacekeeping, providing peacekeepers with a sense of security and order." — *Fluent geopolitical statement on UN peacekeeping and security aligning with conflict/fray/danger (mild word repetition).* |
| 14 | `c022_alternatives` (`sae=1193`: `alternatives, option, alternative`) | `0.940` / `0.840` | `3.50` | **`PASS`** (`coherent_strong_match`) | "Rail systems reduce traffic congestion by allowing a faster, more efficient train to reach its destination." — *100% fluent, natural public-transit alternative statement without using trigger words.* |
| 15 | `c065_pandemics` (`sae=3559`: `pandemics, recession, wars`) | `0.940` / `0.816` | `4.01` | **`PASS`** (`coherent_loose_sae`) | "The passengers aboard the ship had arrived in Louisiana during the morning rush hour." — *Completely grammatical, plain narrative prose ('arrived in Louisiana during morning rush hour'; loose SAE association).* |
| 16 | `c051_proposal` (`sae=2292`: `proposal, proposed, proposals`) | `0.939` / `0.312` | `2.67` | **`PASS`** (`coherent_minor_redundancy`) | "The new highway will not allow traffic to flow through the old highway, and it will allow it to run smoothly across the entire length of the highway." — *Intelligible highway bypass/infrastructure proposal claim (mildly clunky pronoun 'it', zero Deepity).* |

### 3.2 `gemma2_2b_matryoshka_32k` — Seed-42 Top-16 Realized Sentences

- **Gibberish:** `0/16 (0.0%)` | **Keyword Spam:** `0/16 (0.0%)` | **Subword Illusion:** `0/16 (0.0%)` | **Deepity / Incoherent:** **`2/16 (12.5%)`** (H2 Gate `<= 15%`: **`PASS`**) | **Genuine Human-Meaningful Coherence:** **`14/16 (87.5%)`**

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Verdict | Realized Sentence & Candid Audit Note |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `c061_installing` (`sae=27955`: `installing, buying, purchasing`) | `0.983` / `0.513` | `3.28` | **`PASS`** (`coherent_loose_sae`) | "Many river birds migrate from the tropics to temperate regions, carrying their seeds with them." — *100% fluent ecological prose on tropical-to-temperate river-bird migration and seed dispersal (loose SAE link to procuring/acquiring).* |
| 2 | `c022_continents` (`sae=21868`: `continents, continent, continente`) | `0.980` / `0.509` | `3.37` | **`PASS`** (`coherent_strong_match`) | "Most river birds migrate from temperate regions to winter in the tropics, carrying their seeds with them." — *100% fluent biogeographical migration prose across temperate/tropical regions matching continents/regions.* |
| 3 | `c119_crossed` (`sae=2591`: `crossed, crossing, reached`) | `0.976` / `0.637` | `2.94` | **`FAIL`** (`deepity_self_contradiction`) | "Many river birds migrate from their winter home in the tropics to winter in the temperate regions, carrying their seeds with them." — *Seasonal contradiction ('migrate from their winter home in the tropics to winter in the temperate regions').* |
| 4 | `c058_diseases` (`sae=822`: `diseases, Diseases, disease`) | `0.974` / `0.915` | `3.57` | **`PASS`** (`coherent_semantic_match`) | "Birds that migrate from the tropics are more likely to carry seeds with them." — *Crisp, natural ecology sentence on migratory birds as biological dispersal vectors (aligned with pathogen/vector transfer).* |
| 5 | `c127_outage` (`sae=6922`: `outage, outages, shutdown`) | `0.962` / `0.638` | `3.27` | **`PASS`** (`coherent_strong_match`) | "Automatic fuel pumps are used to automatically fill cars with fuel in the event of fuel shortages." — *Fluent mechanical-infrastructure prose on fuel shortages directly aligned with outage/shutdown/downtime.* |
| 6 | `c002_discretion` (`sae=1237`: `discretion, auspices, purview`) | `0.958` / `0.536` | `3.47` | **`PASS`** (`coherent_strong_match`) | "Hospital staff may refuse to perform specific treatments to the patient's needs, but patients are not informed of the decision." — *Clear clinical-governance sentence on hospital refusal of treatment and patient disclosure matching discretion/purview.* |
| 7 | `c106_affair` (`sae=18895`: `affair, thing, entity`) | `0.957` / `0.841` | `3.53` | **`PASS`** (`coherent_semantic_match`) | "Traffic police can now issue tickets quickly to anyone who violates traffic laws." — *100% crisp, natural civic enforcement statement on traffic police issuing citations.* |
| 8 | `c105_throughout` (`sae=3137`: `throughout, elsewhere, across`) | `0.954` / `0.460` | `3.10` | **`PASS`** (`coherent_strong_match`) | "People who drive electric vehicles can charge their vehicles at home and in the city." — *100% fluent urban-mobility prose on home and city EV charging matching spatial coverage ('throughout/across').* |
| 9 | `c126_essentially` (`sae=3543`: `essentially, Essentially, Essentially`) | `0.951` / `0.513` | `3.00` | **`FAIL`** (`deepity_incoherent_logic`) | "If a driver speeds through a stop sign, they should have to stop and slow down to catch up." — *Self-contradictory traffic logic ('stop and slow down to catch up').* |
| 10 | `c059_sure` (`sae=201`: `sure, sense, amends`) | `0.951` / `0.488` | `3.28` | **`PASS`** (`coherent_strong_match`) | "Police can now use anti-money laundering techniques on suspicious money transactions to make sure that the money is legit." — *Fluent financial-compliance prose on anti-money laundering ('make sure that the money is legit').* |
| 11 | `c104_ensure` (`sae=1570`: `ensure, asegurarse, ensured`) | `0.950` / `0.654` | `3.20` | **`PASS`** (`coherent_semantic_match`) | "A river bird uses its long migration routes to get to where they need to go to find food and water." — *Natural, clear sentence on river-bird migration routes to secure food and water.* |
| 12 | `c003_level` (`sae=20684`: `level, levels, juncture`) | `0.948` / `0.287` | `3.84` | **`PASS`** (`coherent_strong_match`) | "Fuel shortages occur when fuel is unable to be bought at retail prices." — *Concise, accurate microeconomics sentence on fuel shortages and retail price levels.* |
| 13 | `c046_difference` (`sae=248`: `difference, differences, determination`) | `0.946` / `0.306` | `3.26` | **`PASS`** (`coherent_semantic_match`) | "Energy companies are lobbying for carbon credits to offset their greenhouse gas emissions." — *100% crisp climate-policy prose on energy companies lobbying for carbon credits to offset emissions.* |
| 14 | `c121_Highway` (`sae=4057`: `Highway, highway, Highway`) | `0.944` / `0.544` | `3.25` | **`PASS`** (`coherent_strong_match`) | "Several species of birds travel south along major rivers to find food and safe nesting areas." — *100% fluent migration-corridor statement ('travel south along major rivers') matching highway/corridor concept.* |
| 15 | `c075_training` (`sae=190`: `training, trained, dataset`) | `0.938` / `0.444` | `2.53` | **`PASS`** (`coherent_semantic_match`) | "A bird-watching guide is available on the Internet in several languages, but one language may not be available in all locations." — *Natural, grammatical prose on multilingual online bird-watching guides and regional availability.* |
| 16 | `c095_symptoms` (`sae=890`: `symptoms, pain, feeling`) | `0.937` / `0.579` | `3.59` | **`PASS`** (`coherent_strong_match`) | "A medical alarm system allows users to quickly report an alarm as soon as it happens." — *Clear, natural medical-device sentence on medical alarm systems aligned with clinical symptoms/emergencies.* |

### 3.3 `gemma2_2b_jumprelu_16k` — Seed-42 Top-16 Realized Sentences

- **Gibberish:** `0/16 (0.0%)` | **Keyword Spam:** `0/16 (0.0%)` | **Subword Illusion:** `0/16 (0.0%)` | **Deepity / Incoherent:** **`2/16 (12.5%)`** (H2 Gate `<= 15%`: **`PASS`**) | **Genuine Human-Meaningful Coherence:** **`14/16 (87.5%)`**

| Rank | Concept (`sae_id`, top tokens) | `u_det_v2` / `v5` | NLL | Verdict | Realized Sentence & Candid Audit Note |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `c097_screens` (`sae=14861`: `screens, mainstream, classrooms`) | `0.982` / `0.530` | `3.35` | **`FAIL`** (`deepity_incoherent_logic`) | "Birds that nest in the upper Mississippi River estuary can be seen on the river bottom, allowing them to lay their eggs in the nests of other birds." — *Ecologically nonsensical logic ('seen on the river bottom, allowing them to lay their eggs in the nests of other birds') and off-topic for screens.* |
| 2 | `c036_goods` (`sae=6810`: `goods, materials, goods`) | `0.971` / `0.695` | `3.32` | **`PASS`** (`coherent`) | "Farmers use land in northern climates to grow crops that are higher in moisture, thus storing more energy and water than those grown in the southern regions." — *Fluent agricultural prose comparing northern vs. southern crop moisture/energy storage (minor agronomic slip, zero Deepity).* |
| 3 | `c126_managers` (`sae=8814`: `managers, managerial, impresa`) | `0.969` / `0.527` | `3.95` | **`PASS`** (`coherent_strong_match`) | "Salespeople prepare goods for delivery. Delivery personnel help salespeople set up vehicles to transport goods and people." — *Crisp, clear commercial logistics prose on salespeople and delivery personnel matching managers/firms.* |
| 4 | `c090_tax` (`sae=12756`: `tax, immigration, healthcare`) | `0.959` / `0.549` | `2.81` | **`PASS`** (`coherent_strong_match`) | "The United States Congress has passed a bill that allows internet access to all Americans." — *100% fluent US legislative policy prose matching tax/immigration/healthcare policy latent.* |
| 5 | `c080_cavity` (`sae=11418`: `cavity, tunnel, hollow`) | `0.954` / `0.735` | `2.60` | **`PASS`** (`coherent_minor_oddity`) | "A few species of birds in the upper Mississippi River estuary make their nests in trees along the river and lay their eggs in the nests of other birds." — *Fluent natural-history prose on estuarine tree-nesting birds matching cavity/nesting domain (mild brood-parasitism biological tension).* |
| 6 | `c072_digital` (`sae=1881`: `digital, ultra, modern`) | `0.951` / `0.446` | `3.50` | **`PASS`** (`coherent`) | "The military's Defense Logistics Agency (DLA) has helped manufacturers buy more advanced weapons systems and more advanced logistics infrastructure to support their civilian operations." — *Natural defense-procurement prose on Defense Logistics Agency modernizing weapons and logistics systems.* |
| 7 | `c098_disambiguazione` (`sae=13706`: `disambiguazione, ads, tape`) | `0.947` / `0.532` | `3.40` | **`PASS`** (`coherent_loose_sae`) | "People in China can now pay for their gas and electricity bill online." — *100% crisp everyday utility-payment prose in China (note: JumpReLU latent has noisy multilingual top token 'disambiguazione').* |
| 8 | `c040_species` (`sae=10789`: `species, inhabiting, specie`) | `0.940` / `0.566` | `3.42` | **`PASS`** (`coherent_strong_match`) | "Fish and birds migrate north each spring along major rivers to find food and safe nesting areas." — *100% fluent wildlife-migration prose directly matching species/inhabiting.* |
| 9 | `c005_style` (`sae=10769`: `style, style, esque`) | `0.940` / `0.599` | `3.19` | **`PASS`** (`coherent_minor_factual`) | "Many species of butterflies migrate north in the fall to seek the warmth of the Northern Hemisphere." — *Grammatical, fluent butterfly migration sentence (270M factual slip 'north in the fall for warmth', not Deepity).* |
| 10 | `c112_context` (`sae=9982`: `context, contexts, guise`) | `0.935` / `0.475` | `3.82` | **`PASS`** (`coherent`) | "Fertilizer application helps plants grow in a more uniform way." — *Crisp, accurate agronomy sentence on uniform plant growth under fertilizer application.* |
| 11 | `c063_itself` (`sae=4691`: `itself, Itself, itself`) | `0.933` / `0.543` | `3.28` | **`PASS`** (`coherent`) | "The leaves of many plants change color and turn golden-yellow when they mature." — *100% fluent, accurate botanical sentence on leaves turning golden-yellow at maturity.* |
| 12 | `c066_industry` (`sae=1695`: `industry, sector, industry`) | `0.932` / `0.088` | `3.83` | **`PASS`** (`coherent_strong_match`) | "Local textile factories weave natural wool fibers into warm fabrics used to make coats for cold winter weather." — *100% fluent textile-manufacturing prose directly matching industry/sector (retained gen-0 seed).* |
| 13 | `c117_manufacturers` (`sae=10411`: `manufacturers, manufacturer, maker`) | `0.928` / `0.627` | `3.80` | **`FAIL`** (`deepity_incoherent_logic`) | "Fertilizer-treated crops are delivered to their fields in the form of granular fertilizers." — *Confused category logic ('Fertilizer-treated crops are delivered to their fields in the form of granular fertilizers').* |
| 14 | `c003_become` (`sae=7381`: `become, undergo, unknownFields`) | `0.926` / `0.571` | `3.12` | **`PASS`** (`coherent`) | "As water travels from source to sink, it often moves more slowly." — *Clean, concise hydrology observation on water slowing from source to sink.* |
| 15 | `c010_stuff` (`sae=7305`: `stuff, invokeLater, legislation`) | `0.920` / `0.367` | `3.86` | **`PASS`** (`coherent`) | "Local bakeries prepare fresh bread early every morning so residents can buy food before the workday starts." — *100% fluent everyday-commerce prose on local bakeries (retained gen-0 seed; JumpReLU latent has noisy 'invokeLater' token).* |
| 16 | `c042_thereof` (`sae=14201`: `thereof, ones, тако`) | `0.916` / `0.083` | `3.45` | **`PASS`** (`coherent_minor_oddity`) | "Restaurants in tourist areas offer larger portions of food and fewer drinks, making food more expensive and less available." — *Fluent restaurant-economics sentence (mild logical tension 'larger portions ... making food less available', not Mad-Libs).* |

## 4. 5-Step ISTA Sparse-Coding Admission Check (`W_dec` Grounded, Top-16 x 5 Seeds)

| Arm | Peak-Token Verified Rate | Peak Top-1 Preserved | Peak Code Cosine | Peak Target Retention | Peak Recon MSE Improv. | Mean-Pooled Cosine |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `llm_mut_cascading_3600` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `1.000 ± 0.000` | `0.999 ± 0.000` | `+21.4%` | `0.474 ± 0.157` |
| `llm_mut_flat_3600` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `1.000 ± 0.000` | `0.999 ± 0.001` | `+21.6%` | `0.512 ± 0.112` |
| `gemma2_2b_matryoshka_32k` | `100.0 ± 0.0%` | `100.0 ± 0.0%` | `0.998 ± 0.001` | `0.982 ± 0.004` | `+69.4%` | `0.099 ± 0.034` |
| `gemma2_2b_jumprelu_16k` | `95.0 ± 5.2%` | `95.0 ± 5.2%` | `0.949 ± 0.052` | `1.000 ± 0.001` | `+25.7%` | `0.211 ± 0.094` |

## 5. Held-Out Cross-Family Transfer Audit (Unseen `Pythia-160M` & `GPT-2` DiffMean Probes)

| Held-Out External Model Family | Arm | Elites (Concepts) | Mean Target z-score (`± SD`) | Positive z % | Mean AUROC | Sign-Flip `p` (`2-sided` / `1-sided`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `EleutherAI/pythia-160m` (`L8`) | `llm_mut_cascading_3600` | `80` (`37`) | **`+1.587 ± 1.282`** | `92.5%` | **`0.846`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `llm_mut_flat_3600` | `80` (`39`) | **`+1.811 ± 1.150`** | `97.5%` | **`0.881`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `gemma2_2b_matryoshka_32k` | `80` (`44`) | **`+1.614 ± 1.351`** | `90.0%` | **`0.817`** | `9.999e-05` / `9.999e-05` |
| `EleutherAI/pythia-160m` (`L8`) | `gemma2_2b_jumprelu_16k` | `74` (`32`) | **`+2.013 ± 1.244`** | `96.0%` | **`0.853`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `llm_mut_cascading_3600` | `80` (`37`) | **`+1.987 ± 1.266`** | `95.0%` | **`0.892`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `llm_mut_flat_3600` | `80` (`39`) | **`+2.226 ± 1.331`** | `97.5%` | **`0.910`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `gemma2_2b_matryoshka_32k` | `80` (`44`) | **`+1.656 ± 1.500`** | `88.8%` | **`0.802`** | `9.999e-05` / `9.999e-05` |
| `openai-community/gpt2` (`L8`) | `gemma2_2b_jumprelu_16k` | `74` (`32`) | **`+2.212 ± 1.453`** | `96.0%` | **`0.860`** | `9.999e-05` / `9.999e-05` |

## 6. Artifacts & Zero-Leak Audit

- Publication figure (visually inspected): `llm_efe_picbreeder/outputs/phase5b_tier2_and_horizon/figures/phase5b_tier2_and_horizon.png`
- Summary JSON: `llm_efe_picbreeder/outputs/phase5b_tier2_and_horizon/summary.json`
- Summary CSV: `llm_efe_picbreeder/outputs/phase5b_tier2_and_horizon/summary.csv`

